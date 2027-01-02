"""Small V5 checks. The default CPU run needs neither the corpus nor the held-out set."""
import argparse
import copy
import hashlib
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from protocol import BATCH, CTX, REFERENCE, TOKENIZER
from q5_budget import configuration, estimate, plan
from q5_data import LIMIT, Resident, boundaries, load_rows, vocabulary
from q5_optim import Optim5
from q5_training import enable_hopper, export_hf, recover_log, require_hopper, restore, save_state, update
from quijote5 import Block, Quijote5, Quijote5Config, canon, exact, norm


def small():
    return Quijote5Config(vocab_size=128, hidden_size=64, head_dim=16, num_hidden_layers=3,
                          experts=4, expert_dim=64, lex_dim=8, rank=8, pointer=16,
                          buckets=(251, 241, 239, 233, 229, 227, 223, 211))


def sample():
    return torch.tensor([[1] + [4, 5, 6, 8]*8 + [4, 5, 6, 9, 4, 5, 6, 8],
                         [4, 8, 4, 8, 1, 1, 4, 8, 4] + [4, 5, 4, 7]*8], dtype=torch.int32)


def check_vocab():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOKENIZER))
    keys, sizes = vocabulary()
    ids = {tok.decode([i]).strip(): i for i in range(2, len(keys))}
    assert keys[ids["Á"], 0] == keys[ids["á"], 0]
    assert keys[ids["nº"], 0] != keys[ids["no"], 0]
    assert sizes[0] == sizes[1] == 0
    for text in ("A Coruña", "Llengua i col·legi", "Información", "Egun on!"):
        assert sizes[tok.encode(text).ids].sum() == len(text.encode())
    return keys


def check_context(rows):
    # Scalar oracle independent of both diagonal doubling and Triton.
    ids = rows[:, :-1]
    segments = (ids == 1).cumsum(1)
    allowed = (segments[:, :, None] == segments[:, None, :]).tril()
    hit, _, clues = exact(ids, allowed)
    expected = torch.zeros_like(hit)
    for row, tokens in enumerate(ids.tolist()):
        first = 0
        for i, current in enumerate(tokens):
            if current == 1:
                first = i
            for j in range(first, i):
                length = 0
                while length < 16 and j-length >= first and tokens[i-length] == tokens[j-length]:
                    length += 1
                if length:
                    expected[row, i, j] = 4**length/math.sqrt(1+(i-j)/8)
    expected /= expected.sum(-1, keepdim=True).clamp_min(1e-20)
    torch.testing.assert_close(hit, expected, rtol=2e-6, atol=2e-7)
    assert not clues[~expected.any(-1)].any()
    starts = [i*ids.size(1)+j for i, seq in enumerate(ids.tolist())
              for j, v in enumerate(seq) if not j or v == 1]
    assert next(boundaries(rows.numpy(), len(rows))).tolist() == starts+[ids.numel()]


def check_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    keys = check_vocab()
    net = Quijote5(small())
    net.keys.copy_(keys[:net.config.vocab_size])
    rows = sample()
    check_context(rows)
    ids, y = rows[:, :-1], rows[:, 1:]
    # Exercise zero-initialized branches before checking document boundaries.
    with torch.no_grad():
        net.lag.normal_(std=.1)
        net.mix.weight.normal_(std=.1)
        for layer in net.layers:
            layer.canon[:, 1:].normal_(std=.1)
    net.eval()
    pred = net(ids).logits
    torch.testing.assert_close(pred.exp().sum(-1), torch.ones_like(ids, dtype=torch.float))
    for length in (1, 2, 5, 9, 17, 33):
        torch.testing.assert_close(net(ids[:, :length]).logits, pred[:, :length], atol=2e-5, rtol=2e-5)
    other = ids.clone()
    other[1, :5] = 77
    torch.testing.assert_close(net(other).logits[1, 5:], pred[1, 5:])
    loss, nll, loads = net.objective(rows, torch.ones(2))
    torch.testing.assert_close(nll, -pred.gather(-1, y.long().unsqueeze(-1)).squeeze(-1))
    assert (loads.sum(1) == 2*ids.numel()).all()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())

    layer = net.layers[-1]
    x = torch.randn(2, 11, 64)
    layer.router_bias.copy_(torch.tensor([0., .1, -.2, -100.]))
    factor = torch.tensor([2, 7], dtype=torch.int32)
    actual, _, count = layer.route(x, factor)
    scores = layer.router(x)
    chosen = (scores+layer.router_bias).topk(2).indices
    mass = torch.zeros_like(scores).scatter(-1, chosen, 2*scores.gather(-1, chosen).softmax(-1))
    expected = sum(mass[..., e:e+1]*F.linear(F.relu(F.linear(x, up)).square(), down)
                   for e, (up, down) in enumerate(zip(layer.expand, layer.reduce)))
    torch.testing.assert_close(actual, expected)
    assert count[-1] == 0 and count.sum() == 2*11*9
    parts = [layer.route(x[i:i+1], factor[i:i+1]) for i in range(2)]
    torch.testing.assert_close(count, parts[0][2]+parts[1][2])
    torch.testing.assert_close(layer.route(x, None)[0], actual)
    torch.testing.assert_close(torch.cat([p[0] for p in parts]), actual)
    # Splitting 32 rows into two microbatches must preserve the full objective,
    # including both penalties.
    packed = torch.randint(2, 128, (32, 10), dtype=torch.int32)
    packed[::2, 0] = 1
    packed[::3, 5] = 1
    weight = torch.linspace(.4, 1.6, 32)
    factors = torch.where(torch.arange(32) % 4 == 0, 7, 2).int()
    def gradients(micro):
        net.zero_grad(set_to_none=True)
        used = 0
        for r, w, f in zip(packed.split(micro), weight.split(micro), factors.split(micro)):
            loss, _, load = net.objective(r, w, factor=f)
            (loss*(micro/len(packed))).backward()
            used = used + load
        return used, [p.grad for p in net.parameters()]
    torch.testing.assert_close(gradients(16), gradients(32), rtol=5e-5, atol=2e-6)
    print("Causality, EOS, normalized probabilities, top-2, language factors and gradients: OK")

    net.train()
    # Four rows and two updates. Restart from disk before the second update.
    corpus = np.tile(rows.numpy().astype(np.uint16), (2, 1))
    data = Resident(corpus, np.arange(4), np.array([0, 0, 1, 1]), np.ones(128), 1, "cpu")
    opt = Optim5(net, 2)
    ema = {k: v.detach().clone() for k, v in net.named_parameters()}
    inactive = net.layers[-1].expand[-1].detach().clone()
    update(net, opt, ema, data, 0, 10, True, batch=2)
    torch.testing.assert_close(net.layers[-1].expand[-1], inactive, rtol=0, atol=0)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"resume.pt"
        log = Path(tmp)/"log.jsonl"
        log.write_bytes(b'{"updates":1}\n{"updates":2}\n{"upda')
        save_state(path, net, opt, ema, 1, .5, hashlib.sha256(corpus[:2]).hexdigest())
        clone = Quijote5(small())
        opt2 = Optim5(clone, 2)
        ema2 = {k: v.detach().clone() for k, v in clone.named_parameters()}
        assert restore(path, clone, opt2, ema2, corpus, batch=2) == (1, .5, None)
        recover_log(log, 1)
        assert log.read_bytes() == b'{"updates":1}\n'
        assert next(Path(tmp).glob("interrupted_*")).read_bytes() == b'{"updates":2}\n{"upda'
        for model, optim, avg in ((net, opt, ema), (clone, opt2, ema2)):
            update(model, optim, avg, data, 1, 10, True, batch=2)
        torch.testing.assert_close(net.state_dict(), clone.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(ema, ema2, rtol=0, atol=0)
        hf = Path(tmp)/"ck_test"
        export_hf(net, ema, TOKENIZER, hf, {})
        tokenizer = AutoTokenizer.from_pretrained(hf, local_files_only=True)
        assert tokenizer.bos_token_id == 0 and tokenizer.eos_token_id == 1 and len(tokenizer) == len(keys)
        restored = AutoModelForCausalLM.from_pretrained(hf, trust_remote_code=True, local_files_only=True)
        torch.testing.assert_close(restored.state_dict(), {**net.state_dict(), **ema}, rtol=0, atol=0)
        with torch.no_grad():
            # Weights and buffers must match exactly. FP32 GEMMs with different
            # memory alignment can differ in the last bit.
            torch.testing.assert_close(restored(ids).logits,
                                       torch.func.functional_call(net.eval(), ema, (ids,)).logits,
                                       rtol=1e-6, atol=1e-6)
    print("NorMuon, empty experts, exact restart and HF export with EMA: OK")


def check_cost():
    b = plan(configuration())
    assert b["horizon"]*b["step"] <= REFERENCE < (b["horizon"]+1)*b["step"]
    assert (b["parameters"], b["active"]) == (532_854_141, 92_999_357)
    assert b["total_flops"] == 292_875_972_426_681_271
    assert b["distinct_rows"]*CTX == b["tokens"] == 490_624_000 and b["repeated_rows"] == 0
    assert b["checkpoints"] == {"384": "ck_010", "959": "ck_025", "1917": "ck_050",
                                "2875": "ck_075", "3833": "ck_100"}
    print("V5 Large budget, active parameters and checkpoint steps: OK")
    net = Quijote5(small())
    rows = sample()
    t = rows.size(1)-1
    cost = estimate(net, batch=len(rows), t=t, cap=10**11)["breakdown"]
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        net.objective(rows, torch.ones(len(rows)))[0].backward()
    # The counter uses rectangular attention without a causal discount.
    full = cost["attention"]*2*t//(t+1)
    assert counter.get_total_flops() == cost["linear"]+cost["pointer"]+full
    print("Forward and backward matmuls and attention vs FlopCounterMode: OK")


def audit_full():
    """Run one official row on CPU without updating weights or scoring the exam."""
    # Audit wraparound independently of training. Batch 3907 contains 32 final
    # rows and 96 repeated rows, including their language and source metadata.
    rows, languages, sources = load_rows((LIMIT//BATCH+1)*BATCH)
    for array in (rows, languages, sources):
        np.testing.assert_array_equal(array[LIMIT:], array[:96])
    first = torch.from_numpy(rows[:1].astype(np.int32))
    del rows, languages, sources
    print("First-shard wraparound within batch 3907: OK")
    net = Quijote5(configuration())
    net.keys.copy_(vocabulary()[0])
    cost = estimate(net)["breakdown"]
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        loss, _, loads = net.objective(first, torch.ones(1))
        loss.backward()
    full = cost["attention"]*2*CTX//(CTX+1)
    counted = counter.get_total_flops()
    assert counted*BATCH == cost["linear"]+cost["pointer"]+full
    assert (loads.sum(1) == CTX*net.config.topk).all()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad.norm())
                                       for p in net.parameters())
    print("V5 Large, first row on CPU:", counted, "matrix FLOPs without a causal discount;",
          sum(p.numel() for p in net.parameters()), "parameters; finite gradients")


def check_fused(fast, device, dtype):
    # 26 positions: partial tile, consecutive EOS tokens and a row without an initial EOS.
    ids = sample()[:, :13].to(device).contiguous()
    b, t = ids.shape
    d = 320
    pos = torch.arange(t, dtype=torch.int32, device=device)
    start = torch.where(ids == 1, pos, 0).cummax(1).values
    valid = tuple(pos-start >= i for i in (1, 2, 3))
    x = torch.randn(b, t, d, device=device, requires_grad=True)
    w = torch.randn(4, d, device=device, requires_grad=True)
    ref = canon(norm(x), w, valid)
    out = fast.canon(x, w, start)
    torch.testing.assert_close(out, ref, rtol=2e-5, atol=3e-6)
    dy = torch.randn_like(out)
    torch.testing.assert_close(torch.autograd.grad(out, (x, w), dy),
                               torch.autograd.grad(ref, (x, w), dy), atol=8e-6, rtol=2e-5)
    x = torch.randn(b*t, d, device=device, dtype=dtype, requires_grad=True)
    order = torch.randperm(b*t*2, device=device)
    weights = torch.randn(b*t, 2, device=device, requires_grad=True)
    packed, slots = fast.dispatch(x, order)
    reference = x.index_select(0, order//2)
    torch.testing.assert_close(packed, reference, rtol=0, atol=0)
    scale = torch.randn_like(packed)
    out = fast.combine(fast.relu2(packed*scale), slots, weights)
    aligned = torch.empty_like(packed).index_copy_(
        0, order, F.relu(reference*scale).square()).view(b*t, 2, d)
    ref = (aligned.float()*weights[:, :, None]).sum(1).to(dtype)
    grad = torch.randn_like(out)
    tol = .02 if device == "cuda" else 3e-6
    torch.testing.assert_close(out, ref, rtol=tol, atol=tol)
    torch.testing.assert_close(torch.autograd.grad(out, (x, weights), grad),
                               torch.autograd.grad(ref, (x, weights), grad), atol=2e-5, rtol=2e-5)
    print("RMS + Canon, dispatch, ReLU² and top-2 combine vs autograd: OK")


def saved_activations(fast):
    """Count unique FP32 storage retained by autograd, excluding process overhead."""
    x = torch.randn(1, CTX, 320, requires_grad=True)
    w = torch.randn(4, 320, requires_grad=True)
    start = torch.zeros(1, CTX, dtype=torch.int32)
    start[:, CTX//2:] = CTX//2
    valid = tuple(torch.arange(CTX)-start >= i for i in (1, 2, 3))

    def measured(run):
        memory = {}
        def pack(t):
            storage = t.untyped_storage()
            if t.dtype == torch.float32 and storage.data_ptr() != w.data_ptr():
                memory[storage.data_ptr()] = storage.nbytes()
            return t
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            run()
        return sum(memory.values())

    base = measured(lambda: canon(norm(x), w, valid))
    fused = measured(lambda: fast.canon(x, w, start))
    print("RMS + Canon: retained FP32 bytes per 1,000 positions:", base, "→", fused)


def emulate_packing(net, fast):
    """CPU wiring test only: stand in for grouped GEMM and attention with PyTorch."""
    def grouped(x, weights, offs):
        counts = torch.diff(offs, prepend=offs.new_zeros(1)).tolist()
        return torch.cat([a @ b for a, b in zip(x.split(counts), weights, strict=True)])

    def attention(q, k, v, cu_q, cu_k, t, s, is_causal):
        assert is_causal and t == s and torch.equal(cu_q, cu_k)
        document = (torch.arange(q.size(0))[:, None] >= cu_q).sum(1)
        mask = (document[:, None] == document[None, :]).tril()
        k, v = (u.transpose(0, 1).repeat_interleave(2, dim=0) for u in (k, v))
        return F.scaled_dot_product_attention(q.transpose(0, 1), k, v, attn_mask=mask).transpose(0, 1)

    net.fast_block, net.kernels = Block.forward, fast
    for layer in net.layers:
        layer.flash, layer.grouped, layer.fused = attention, grouped, fast


def check_hopper(device, fused=True):
    """Check mixture outputs and gradients on CUDA or CPU with TRITON_INTERPRET=1."""
    import q5_hopper as fast
    gpu = device == "cuda"
    dtype = torch.bfloat16 if gpu else torch.float32
    if fused:
        check_fused(fast, device, dtype)
    rows = sample().to(device)
    ids, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
    b, t = ids.shape
    pos = torch.arange(t, dtype=torch.int32, device=device)
    start = torch.where(ids == 1, pos, 0).cummax(1).values
    mask = (pos <= pos[:, None]) & (pos >= start.unsqueeze(-1))
    cont, nxt, clues = exact(ids, mask)
    hit, features = fast.suffix(ids, y, start)
    torch.testing.assert_close(hit, (cont*(nxt[:, None] == y.unsqueeze(-1))).sum(-1))
    torch.testing.assert_close(features, clues, atol=2e-6, rtol=1e-5)
    assert features[0, :, 0].max().item() >= math.log(17)-1e-6
    torch.testing.assert_close(fast.suffix(ids, y.roll(1, 0), start)[1], features)
    # Length 2 at distance 136 ties length 1 at distance 1.
    # The distance feature must point to the earlier occurrence.
    tie = torch.tensor([[7, 4, 4, 3] + [5]*132 + [2, 4, 4]], device=device, dtype=torch.int32)
    tie_mask = torch.ones(1, tie.size(1), tie.size(1), device=device, dtype=torch.bool).tril()
    _, _, answer = exact(tie, tie_mask)
    _, candidate = fast.suffix(tie, tie, torch.zeros_like(tie))
    torch.testing.assert_close(candidate, answer, rtol=2e-5, atol=2e-6)
    assert abs(candidate[0, -1, 4].item()-math.log(137)/7) < 1e-6
    score = torch.randn(b, t, t, device=device, dtype=dtype, requires_grad=True)
    p = F.pad((score.float()*.2).masked_fill(~mask, -torch.inf), (0, 1)).softmax(-1)
    ref = ((p[..., :-1]*(ids[:, None] == y.unsqueeze(-1))).sum(-1), p[..., -1])
    pred = fast.copy_mass(score, ids, y, start, .2)
    logits = torch.randn(b, t, 16384, device=device, dtype=dtype, requires_grad=True)
    z = logits.float().logsumexp(-1)
    ce = z - logits.float().gather(-1, y.long().unsqueeze(-1)).squeeze(-1)
    for x, actual, expected in ((score, pred, ref), (logits, fast.cross_entropy(logits, y), (ce, z))):
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=2e-6)
        grad = tuple(torch.randn_like(out) for out in expected)
        df = torch.autograd.grad(actual, x, grad)[0]
        dr = torch.autograd.grad(expected, x, grad)[0]
        torch.testing.assert_close(df.float(), dr.float(), atol=.002 if gpu else 2e-6,
                                   rtol=.02 if gpu else 2e-5)
    print("Triton: suffix retrieval, copy and full vocabulary including derivatives: OK")
    if not gpu:
        # Both copy probabilities affect the gate and the z-loss gradient
        # must also reach the backbone.
        net = Quijote5(small())
        net.keys.copy_(vocabulary()[0][:net.config.vocab_size])
        torch.nn.init.normal_(net.mix.weight, std=.1)
        candidate = copy.deepcopy(net)
        candidate.kernels = fast
        def backward(model):
            loss, nll, loads = model.objective(rows, torch.tensor([.6, 1.4]),
                                               factor=torch.tensor([2, 7], dtype=torch.int32))
            loss.backward()
            return loss.detach(), nll, loads
        ref_out, actual = backward(net), backward(candidate)
        torch.testing.assert_close(ref_out, actual, atol=2e-6, rtol=2e-6)
        error = 0.
        for p, q in zip(net.parameters(), candidate.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-5)
            error = max(error, (p.grad-q.grad).abs().max().item())
        print("Max NLL error", (ref_out[1]-actual[1]).abs().max().item(), "gradient", error)
        saved_activations(fast)
    torch.manual_seed(101)
    net = Quijote5(small()).to(device)
    net.keys.copy_(vocabulary()[0][:net.config.vocab_size])
    torch.nn.init.normal_(net.mix.weight, std=.1)
    # Keep routing stable while comparing BF16 rounding across three blocks.
    for block in net.layers:
        block.router_bias[2:] = -100.
        torch.nn.init.normal_(block.canon[:, 1:], std=.08)
    baseline = copy.deepcopy(net)
    cu = torch.from_numpy(next(boundaries(rows.cpu().numpy(), b))).to(device)
    if gpu:
        enable_hopper(net, False, fused)
        check_native(net.layers[0], cu, mask)
    else:
        emulate_packing(net, fast)
    w = torch.tensor([.6, 1.4], device=device)
    f = torch.tensor([2, 7], device=device, dtype=torch.int32)
    with torch.autocast(device, torch.bfloat16):
        slow = baseline.objective(rows, w, factor=f)
        quick = net.objective(rows, w, cu, f)
    torch.testing.assert_close(slow[2], quick[2])
    torch.testing.assert_close(slow[1], quick[1], atol=.04, rtol=.02)
    slow[0].backward()
    quick[0].backward()
    ref = torch.cat([p.grad.flatten() for p in baseline.parameters()])
    got = torch.cat([p.grad.flatten() for p in net.parameters()])
    error = (got-ref).norm()/ref.norm()
    if not error.item() < .08:
        raise ValueError(f"End-to-end gradient mismatch: {error.item():.4%}")
    print(torch.cuda.get_device_name() if gpu else "CPU packing emulation", "BF16: max NLL error",
          (slow[1]-quick[1]).abs().max().item(), "relative gradient error", error.item())


def check_native(layer, cu, mask):
    device, dtype = "cuda", torch.bfloat16
    b, t = mask.shape[:2]
    layer.router_bias[2] = .15
    x = torch.randn(b, t, 64, device=device, requires_grad=True)
    with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
        a = layer.route(x, None, grouped=True)
        r = layer.route(x, None)
    torch.testing.assert_close(a[2], r[2])
    torch.testing.assert_close(a[0].float(), r[0].float(), atol=.002, rtol=.025)
    params = (x, layer.expand, layer.reduce, layer.router.weight)
    for u, v in zip(torch.autograd.grad(a[0].float().sum(), params),
                    torch.autograd.grad(r[0].float().sum(), params)):
        torch.testing.assert_close(u.float(), v.float(), atol=.01, rtol=.04)
    layer.router_bias[2] = -100.
    q, k, v = [torch.randn(b, t, h, 64, device=device, dtype=dtype, requires_grad=True)
               for h in (4, 2, 2)]
    flash = layer.flash(*(x.flatten(0, 1) for x in (q, k, v)), cu, cu, t, t, is_causal=True)
    keys, values = (x.float().transpose(1, 2).repeat_interleave(2, dim=1) for x in (k, v))
    with sdpa_kernel(SDPBackend.MATH):
        expected = F.scaled_dot_product_attention(q.float().transpose(1, 2), keys, values,
                                                 attn_mask=mask[:, None]).transpose(1, 2)
    torch.testing.assert_close(flash.view_as(q).float(), expected, atol=.02, rtol=.025)
    for df, dr in zip(torch.autograd.grad(flash.float().sum(), (q, k, v)),
                      torch.autograd.grad(expected.sum(), (q, k, v))):
        torch.testing.assert_close(df.float(), dr.float(), atol=.08, rtol=.06)
    print("SM90: grouped_mm with an empty expert and per-document FlashAttention: OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="One full row on CPU; requires the first Parquet shard")
    parser.add_argument("--triton-cpu", action="store_true")
    gpu = parser.add_mutually_exclusive_group()
    gpu.add_argument("--h100", dest="gpu", action="store_const", const="H100")
    gpu.add_argument("--h200", dest="gpu", action="store_const", const="H200")
    args = parser.parse_args()
    if args.gpu:
        print("GPU:", require_hopper(args.gpu))
    torch.set_num_threads(2)
    torch.manual_seed(101)
    check_cost()
    check_model()
    if args.audit:
        torch.manual_seed(101)
        audit_full()
    if args.triton_cpu:
        if os.environ.get("TRITON_INTERPRET") != "1":
            raise RuntimeError("Run with TRITON_INTERPRET=1")
        torch.manual_seed(101)
        check_hopper("cpu")
    if args.gpu:
        torch.manual_seed(101)
        check_hopper("cuda")
