"""Offline V6 invariants on small models; --hopper also exercises native CUDA kernels."""
import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from check_quijote5 import check_vocab, emulate_packing, sample
from q5_training import SEED, enable_hopper, require_hopper, restore, save_state
from train import advance, export_hf, optimizer
from protocol import BATCH, CTX, REFERENCE, TOKENIZER, VOCAB
from q5_data import DEV_START, LIMIT, Resident, boundaries
from q6_budget import DEPTHS, estimate, plan
from quijote5 import Quijote5
from quijote6 import CONTINUATION_MODES, MODES, ChunkResidual, Quijote6, Quijote6Config, continuation_signal


def small(mode, vocab_size=128):
    return Quijote6Config(vocab_size=vocab_size, hidden_size=64, head_dim=16,
                          num_hidden_layers=4, experts=4, expert_dim=64, lex_dim=8,
                          rank=8, pointer=16, buckets=(251, 241, 239, 233, 229, 227, 223, 211),
                          hierarchy=mode)


def check_plans():
    for depth in DEPTHS:
        plans = [plan(Quijote6Config(num_hidden_layers=depth, hierarchy=m)) for m in MODES]
        assert plans[1] == plans[2] and plans[0]["step"] < plans[1]["step"]
        assert plans[3] == plans[4] and plans[3]["step"] > plans[2]["step"]
        for b in plans:
            assert b["total_flops"] <= REFERENCE < b["total_flops"] + b["step"]
            assert b["distinct_rows"] == LIMIT and b["repeated_rows"] == b["tokens"]//CTX-LIMIT
            assert b["tokens"] == b["horizon"]*BATCH*CTX
            for step, ck in b["checkpoints"].items():
                if ck == "ck_100":
                    assert int(step) == b["horizon"]
                else:
                    target = REFERENCE*int(ck[3:])
                    assert (int(step)-1)*100*b["step"] < target <= int(step)*100*b["step"]
            assert next(int(k) for k,v in b["checkpoints"].items() if v=="ck_050")*BATCH <= DEV_START
    print(len(DEPTHS)*len(MODES), "plans: FLOP cap, five cuts and repetitions OK")


def check_transitions():
    ids = torch.tensor([[7, 8, 7, 8, 7, 9, 7, 8, 1, 7, 9, 1, 1, 7, 7, 7]])
    pos = torch.arange(ids.size(1))
    starts = torch.where(ids == 1, pos, 0).cummax(1).values
    signal = continuation_signal(ids, starts)
    assert signal.tolist()[0] == [0, 0, 0, -1, -1, 1, 0, -1, 0, 0, 0, 0, 0, 0, 0, -1]
    for i in range(1, ids.size(1)+1):
        torch.testing.assert_close(continuation_signal(ids[:, :i], starts[:, :i]), signal[:, :i])
    # Orthogonal halves imply exactly neutral boundary evidence from the backbone.
    features = torch.zeros(1, ids.size(1), 32)
    features[..., 0] = features[..., 17] = 1
    for mode, sign in zip(CONTINUATION_MODES, (-1, 1), strict=True):
        take, _ = ChunkResidual(small(mode)).boundaries(features, pos-starts, signal)
        assert torch.equal(take, (signal == sign) | (pos == starts))
    print("Observed continuations: repetition, change, EOS, prefix and opposite priors OK")


def check_model(mode):
    torch.manual_seed(SEED)
    net = Quijote6(small(mode)).eval()
    rows = sample()
    ids, targets = rows[:, :-1], rows[:, 1:]
    b, t = ids.shape
    with torch.no_grad():
        logp = net(ids).logits
        torch.testing.assert_close(logp.logsumexp(-1), torch.zeros(b, t), atol=1e-6, rtol=0)
        if mode == "off":
            control = Quijote5(net.config).eval()
            control.load_state_dict(net.state_dict())
            torch.testing.assert_close(control(ids).logits, logp, atol=0, rtol=0)
        for length in (1, 4, 6, 9, 29):
            torch.testing.assert_close(net(ids[:, :length]).logits, logp[:, :length],
                                       atol=3e-6, rtol=1e-6)
        other = ids.clone()
        other[0, 14:] = 1
        other[1, :4] = torch.tensor([1, 32, 1, 64])
        changed = net(other).logits
        torch.testing.assert_close(changed[0, :14], logp[0, :14], rtol=0, atol=3e-6)
        torch.testing.assert_close(changed[1, 4:], logp[1, 4:], rtol=0, atol=3e-6)
        torch.testing.assert_close(net(ids[1:]).logits, logp[1:], rtol=0, atol=3e-6)
        expected = -logp.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
        _, nll, loads = net.objective(rows, torch.ones(b), factor=torch.tensor([2, 7], dtype=torch.int32))
        torch.testing.assert_close(nll, expected, rtol=1e-6, atol=2e-6)
        assert (loads.sum(1) == 9*t*net.config.topk).all()
    net.train()
    work = estimate(net, batch=b, t=t)["breakdown"]
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        net.objective(rows, torch.ones(b))[0].backward()
    full = work["attention"]*2*t//(t+1)
    assert counter.get_total_flops() == work["linear"]+work["pointer"]+full+work.get("chunk_attention", 0)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    if net.chunks is not None:
        assert all(p.grad.norm() > 0 for p in net.chunks.parameters())
    print(mode, "prefix, EOS, batch isolation, probabilities, language loads, gradients and matrix FLOPs OK")


def segmented_attention(q, k, v, cu_q, cu_k, t, s, is_causal):
    """CPU stand-in for FlashAttention. Evaluate each document in isolation."""
    assert is_causal and t == s and torch.equal(cu_q, cu_k)
    assert cu_q.dtype == torch.int32 and cu_q[0] == 0 and cu_q[-1] == len(q)
    repeat = q.size(1)//k.size(1)
    k, v = (u.repeat_interleave(repeat, dim=1) for u in (k, v))
    pieces = []
    for lo, hi in zip(cu_q[:-1], cu_q[1:]):
        assert 0 < hi-lo <= t
        args = [m[lo:hi].transpose(0, 1) for m in (q, k, v)]
        pieces.append(F.scaled_dot_product_attention(*args, is_causal=True).transpose(0, 1))
    return torch.cat(pieces)


def check_chunks(mode, device="cpu"):
    """Compare compact training and masked HF computation, including the boundary gradients."""
    gpu = device == "cuda"
    flash = segmented_attention
    if gpu:
        from torch.nn.attention.varlen import varlen_attn
        flash = varlen_attn
    torch.manual_seed(SEED)
    c = Quijote6Config(hierarchy=mode) if gpu else small(mode)
    branch = ChunkResidual(c).to(device)
    rows = sample()
    # Different numbers of documents, adjacent EOS and a row without an initial EOS.
    rows[0, 3:6] = 1
    rows[1, -2] = 1
    ids = rows[:, :-1].to(device)
    b, t = ids.shape
    pos = torch.arange(t, device=device)
    starts = torch.where(ids == 1, pos, 0).cummax(1).values
    mask = (pos <= pos[:, None]) & (pos >= starts.unsqueeze(-1))
    cu = torch.from_numpy(next(boundaries(rows.numpy(), b))).to(device)
    phase = torch.outer(pos.float(), torch.rand(c.head_dim//2, device=device))
    cos, sin = phase.cos()[:, None], phase.sin()[:, None]
    x = torch.randn(b, t, c.hidden_size, device=device, requires_grad=True)
    with torch.autocast(device, torch.bfloat16, enabled=gpu):
        slow, aux, take = branch(x, starts, cos, sin, mask, ids=ids)
        fast, reg, selected = branch(x, starts, cos, sin, None, cu, flash, ids)
    assert torch.equal(take, selected) and take[starts == pos].all() and (~take).any()
    if mode == "fixed":
        assert torch.equal(take, (pos-starts) % 2 == 0)
    else:
        # A controlled change of sign flips only the current decision.
        pair = torch.ones(1, 4, 2*c.head_dim, device=device)
        pair[0, 2, c.head_dim:] *= -1
        cuts, _ = branch.boundaries(pair, pos[:4][None], torch.zeros(1, 4, device=device))
        assert cuts.tolist() == [[True, False, True, False]]
    probe = torch.randn_like(slow)
    params = (x, *branch.parameters())
    ref = torch.autograd.grad((slow*probe).sum()+aux, params)
    got = torch.autograd.grad((fast*probe).sum()+reg, params)
    torch.testing.assert_close(fast, slow, atol=.006 if gpu else 2e-6, rtol=.01 if gpu else 2e-6)
    for a, b in zip(ref, got, strict=True):
        err = (a-b).norm()/a.norm().clamp_min(1e-12)
        assert err < (.05 if gpu else 3e-6), float(err)
    print(mode, device, "compact vs full attention, causal boundaries and backward OK")


def check_window(device="cpu"):
    """Run an entire synthetic 1,000-position window through both attention scales."""
    torch.manual_seed(SEED)
    c = small("learned")
    c.head_dim = 64
    c.vocab_size = VOCAB if device == "cuda" else 128
    net = Quijote6(c).to(device)
    rows = torch.randint(2, 128, (1, CTX+1), dtype=torch.int32)
    rows[0, [0, 347, 348, 821, 999]] = 1
    cu = torch.from_numpy(next(boundaries(rows.numpy(), 1))).to(device)
    rows = rows.to(device)
    factor = torch.tensor([7], dtype=torch.int32, device=device)
    if device == "cuda":
        enable_hopper(net, compile_blocks=False)
    else:
        emulate_packing(net, None)
        for layer in net.layers:
            layer.flash = segmented_attention
    with torch.autocast(device, torch.bfloat16):
        if device == "cuda":
            loss, nll, loads = net.objective(rows, torch.ones(1, device=device), cu, factor)
            assert nll.shape == (1, CTX) and torch.isfinite(nll).all()
        else:
            x, _, _, penalty, loads = net.encode(rows[:, :-1], cu, factor)
            loss = x[..., 0].mean()+penalty
    loss.backward()
    assert (loads.sum(1) == 7*CTX*c.topk).all()
    assert torch.isfinite(loss) and net.chunks.project.weight.grad.isfinite().all()
    with torch.no_grad():
        net.eval()
        before = net.encode(rows[:, :-1], None, None)[0]
        changed = rows[:, :-1].clone()
        changed[:, 700:] = 1
        after = net.encode(changed, None, None)[0]
        torch.testing.assert_close(before[:, :700], after[:, :700], atol=5e-6, rtol=2e-6)
    print(device, "full 1,000-position context, BF16 packed backbone and anchor path OK")


def check_restart():
    torch.manual_seed(SEED)
    corpus = np.tile(sample().numpy().astype("<u2"), (2, 1))
    data = Resident(corpus, np.arange(4), np.zeros(4, bool), np.ones(128), 1, "cpu")

    def fresh():
        net = Quijote6(small("learned"))
        opt = optimizer(net, 2)
        return net, opt, {k: v.detach().clone() for k, v in net.named_parameters()}

    original = fresh()
    advance(*original, data, 0, 10, batch=2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"resume.pt"
        save_state(path, *original, 1, .5, hashlib.sha256(corpus[:2]).hexdigest())
        resumed = fresh()
        assert restore(path, *resumed, corpus, batch=2) == (1, .5, None)
        advance(*original, data, 1, 10, batch=2)
        torch.rand(127)
        advance(*resumed, data, 1, 10, batch=2)
        torch.testing.assert_close(original[0].state_dict(), resumed[0].state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(original[2], resumed[2], rtol=0, atol=0)
    print("Dropout, router bias, optimizer and EMA: exact CPU restart OK")


@torch.no_grad()
def check_hf():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    keys = check_vocab()
    net = Quijote6(small("echo", VOCAB)).eval()
    net.keys.copy_(keys)
    ema = {k: v.detach().clone() for k, v in net.named_parameters()}
    ema["chunks.gate"].add_(.7)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"q6_offline_test"
        export_hf(net, ema, path, {})
        assert (path/"tokenizer.json").read_bytes() == TOKENIZER.read_bytes()
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        from tokenizers import Tokenizer
        official = Tokenizer.from_file(str(TOKENIZER))
        assert tok.get_vocab() == official.get_vocab()
        other = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        assert len(tok) == VOCAB and tok.eos_token_id == 1 and other.config.hierarchy == "echo"
        assert other.__class__.__module__.startswith("transformers_modules.")
        torch.testing.assert_close(other.state_dict(), {**net.state_dict(), **ema}, rtol=0, atol=0)
        for text in ("Mañana por la mañana", "Llengua i col·legi", "A Coruña", "Egun on!"):
            assert tok.encode(text) == official.encode(text, add_special_tokens=False).ids
            ids = torch.tensor([[1, *tok.encode(text)]])
            expected = torch.func.functional_call(net, ema, (ids,)).logits
            actual = other(ids).logits
            assert actual.shape == (1, ids.size(1), VOCAB)
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=3e-6)
    print("HF offline EMA export, official tokenizer and all four languages OK")


def check_hopper():
    from check_quijote5 import check_hopper as check_backbone
    require_hopper()
    torch.manual_seed(SEED)
    check_backbone("cuda")
    for mode in ("fixed", "learned", *CONTINUATION_MODES):
        check_chunks(mode, "cuda")
    check_window("cuda")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_plans()
    check_transitions()
    for mode in MODES:
        check_model(mode)
        if mode != "off":
            check_chunks(mode)
    check_window()
    check_restart()
    check_hf()
    if args.hopper:
        check_hopper()


if __name__ == "__main__":
    main()
