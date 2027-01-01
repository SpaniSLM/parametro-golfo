"""Tests en CPU de unamuno-v3 (alberti-v4 alineado a TQ2_0, entrenado en float; QAT ternario Group-256
opcional y fase 2 de QAT con destilación, `qat_tq2.py`; mHC opcional de v2).

Ejecutar desde la raíz del repositorio:  python -m pytest -q experimentos/unamuno-v3/tests
"""
from __future__ import annotations

import functools
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parents[1]
REF_DIR = Path(__file__).resolve().parent / "referencia_alberti_v4"
TOKENIZER = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
sys.path.insert(0, str(EXP_DIR))

from flops_audit_w7 import MINIGOLFO_CAP, _measure_math_flops, audit_flops_w7, count_model_params_w7  # noqa: E402
from modeling_w7 import (  # noqa: E402
    Gen27W7Config,
    Gen27W7ForCausalLM,
    TQ2Linear,
    build_tokenizer_tables,
    classify_linear_for_group256,
    make_w7_config,
    sinkhorn_knopp,
)
from optim_w7 import NorMuonW7Optim  # noqa: E402
from qat_tq2 import build_qat_optim, export_ck_tq2, load_student_teacher, qat_flops, qat_step, teacher_row_flops  # noqa: E402
from tq2_qat import (  # noqa: E402
    distill_loss, freeze_for_qat, mix_logprobs, teacher_topk, tq2_audit, tq2_export_state_dict, tq2_lambda, tq2_refresh,
)

PRESETS = ("unamuno_v3_e32", "unamuno_v3_e64")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_vocab(v: int = 256) -> dict[str, int]:
    vocab = {"<bos>": 0, "<eos>": 1}
    words = ["hola", "Hola", "casa", "casas", "niño", "Niño", "árbol", "Árbol", "es", "en", "de", "la", "el", "ción", "mente"]
    for i in range(2, v):
        vocab[f"{words[(i - 2) % len(words)]}{i}"] = i
    return vocab


def _tiny_kwargs(tables: dict, vocab_size: int = 256, aligned: bool = False) -> dict:
    # Same tiny shape as alberti-v4's own test_integrity_w7.py (VE on, as in the submitted preset).
    kw = dict(
        vocab_size=vocab_size, hidden_size=128, num_hidden_layers=4, attn_dim=96, head_dim=32, num_kv_heads=1,
        moe_experts=8, moe_topk=2, moe_expert_dim=64, moe_shared_dim=128, readout_layers=(1, 2), backout_layer=2,
        value_embeds=2, lex_tables=10, lex_buckets=512, lex_dim=16, lex_ple_rank=16, engram_layers=(1, 2),
        engram_post=True, engram_tables=6, engram_buckets=256, engram_dim=8, morph_dim=16,
        morph_vocab_size=int(tables["morph_vocab_size"]), morph_nnz=int(tables["morph_nnz"]), mos_rank=16,
        delta_dim=32, delta_heads=2, pointer_dim=32, pointer_heads=4, max_position_embeddings=64,
    )
    if aligned:  # smallest shape where every trunk matrix has in_features % 256 == 0
        kw |= dict(hidden_size=256, attn_dim=256, head_dim=64, moe_expert_dim=256, moe_shared_dim=256)
    return kw


def _wake_up(net: torch.nn.Module) -> None:
    """Give every zero-initialised gate/scale a random value and mHC a real (non-identity) mixing."""
    torch.manual_seed(777)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if ".alpha_" in name:
                p.fill_(1.0)
            elif p.abs().max().item() < 1e-6:
                p.normal_(0.0, 0.25)


def _tiny(mhc_streams: int | None = 1, cls=Gen27W7ForCausalLM, cfg_cls=Gen27W7Config, seed: int = 42, tq2: bool | None = None):
    """tq2=None: alberti-v4 tiny shape without QAT; True/False: 256-aligned shape with/without the quantizer."""
    tables = build_tokenizer_tables(_synthetic_vocab())
    kw = _tiny_kwargs(tables, aligned=tq2 is not None)
    if mhc_streams is not None:
        kw["mhc_streams"] = mhc_streams
    if tq2:
        kw["tq2_qat"] = True
    torch.manual_seed(seed)
    net = cls(cfg_cls(**kw))
    net.load_tokenizer_tables(tables)
    return net


def _objective(net, ids, y):
    rw = torch.tensor([0.8, 1.2])
    return net.objective(
        ids, y, row_weights=rw, router_row_weights=rw, z_loss_scale=torch.tensor(0.9),
        lex_drop=torch.tensor(0.10), engram_drop=torch.tensor(0.10), resid_drop=torch.tensor(0.03),
        routed_drop=torch.tensor(0.04), use_grouped_mm=False,
    )


def _batch(seed: int = 5):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(2, 256, (2, 32), generator=gen)
    ids[0, 13] = 1
    return ids, torch.randint(2, 256, (2, 32), generator=gen)


# (a) with the quantizer off and alberti-v4 shapes, the code is still alberti-v4 bit for bit
def test_mhc1_bit_identical_to_alberti_v4():
    ref_m = _load("ref_modeling_w7", REF_DIR / "modeling_w7.py")
    ref_o = _load("ref_optim_w7", REF_DIR / "optim_w7.py")
    new = _tiny(1)
    ref = _tiny(None, ref_m.Gen27W7ForCausalLM, ref_m.Gen27W7Config)
    sd_n, sd_r = new.state_dict(), ref.state_dict()
    assert list(sd_n) == list(sd_r)
    assert all(torch.equal(sd_n[k], sd_r[k]) for k in sd_r)
    _wake_up(new)
    _wake_up(ref)
    ids, y = _batch()

    new.eval(), ref.eval()
    with torch.no_grad():
        assert torch.equal(new(ids).logits, ref(ids).logits)

    new.train(), ref.train()
    opt_n = NorMuonW7Optim(new, batch=4, use_ademamix=True)
    opt_r = ref_o.NorMuonW7Optim(ref, batch=4, use_ademamix=True)
    assert opt_n.total_flops(10) == opt_r.total_flops(10)
    for step in range(2):
        outs = []
        for net in (new, ref):
            net.zero_grad(set_to_none=True)
            torch.manual_seed(100 + step)  # same dropout masks
            loss, tok_nll, loads = _objective(net, ids, y)
            loss.backward()
            outs.append((loss.detach(), tok_nll, loads))
        for a, b in zip(*outs):
            assert torch.equal(a, b)
        for (k, pn), pr in zip(new.named_parameters(), ref.parameters()):
            assert (pn.grad is None and pr.grad is None) or torch.equal(pn.grad, pr.grad), k
        opt_n.step(step, 10)
        opt_r.step(step, 10)
        new.apply_router_bias_update(outs[0][2], 0.005)
        ref.apply_router_bias_update(outs[1][2], 0.005)
    sd_n, sd_r = new.state_dict(), ref.state_dict()
    assert all(torch.equal(sd_n[k], sd_r[k]) for k in sd_r)


# (1) lam = 0: the mounted quantizer changes nothing (logits, loss, gradients)
def test_tq2_lam0_identical_to_no_quantizer():
    plain, qat = _tiny(tq2=False), _tiny(tq2=True)
    assert not any(isinstance(m, TQ2Linear) for m in plain.modules())
    assert sum(isinstance(m, TQ2Linear) for m in qat.modules()) == 4 * 4 + 1  # qkv, proj, up, down x 4 + pointer
    assert list(plain.state_dict()) == list(qat.state_dict())  # offsets are not persistent
    _wake_up(plain)
    _wake_up(qat)
    tq2_refresh(qat, 0.0)
    ids, y = _batch()
    plain.eval(), qat.eval()
    with torch.no_grad():
        assert torch.equal(plain(ids).logits, qat(ids).logits)
    plain.train(), qat.train()
    outs = []
    for net in (plain, qat):
        torch.manual_seed(11)
        loss, tok_nll, loads = _objective(net, ids, y)
        loss.backward()
        outs.append((loss.detach(), tok_nll, loads))
    for a, b in zip(*outs):
        assert torch.equal(a, b)
    for (k, pa), pb in zip(plain.named_parameters(), qat.parameters()):
        assert (pa.grad is None and pb.grad is None) or torch.equal(pa.grad, pb.grad), k
    # and the quantizer does act once lam > 0
    tq2_refresh(qat, 0.5)
    qat.eval(), plain.eval()
    with torch.no_grad():
        assert (plain(ids).logits - qat(ids).logits).abs().max() > 1e-3


def _assert_tq2_blocks(w: torch.Tensor, name: str):
    """Every block of 256 along in_features holds at most {-a, 0, +a}, with a > 0 representable in FP16."""
    assert w.dtype == torch.float32
    blocks = w.reshape(-1, 256)
    a_blk = blocks.abs().amax(dim=-1, keepdim=True)
    assert torch.equal(a_blk.half().float(), a_blk), name
    assert ((blocks == 0) | (blocks == a_blk) | (blocks == -a_blk)).all(), name
    assert (a_blk > 0).all(), name
    return blocks, a_blk


# (2) lam = 1: exported checkpoint == training model in eval, with exact TQ2_0 blocks
def test_tq2_export_lam1_reload_trust_remote_code(tmp_path):
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(ROOT / "evals" / "bpb_heldout" / "tools"))
    from evaluar_ejecucion import cargar_firma_tokenizador, validar_checkpoint
    from train_w7 import save_hf_checkpoint_w7

    tables = build_tokenizer_tables(json.loads(TOKENIZER.read_text(encoding="utf-8"))["model"]["vocab"])
    torch.manual_seed(0)
    net = Gen27W7ForCausalLM(Gen27W7Config(**_tiny_kwargs(tables, vocab_size=16384, aligned=True), tq2_qat=True))
    net.load_tokenizer_tables(tables)
    _wake_up(net)
    tq2_refresh(net, 1.0)
    net.eval()
    dst = tmp_path / "ck_100"
    save_hf_checkpoint_w7(net, tq2_export_state_dict(net, net.state_dict(), 1.0), TOKENIZER, dst, tq2_lam=1.0)
    validar_checkpoint(dst, cargar_firma_tokenizador(TOKENIZER))

    re = AutoModelForCausalLM.from_pretrained(dst, trust_remote_code=True).eval()
    assert re.config.tq2_qat is False and re.config.tq2_lam == 1.0
    assert not any(type(m).__name__ == "TQ2Linear" for m in re.modules())
    tok = AutoTokenizer.from_pretrained(dst)
    ids = torch.tensor([[1] + tok("En un lugar de la Mancha, de cuyo nombre no quiero acordarme")["input_ids"][:40]])
    with torch.no_grad():
        a, b = net(ids).logits, re(ids).logits
    # Training uses the FP32 absmean scale, the export rounds it to FP16 (relative error <= 2^-11 per block,
    # checked below); on this model that moves the log-probs by 1.2e-3 (probabilities by 5e-5).
    diff = (a - b).abs().max().item()
    assert 0.0 < diff < 5e-3, diff

    sd = load_file(str(dst / "model.safetensors"))
    # The whole difference is that rounding: with the FP16 scale in the training offsets they agree
    with torch.no_grad():
        for name, w_latent, delta in net.tq2_targets():
            delta.copy_(sd[name] - w_latent)
        assert (net(ids).logits - b).abs().max().item() < 1e-5
    tq2_refresh(net, 1.0)

    audit = json.loads((dst / "tq2_audit.json").read_text(encoding="utf-8"))
    assert audit["lam"] == 1.0 and audit["tensores_ternarios"] == len(net.tq2_targets()) == 4 * 6 + 1
    assert audit["elementos_ternarios"] == sum(w.numel() for _, w, _ in net.tq2_targets())
    for name, w_latent, delta in net.tq2_targets():
        blocks, a_blk = _assert_tq2_blocks(sd[name], name)
        train_w = (w_latent + delta).reshape(-1, 256)  # weights the training forward used
        alpha32 = train_w.abs().amax(dim=-1, keepdim=True)
        assert torch.equal(blocks / a_blk, (train_w / alpha32).round()), name  # same trits
        assert ((a_blk - alpha32).abs() / alpha32).max() <= 2.0**-11 * (1 + 1e-5), name  # FP16 rounding of alpha


# (3) causality and PR #149 checks: 4-stream mHC (v2) and ternary QAT at lam = 1 (v3)
@pytest.fixture(scope="module", params=["mhc", "tq2_lam1"])
def eval_net(request):
    if request.param == "mhc":
        net = _tiny(4)
        _wake_up(net)
    else:
        net = _tiny(1, tq2=True)
        _wake_up(net)
        tq2_refresh(net, 1.0)
    return net.eval()


def test_causal_and_pr149(eval_net):
    net = eval_net
    gen = torch.Generator().manual_seed(1)
    seq_a = torch.randint(2, 256, (2, 32), generator=gen)
    with torch.no_grad():
        base = net(seq_a).logits
        for t in (0, 9, 17, 30):  # change token t+1 only: logits <= t must not move
            seq_b = seq_a.clone()
            seq_b[:, t + 1] = (seq_b[:, t + 1] + 7) % 254 + 2
            diff = (base[:, : t + 1] - net(seq_b).logits[:, : t + 1]).abs().max().item()
            assert diff < 1e-5, (t, diff)
            assert (base[:, t + 1] - net(seq_b).logits[:, t + 1]).abs().max().item() > 1e-4  # it does see t+1

        doc_a = torch.randint(2, 256, (2, 32), generator=gen)
        doc_a[:, 14] = 1
        doc_b = doc_a.clone()
        doc_b[:, :14] = torch.randint(2, 256, (2, 14), generator=gen)
        assert (net(doc_a).logits[:, 14:] - net(doc_b).logits[:, 14:]).abs().max().item() < 1e-5

        batch = torch.randint(2, 256, (4, 32), generator=gen)
        out4 = net(batch).logits
        assert (out4[:1] - net(batch[:1]).logits).abs().max().item() < 1e-5
        assert out4.logsumexp(-1).abs().max().item() < 1e-5

        y = torch.randint(2, 256, (2, 32), generator=gen)
        _, tok_nll, _ = net.objective(seq_a, y, use_grouped_mm=False)
        nll_fwd = -base.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        assert (tok_nll - nll_fwd).abs().max().item() < 1e-5


def test_mhc_trains_and_routes_params():
    net = _tiny(4).train()
    _wake_up(net)
    opt = NorMuonW7Optim(net, batch=4, use_ademamix=True)
    in_adam = {id(p): g["weight_decay"] for g in opt.adam.param_groups for p in g["params"]}
    mhc = {n: p for n, p in net.named_parameters() if ".mhc_" in n}
    assert len(mhc) == 2 * 4 * 7 and all(in_adam.get(id(p)) == 0.0 for p in mhc.values())
    assert net.unet_scales is None and all(layer.mix is None for layer in net.layers)
    before = {n: p.detach().clone() for n, p in mhc.items()}
    ids, y = torch.randint(2, 256, (2, 32)), torch.randint(2, 256, (2, 32))
    for step in range(3):
        net.zero_grad(set_to_none=True)
        loss, _, loads = _objective(net, ids, y)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step(step, 10)
        net.apply_router_bias_update(loads, 0.005)
    last = len(net.layers) - 1
    inert = {"layers.0.mhc_attn.alpha_pre", "layers.0.mhc_attn.b_pre", f"layers.{last}.mhc_moe.alpha_res", f"layers.{last}.mhc_moe.b_res"}
    frozen = [n for n, p in mhc.items() if n not in inert and torch.equal(before[n], p)]
    assert not frozen, frozen


def test_h_res_doubly_stochastic():
    gen = torch.Generator().manual_seed(3)
    logits = torch.eye(4) * 4.0 + 0.3 * torch.randn(4096, 4, 4, generator=gen)
    row_err = []
    for iters in (6, 50, 400):
        p = sinkhorn_knopp(logits, iters=iters)
        assert (p >= 0).all()
        assert (p.sum(-2) - 1).abs().max() < 1e-6
        row_err.append((p.sum(-1) - 1).abs().max().item())
    assert row_err[0] < 0.05 and row_err[0] > row_err[1] > row_err[2] and row_err[2] < 1e-4, row_err


# (4) alignment audit of the real presets
_TABLES: dict = {}


def _official_tables() -> dict:
    if not _TABLES:
        _TABLES.update(build_tokenizer_tables(json.loads(TOKENIZER.read_text(encoding="utf-8"))["model"]["vocab"]))
    return _TABLES


def _meta_net(preset: str, **over) -> Gen27W7ForCausalLM:
    t = _official_tables()
    cfg = make_w7_config(preset, int(t["morph_vocab_size"]), int(t["morph_nnz"]))
    for k, v in over.items():
        setattr(cfg, k, v)
    with torch.device("meta"):
        return Gen27W7ForCausalLM(cfg)


@pytest.mark.parametrize("preset", PRESETS)
def test_tq2_alignment_audit(preset):
    assert not _meta_net(preset).config.tq2_qat and not _meta_net(preset).tq2_targets()  # float by default
    net = _meta_net(preset, tq2_qat=True)
    c = net.config
    assert (c.attn_dim, c.head_dim, c.num_kv_heads, c.moe_expert_dim, c.moe_shared_dim, c.moe_topk) == (512, 64, 2, 256, 512, 3)
    assert c.moe_experts == (32 if preset.endswith("e32") else 64) and c.tq2_qat
    ternary = {n for n, _, _ in net.tq2_targets()}
    core = set()
    for i, layer in enumerate(net.layers):
        core |= {f"layers.{i}.{k}" for k in ("qkv.weight", "proj.weight", "shared_ffn.up.weight", "shared_ffn.down.weight", "w_up", "w_down")}
        assert layer.w_up.shape == (c.moe_experts, 256, 512) and layer.w_down.shape == (c.moe_experts, 512, 256)  # [E, out, in]
    missing = sorted(core - ternary)
    assert not missing, f"trunk matrices not eligible for TQ2_0: {missing}"
    for name, w, _ in net.tq2_targets():
        assert w.shape[-1] % 256 == 0 and w.shape[-2] > 64, name
    floats = {}
    for name, mod in net.named_modules():
        if isinstance(mod, torch.nn.Linear) and f"{name}.weight" not in ternary:
            floats[name] = classify_linear_for_group256(name, mod)[1]
            assert floats[name] != "eligible", name
    assert floats["head"] == floats["layers.0.router"] == "embedding_head_or_router"
    extra = sorted(ternary - core)
    print(preset, "ternarias fuera del tronco:", extra)
    print(preset, "float:", json.dumps(sorted(set(floats.items()), key=lambda kv: kv[0])))
    assert extra == ["delta_readout.k_proj.weight", "delta_readout.pred_proj.weight", "delta_readout.q_proj.weight",
                     "delta_readout.val_proj.weight", "pointer.weight", "pointer_mid.weight"]
    audit = tq2_audit(net, 1.0)
    print(preset, json.dumps({k: v for k, v in audit.items() if not k.endswith("_nombres")}))
    assert audit["mib_expertos_tq2_0"] == pytest.approx(c.moe_experts * 18 * 2 * 256 * 512 * 2.0625 / 8 / 2**20, abs=0.01)


# (6) a tiny run across the lam ramp, with resume in the middle of the ramp
def test_tq2_lambda_schedule():
    assert [tq2_lambda(s, 10, 0.2, 0.5) for s in range(1, 11)] == [0, 0, 1 / 3, 2 / 3, 1, 1, 1, 1, 1, 1]
    for steps in (604, 11953, 12345):  # the checkpoint cuts of train_w7.py: steps * p // 100
        assert tq2_lambda(steps * 10 // 100, steps, 0.20, 0.25) == 0.0
        assert tq2_lambda(steps * 25 // 100, steps, 0.20, 0.25) == 1.0
        assert 0.0 < tq2_lambda(steps * 22 // 100, steps, 0.20, 0.25) < 1.0
    assert tq2_lambda(1, 100, 0.0, 0.0) == 1.0  # medir.sh: lam = 1 from the first step


def _train_steps(net, opt, first: int, last: int, steps: int, ids, y, log: list):
    for i in range(first, last):
        step = i + 1
        lam = tq2_lambda(step, steps, 0.2, 0.5)
        tq2_refresh(net, lam)
        net.zero_grad(set_to_none=True)
        torch.manual_seed(1000 + step)  # dropout masks depend on the step only
        loss, _, loads = _objective(net, ids, y)
        assert torch.isfinite(loss)
        loss.backward()
        grads = {n: w.grad.norm().item() for n, w, _ in net.tq2_targets()}
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step(i, steps)
        net.apply_router_bias_update(loads, 0.005)
        log.append((step, lam, loss.item(), grads))


def test_tq2_tiny_training_across_ramp_and_resume(tmp_path):
    from train_w7 import load_snapshot, save_snapshot

    steps = 10
    ids, y = _batch()
    sched = {"start": 0.2, "full": 0.5, "steps": steps}
    net = _tiny(tq2=True).train()
    _wake_up(net)
    opt = NorMuonW7Optim(net, batch=4, use_ademamix=True)
    latent0 = {n: w.detach().clone() for n, w, _ in net.tq2_targets()}
    log: list = []
    _train_steps(net, opt, 0, 4, steps, ids, y, log)
    save_snapshot(tmp_path / "state.pt", 4, 0.0, net, None, opt, sched)
    at4 = {n: w.detach().clone() for n, w, _ in net.tq2_targets()}
    _train_steps(net, opt, 4, steps, steps, ids, y, log)

    lams = [r[1] for r in log]
    assert lams[0] == 0.0 and 0.0 < lams[2] < 1.0 and lams[-1] == 1.0
    assert all(all(g > 0 for g in r[3].values()) for r in log)  # STE: gradients reach every latent matrix
    for n, w, delta in net.tq2_targets():
        assert not torch.equal(w, at4[n]) and not torch.equal(w, latent0[n]), n  # optimizer moves latent weights
        assert torch.unique(w.detach()).numel() > 3, n  # latent weights stay float; the trits live in W + delta
    tq2_refresh(net, 1.0)
    for n, w, delta in net.tq2_targets():
        r = ((w + delta).detach().reshape(-1, 256).abs() / (w + delta).detach().reshape(-1, 256).abs().amax(-1, keepdim=True))
        assert torch.minimum(r, (1 - r).abs()).max() < 1e-5, n  # W + delta = alpha * q up to FP32 rounding

    # resume from step 4 in a fresh process-like setup: lam follows the schedule, same losses
    net2 = _tiny(tq2=True).train()
    opt2 = NorMuonW7Optim(net2, batch=4, use_ademamix=True)
    with pytest.raises(ValueError):
        load_snapshot(tmp_path / "state.pt", net2, None, opt2, "cpu", {"start": 0.1, "full": 0.5, "steps": steps})
    start, _ = load_snapshot(tmp_path / "state.pt", net2, None, opt2, "cpu", sched)
    log2: list = []
    _train_steps(net2, opt2, start, steps, steps, ids, y, log2)
    assert [r[:2] for r in log2] == [r[:2] for r in log[4:]]
    assert max(abs(a[2] - b[2]) for a, b in zip(log2, log[4:])) < 1e-5


# (5) FLOPs of the planned float runs (phase 1: no quantizer cost)
def _plan() -> dict[str, int]:
    out = {}
    for line in (EXP_DIR / "vast" / "plan.env").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            k, v = line.split("=", 1)
            out[k] = int(v)
    return out


def test_router_fix_matches_counted_router():
    tables = build_tokenizer_tables(_synthetic_vocab())
    f = {}
    for e in (4, 8):
        torch.manual_seed(0)
        kw = _tiny_kwargs(tables, aligned=True) | dict(moe_experts=e, tq2_qat=True)
        net = Gen27W7ForCausalLM(Gen27W7Config(**kw)).train()
        net.load_tokenizer_tables(tables)
        f[e] = _measure_math_flops(net, 1, 32, "cpu")
    assert f[8] - f[4] == 6 * 4 * 256 * (8 - 4) * 32
    # teacher of phase 2 (forward only): a third of it
    t = {e: teacher_row_flops(_tiny_e(tables, e), 32, 16, "cpu") for e in (4, 8)}
    assert t[8] - t[4] == 2 * 4 * 256 * (8 - 4) * 32


def _tiny_e(tables, e: int):
    torch.manual_seed(0)
    net = Gen27W7ForCausalLM(Gen27W7Config(**(_tiny_kwargs(tables, aligned=True) | dict(moe_experts=e)))).train()
    net.load_tokenizer_tables(tables)
    return net


@functools.lru_cache(maxsize=None)
def _row_and_fixed_flops(preset: str) -> tuple[int, int]:
    """FlopCounterMode FLOPs per 1.000-token row and per micro-batch (MorphEmbed compose), measured on a
    FLOP-equivalent model in BF16 so one row fits in 8 GB of RAM (FLOPs depend on shapes, not dtype).
    The fixed part does not depend on T, so it is taken from B=1 and B=2 at T=64."""
    small = _meta_net(preset)  # only for the config
    cfg = small.config
    cfg.moe_experts, cfg.lex_buckets, cfg.engram_buckets = 4, 4099, 1031
    torch.manual_seed(0)
    small = Gen27W7ForCausalLM(cfg)
    small.load_tokenizer_tables(_official_tables())
    small = small.to(torch.bfloat16).train()
    fixed = 2 * _measure_math_flops(small, 1, 64, "cpu") - _measure_math_flops(small, 2, 64, "cpu")
    return _measure_math_flops(small, 1, 1000, "cpu") - fixed, fixed


def _full_audit(preset: str, rows: int, micro: int, monkeypatch):
    import flops_audit_w7

    batch = 64
    full = _meta_net(preset)  # exact parameter counts and optimizer FLOPs of the real (float) model, no memory
    with torch.device("meta"):
        opt = NorMuonW7Optim(full, batch=batch, use_ademamix=True)
    # e32 and e64 differ only in the router, which the router fix adds exactly: one measurement for both
    row, fixed = _row_and_fixed_flops("unamuno_v3_e32")
    monkeypatch.setattr(flops_audit_w7, "_measure_math_flops", lambda net, bsz, seq_len, device: bsz * row + fixed)
    small_cfg = make_w7_config(preset, full.config.morph_vocab_size, full.config.morph_nnz)
    small_cfg.moe_experts = 4
    stub = type("Stub", (), {"config": small_cfg, "training": True, "train": lambda self: self})()
    return audit_flops_w7(full, opt, batch, micro, rows // batch, 1000, "cpu", use_ema=True, measure_net=stub)


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_full_run_flops_within_cap(preset, monkeypatch):
    plan = _plan()
    key = preset.rsplit("_", 1)[-1].upper()
    res = _full_audit(preset, plan[f"ROWS_FULL_{key}"], plan["MICRO"], monkeypatch)
    print(json.dumps({k: res[k] for k in ("tokens", "steps", "flops_6nd_active", "flops_extended_causal", "flops_reported", "margin_pct")}))
    print(json.dumps(res["parametros"]), json.dumps(res["breakdown"]))
    assert res["within_minigolfo_cap"] and res["flops_reported"] <= MINIGOLFO_CAP
    assert 0.8 <= res["margin_pct"] <= 1.3, res["margin_pct"]  # ~1 % margin, not more budget left unused
    assert res["breakdown"]["tq2_qat"] == 0  # the contest run is float: no quantizer cost


def test_active_params_recounted():
    """Active parameters change with respect to alberti-v4: recomputed from the real presets."""
    act = {p: count_model_params_w7(_meta_net(p))["activos"] for p in ("alberti_v4_b",) + PRESETS}
    assert act["alberti_v4_b"] == 64_600_406  # PR #193
    assert act["unamuno_v3_e32"] == 61_926_038 and act["unamuno_v3_e64"] == 62_220_950


# (7) phase 2: QAT with self-distillation from a float checkpoint (qat_tq2.py)
def test_mix_logprobs_equals_forward():
    ids, _ = _batch()
    for net in (_tiny(1), _tiny(4), _tiny(1, tq2=True)):
        _wake_up(net)
        if net.config.tq2_qat:
            tq2_refresh(net, 1.0)
        net.eval()
        with torch.no_grad():
            lp = mix_logprobs(net, net.distributions(ids, aux=False, use_grouped_mm=False), ids)
            assert torch.equal(lp, net(ids).logits)


def test_qat_phase2_distill_and_export(tmp_path):
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    sys.path.insert(0, str(ROOT / "evals" / "bpb_heldout" / "tools"))
    from evaluar_ejecucion import cargar_firma_tokenizador, validar_checkpoint
    from train_w7 import load_snapshot, save_hf_checkpoint_w7, save_snapshot

    tables = _official_tables()
    kw = _tiny_kwargs(tables, vocab_size=16384, aligned=True)
    torch.manual_seed(0)
    flt = Gen27W7ForCausalLM(Gen27W7Config(**kw))
    flt.load_tokenizer_tables(tables)
    _wake_up(flt)
    src = tmp_path / "ck_100_raw"  # float checkpoint, as phase 1 saves it
    save_hf_checkpoint_w7(flt, flt.state_dict(), TOKENIZER, src)
    assert not (src / "tq2_audit.json").exists()

    net, teacher = load_student_teacher(lambda: Gen27W7Config(**kw), src, "cpu")
    assert net.config.tq2_qat and not teacher.config.tq2_qat and not any(p.requires_grad for p in teacher.parameters())
    gen = torch.Generator().manual_seed(9)
    tok = torch.randint(2, 16384, (4, 33), generator=gen)
    tok[1, 11] = 1
    with torch.no_grad():  # lam = 0: the student is the float model
        assert torch.equal(net.eval()(tok[:, :-1]).logits, flt.eval()(tok[:, :-1]).logits)
        net.train()
        t_logp, t_idx = teacher_topk(teacher, tok[:, :-1], 64)
        _, _, kl0 = distill_loss(net, tok[:, :-1], tok[:, 1:], t_logp, t_idx, 0.5)
        assert t_logp.shape == (4, 32, 64) and (t_logp.exp().sum(-1) <= 1 + 1e-5).all()
        assert abs(kl0.item()) < 1e-6  # student == teacher -> KL = 0
        tq2_refresh(net, 1.0)
        kl_start = distill_loss(net, tok[:, :-1], tok[:, 1:], t_logp, t_idx, 0.5)[2].item()
        tq2_refresh(net, 0.0)
    assert kl_start > 1e-4  # ternarizing moves the output distribution

    frozen = freeze_for_qat(net)
    assert "tokens.weight" in frozen and "layers.0.router.weight" in frozen and "lex_embs.0.weight" in frozen
    assert not any(n in frozen for n, _, _ in net.tq2_targets()) and "head.weight" not in frozen
    # 12 steps of the recipe (CE + KL), then 6 of KL alone: on one repeated random batch the CE term memorises
    # it and pulls away from the teacher, so the distillation gradient is checked on its own
    steps, sched = 18, {"start": 0.0, "full": 0.2, "steps": 18}

    def kl_w(i):
        return 0.5 if i < 12 else 1.0

    opt = build_qat_optim(net, 4, steps, lr_scale=0.1)
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    teacher_before = {n: p.detach().clone() for n, p in teacher.named_parameters()}
    log = []
    for i in range(steps):
        log.append(qat_step(net, teacher, opt, i, steps, tok, 2, 0.2, kl_w(i), 64, "cpu"))
        if i == 4:
            save_snapshot(tmp_path / "state.pt", 5, 0.0, net, None, opt, sched)
    lams = [r["tq2_lam"] for r in log]
    assert lams[0] == pytest.approx(1 / 3, abs=1e-4) and lams[1] < 1.0 and lams[2:] == [1.0] * (steps - 2)
    assert all(r["loss"] == pytest.approx(0.5 * r["ce"] + 0.5 * r["kl"], abs=2e-5) and r["kl"] > 0 for r in log[:12])
    assert log[11]["loss"] < log[2]["loss"], [r["loss"] for r in log]  # lam = 1 from step 3: the loss goes down
    assert log[-1]["kl"] < log[12]["kl"], [r["kl"] for r in log]  # and so does the KL to the teacher
    print("fase 2 diminuta:", json.dumps({"kl_lam1_inicial": kl_start, "loss": [r["loss"] for r in log], "kl": [r["kl"] for r in log]}))
    after = dict(net.named_parameters())
    assert all(torch.equal(after[n], before[n]) for n in frozen)
    assert all(not torch.equal(after[n], before[n]) for n, _, _ in net.tq2_targets())  # latent weights move
    assert not torch.equal(after["head.weight"], before["head.weight"])  # float parameters around them too
    assert all(torch.equal(p, teacher_before[n]) for n, p in teacher.named_parameters())

    # resume from step 5: same lam and same losses
    net2, _ = load_student_teacher(lambda: Gen27W7Config(**kw), src, "cpu")
    freeze_for_qat(net2)
    opt2 = build_qat_optim(net2, 4, steps, lr_scale=0.1)
    start, _ = load_snapshot(tmp_path / "state.pt", net2, None, opt2, "cpu", sched)
    log2 = [qat_step(net2, teacher, opt2, i, steps, tok, 2, 0.2, kl_w(i), 64, "cpu") for i in range(start, steps)]
    assert [r["tq2_lam"] for r in log2] == lams[5:]
    assert max(abs(a["loss"] - b["loss"]) for a, b in zip(log2, log[5:])) < 1e-4

    # exported checkpoint: ternary by blocks, quantizer off, same logits as the student in eval
    dst = tmp_path / "ck_tq2"
    export_ck_tq2(net, TOKENIZER, dst)
    validar_checkpoint(dst, cargar_firma_tokenizador(TOKENIZER))
    sd = load_file(str(dst / "model.safetensors"))
    for name, _, _ in net.tq2_targets():
        _assert_tq2_blocks(sd[name], name)
    for name in frozen:  # the frozen tables are the phase-1 ones
        assert torch.equal(sd[name], before[name]), name
    audit = json.loads((dst / "tq2_audit.json").read_text(encoding="utf-8"))
    assert audit["lam"] == 1.0 and audit["elementos_ternarios"] == sum(w.numel() for _, w, _ in net.tq2_targets())
    re = AutoModelForCausalLM.from_pretrained(dst, trust_remote_code=True).eval()
    assert re.config.tq2_qat is False and re.config.tq2_lam == 1.0
    tq2_refresh(net, 1.0)
    net.eval()
    with torch.no_grad():
        diff = (net(tok[:, :-1]).logits - re(tok[:, :-1]).logits).abs().max().item()
    assert diff < 5e-3, diff  # FP16 rounding of the block scales, as in test (2)
    with pytest.raises(ValueError):  # a ternary checkpoint is not a valid starting point
        load_student_teacher(lambda: Gen27W7Config(**kw), dst, "cpu")


@pytest.mark.slow
def test_qat_phase2_default_flops(monkeypatch):
    """FLOPs that the default phase 2 of unamuno_v3_e32 declares (50 M tokens, batch 64, micro 4)."""
    import flops_audit_w7

    steps = 50_000_000 // 1000 // 64
    full = _meta_net("unamuno_v3_e32", tq2_qat=True)
    freeze_for_qat(full)
    with torch.device("meta"):
        opt = build_qat_optim(full, 64, steps, 0.1)
    # student: the float measurement of the phase-1 test (no frozen parameters: an upper bound)
    row, fixed = _row_and_fixed_flops("unamuno_v3_e32")
    monkeypatch.setattr(flops_audit_w7, "_measure_math_flops", lambda net, bsz, seq_len, device: bsz * row + fixed)
    small_cfg = _meta_net("unamuno_v3_e32").config
    small_cfg.moe_experts, small_cfg.lex_buckets, small_cfg.engram_buckets = 4, 4099, 1031
    stub = type("Stub", (), {"config": small_cfg, "training": True, "train": lambda self: self})()
    audit = audit_flops_w7(full, opt, 64, 4, steps, 1000, "cpu", use_ema=False, measure_net=stub)
    # teacher: forward of the same FLOP-equivalent copy, plus the router difference (2 * L * D * dE per token)
    torch.manual_seed(0)
    small = Gen27W7ForCausalLM(small_cfg)
    small.load_tokenizer_tables(_official_tables())
    small = small.to(torch.bfloat16).train()
    t_row = teacher_row_flops(small, 1000, 64, "cpu") + 2 * 18 * 512 * (32 - 4) * 1000
    res = qat_flops(audit, t_row, full.config.vocab_size)
    print("qat", json.dumps(res), json.dumps({"teacher_row": t_row, "opt": audit["breakdown"]["optimizer"]}))
    assert res["tokens"] == 49_984_000 and res["steps"] == 781
    assert res["alumno_cuantizador"] > 0 and res["profesor_forward"] > 0
    assert res["flops_declarados"] == max(res["flops_8nd_activos"], res["flops_extendida"])
    assert 0.2 < res["profesor_forward"] / res["alumno_extendida"] < 0.5  # a forward is about a third
