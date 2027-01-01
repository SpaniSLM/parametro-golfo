"""Tests en CPU de alberti-v4-mhc4 (alberti-v4 + mHC opcional).

Ejecutar desde la raíz del repositorio:  python -m pytest -q experimentos/alberti-v4-mhc4/tests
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

from flops_audit_w7 import MINIGOLFO_CAP, _measure_math_flops, audit_flops_w7  # noqa: E402
from modeling_w7 import Gen27W7Config, Gen27W7ForCausalLM, build_tokenizer_tables, make_w7_config, sinkhorn_knopp  # noqa: E402
from optim_w7 import NorMuonW7Optim  # noqa: E402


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


def _tiny_kwargs(tables: dict, vocab_size: int = 256) -> dict:
    # Same tiny shape as alberti-v4's own test_integrity_w7.py (VE on, as in the submitted preset).
    return dict(
        vocab_size=vocab_size, hidden_size=128, num_hidden_layers=4, attn_dim=96, head_dim=32, num_kv_heads=1,
        moe_experts=8, moe_topk=2, moe_expert_dim=64, moe_shared_dim=128, readout_layers=(1, 2), backout_layer=2,
        value_embeds=2, lex_tables=10, lex_buckets=512, lex_dim=16, lex_ple_rank=16, engram_layers=(1, 2),
        engram_post=True, engram_tables=6, engram_buckets=256, engram_dim=8, morph_dim=16,
        morph_vocab_size=int(tables["morph_vocab_size"]), morph_nnz=int(tables["morph_nnz"]), mos_rank=16,
        delta_dim=32, delta_heads=2, pointer_dim=32, pointer_heads=4, max_position_embeddings=64,
    )


def _wake_up(net: torch.nn.Module) -> None:
    """Give every zero-initialised gate/scale a random value and mHC a real (non-identity) mixing."""
    torch.manual_seed(777)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if ".alpha_" in name:
                p.fill_(1.0)
            elif p.abs().max().item() < 1e-6:
                p.normal_(0.0, 0.25)


def _tiny(mhc_streams: int, cls=Gen27W7ForCausalLM, cfg_cls=Gen27W7Config, seed: int = 42):
    tables = build_tokenizer_tables(_synthetic_vocab())
    kw = _tiny_kwargs(tables)
    if mhc_streams is not None:
        kw["mhc_streams"] = mhc_streams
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


# (a) --mhc-streams 1 is alberti-v4 bit for bit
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

    gen = torch.Generator().manual_seed(5)
    ids = torch.randint(2, 256, (2, 32), generator=gen)
    ids[0, 13] = 1
    y = torch.randint(2, 256, (2, 32), generator=gen)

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


# (b) causality and PR #149 checks with 4-stream mHC
@pytest.fixture(scope="module")
def mhc_net():
    net = _tiny(4)
    _wake_up(net)
    return net.eval()


def test_mhc_causal_and_pr149(mhc_net):
    net = mhc_net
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
    # Structurally inert, as in PR #190: layer 0 reads 4 identical copies (H_pre has no effect) and the last
    # H_res cannot change the stream mean that the head reads. Everything else must learn.
    last = len(net.layers) - 1
    inert = {"layers.0.mhc_attn.alpha_pre", "layers.0.mhc_attn.b_pre", f"layers.{last}.mhc_moe.alpha_res", f"layers.{last}.mhc_moe.b_res"}
    frozen = [n for n, p in mhc.items() if n not in inert and torch.equal(before[n], p)]
    assert not frozen, frozen


# (c) H_res is doubly stochastic
def test_h_res_doubly_stochastic(mhc_net):
    """Sinkhorn of PR #190 (6 iterations): columns sum to 1 exactly (the last step normalises them), rows
    only approximately (near-diagonal matrices converge slowly); more iterations close the gap."""
    gen = torch.Generator().manual_seed(3)
    logits = torch.eye(4) * 4.0 + 0.3 * torch.randn(4096, 4, 4, generator=gen)
    row_err = []
    for iters in (6, 50, 400):
        p = sinkhorn_knopp(logits, iters=iters)
        assert (p >= 0).all()
        assert (p.sum(-2) - 1).abs().max() < 1e-6
        row_err.append((p.sum(-1) - 1).abs().max().item())
    assert row_err[0] < 0.05 and row_err[0] > row_err[1] > row_err[2] and row_err[2] < 1e-4, row_err

    mhc = mhc_net.layers[1].mhc_moe
    xs = torch.randn(2, 16, 4, mhc_net.config.hidden_size, generator=gen)
    with torch.no_grad():
        h_in, h_post, h_res = mhc.read(xs)
        assert (h_res >= 0).all() and (h_res.sum(-2) - 1).abs().max() < 1e-6  # rows: see above
        # column-stochastic mixing keeps the stream mean: the injections outside the blocks rely on it
        mixed = mhc.write(xs, torch.zeros_like(h_in), h_post, h_res)
        assert (mixed.mean(2) - xs.mean(2)).abs().max() < 1e-5


# (d) FLOPs of the planned runs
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
        kw = _tiny_kwargs(tables) | dict(moe_experts=e, mhc_streams=4)
        net = Gen27W7ForCausalLM(Gen27W7Config(**kw)).train()
        net.load_tokenizer_tables(tables)
        f[e] = _measure_math_flops(net, 1, 32, "cpu")
    assert f[8] - f[4] == 6 * 4 * 128 * (8 - 4) * 32


_TABLES: dict = {}


def _official_tables() -> dict:
    if not _TABLES:
        _TABLES.update(build_tokenizer_tables(json.loads(TOKENIZER.read_text(encoding="utf-8"))["model"]["vocab"]))
    return _TABLES


@functools.lru_cache(maxsize=None)
def _row_and_fixed_flops(mhc_streams: int) -> tuple[int, int]:
    """FlopCounterMode FLOPs per 1.000-token row and per micro-batch (MorphEmbed compose), measured on a
    FLOP-equivalent model in BF16 so one row fits in 8 GB of RAM (FLOPs depend on shapes, not dtype).
    The fixed part does not depend on T, so it is taken from B=1 and B=2 at T=64 (B=2, T=1000 needs ~10 GB)."""
    tables = _official_tables()
    cfg = make_w7_config("alberti_v4_b", int(tables["morph_vocab_size"]), int(tables["morph_nnz"]), mhc_streams=mhc_streams)
    cfg.moe_experts, cfg.lex_buckets, cfg.engram_buckets = 4, 4099, 1031
    torch.manual_seed(0)
    small = Gen27W7ForCausalLM(cfg)
    small.load_tokenizer_tables(tables)
    small = small.to(torch.bfloat16).train()
    fixed = 2 * _measure_math_flops(small, 1, 64, "cpu") - _measure_math_flops(small, 2, 64, "cpu")
    return _measure_math_flops(small, 1, 1000, "cpu") - fixed, fixed


def _full_audit(mhc_streams: int, rows: int, micro: int, monkeypatch):
    import flops_audit_w7

    batch = 64
    tables = _official_tables()
    mv, mn = int(tables["morph_vocab_size"]), int(tables["morph_nnz"])
    with torch.device("meta"):  # exact parameter counts and optimizer FLOPs of the real model, no memory
        full = Gen27W7ForCausalLM(make_w7_config("alberti_v4_b", mv, mn, mhc_streams=mhc_streams))
        opt = NorMuonW7Optim(full, batch=batch, use_ademamix=True)
    row, fixed = _row_and_fixed_flops(mhc_streams)
    monkeypatch.setattr(flops_audit_w7, "_measure_math_flops", lambda net, bsz, seq_len, device: bsz * row + fixed)
    small_cfg = make_w7_config("alberti_v4_b", mv, mn, mhc_streams=mhc_streams)
    small_cfg.moe_experts = 4
    stub = type("Stub", (), {"config": small_cfg, "training": True, "train": lambda self: self})()
    return audit_flops_w7(full, opt, batch, micro, rows // batch, 1000, "cpu", use_ema=True, measure_net=stub)


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["alberti", "mhc"])
def test_full_run_flops_within_cap(arm, monkeypatch):
    plan = _plan()
    n = 1 if arm == "alberti" else 4
    res = _full_audit(n, plan[f"ROWS_FULL_{arm.upper()}"], plan["MICRO"], monkeypatch)
    print(json.dumps({k: res[k] for k in ("tokens", "steps", "flops_6nd_active", "flops_extended_causal", "flops_reported", "margin_pct")}))
    print(json.dumps(res["parametros"]), json.dumps(res["breakdown"]))
    assert res["within_minigolfo_cap"] and res["flops_reported"] <= MINIGOLFO_CAP
    assert min(res["tokens"] // 1000, 500_000) <= 500_000
    if arm == "alberti":  # PR #193: 6ND = 2,9651e17 and FlopCounterMode extended = 2,9240e17 (micro 32)
        assert res["tokens"] == 764_992_000 and abs(res["flops_6nd_active"] / 2.9651e17 - 1) < 1e-4
        assert abs(res["flops_extended_causal"] / 2.9240e17 - 1) < 5e-3
    ab = _full_audit(n, plan[f"ROWS_ABL_{arm.upper()}"], plan["MICRO"], monkeypatch)
    print("ablacion", json.dumps({k: ab[k] for k in ("tokens", "steps", "flops_6nd_active", "flops_extended_causal", "flops_reported")}))
    assert 0.04 < ab["flops_reported"] / MINIGOLFO_CAP < 0.06


# (e) export + reload exactly as evaluar_ejecucion.py / lm-eval do it
def test_hf_export_reload_trust_remote_code(tmp_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(ROOT / "evals" / "bpb_heldout" / "tools"))
    from evaluar_ejecucion import cargar_firma_tokenizador, validar_checkpoint
    from train_w7 import save_hf_checkpoint_w7

    tables = build_tokenizer_tables(json.loads(TOKENIZER.read_text(encoding="utf-8"))["model"]["vocab"])
    kw = _tiny_kwargs(tables, vocab_size=16384) | dict(hidden_size=64, attn_dim=64, head_dim=32, moe_shared_dim=64, mhc_streams=4)
    torch.manual_seed(0)
    net = Gen27W7ForCausalLM(Gen27W7Config(**kw))
    net.load_tokenizer_tables(tables)
    _wake_up(net)
    net.eval()
    dst = tmp_path / "ck_100"
    save_hf_checkpoint_w7(net, net.state_dict(), TOKENIZER, dst)
    validar_checkpoint(dst, cargar_firma_tokenizador(TOKENIZER))

    re = AutoModelForCausalLM.from_pretrained(dst, trust_remote_code=True).eval()
    tok = AutoTokenizer.from_pretrained(dst)
    ids = torch.tensor([[1] + tok("En un lugar de la Mancha, de cuyo nombre no quiero acordarme")["input_ids"][:40]])
    with torch.no_grad():
        a, b = net(ids).logits, re(ids).logits
    assert re.config.mhc_streams == 4
    assert torch.equal(a, b)
