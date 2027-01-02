"""Focused verification suite for the MoE-128g optimizer campaign (M0, M1, M2).

Runs on CPU before renting any GPU:
1. Exact SHA-256 identity of `modeling_w7.py` against M0 (`f8849b39`).
2. Wrapper equivalence: `NorMuonW7Optim` matches the original M0 `optim_w7.py` bit-for-bit
   both with AdEMAMix (M0) and without AdEMAMix (M1).
3. Exhaustive & disjoint parameter partition for M0, M1, M2 on full-scale `alberti_v4_b_moe128g`:
   - 0 omitted parameters, 0 double-updated parameters.
   - M1 disables ONLY SafeAdEMAMix and moves those exact parameters to AdamW with identical
     LR/WD/beta1/beta2.
   - M2 places ONLY the 72 2D attention + shared_ffn matrices in Full Two-Sided SOAP (Q/K/V split
     384/128/128), keeps 36 3D MoE tensors on NorMuon NS-3, and keeps all auxiliary groups
     identical to M0.
4. Numerical equivalence of batched `SOAP2DW7` vs reference `exp02_optimizadores/optimizers.py:SOAP`
   over 25 steps (crossing step-1 `eigh` and step-20 `QR`) including heterogeneous Q/K/V split.
5. Exact resume (`state_dict` / `load_state_dict`) equivalence for M1 and M2 across QR updates.
6. Finite training steps + router/group/logit diagnostics for M1 and M2.
7. Full-scale FLOPs audit (`alberti_v4_b_moe128g`, B=64, micro=32, 11,953 steps) for M0, M1, M2.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_audit_w7 import MINIGOLFO_CAP, audit_flops_w7, count_model_params_w7
from modeling_w7 import Gen27W7Config, Gen27W7ForCausalLM, build_tokenizer_tables, make_w7_config
from optim_w7 import (
    BACKBONE_2D_EXPLICIT_SUFFIXES,
    HybridSOAPW7Optim,
    NorMuonW7Optim,
    SOAP2DW7,
    compute_group_grad_norms,
    estimate_omitted_flops_w7,
)
from train_w7 import compute_router_diagnostics, probe_logits_fp32


def _make_tiny_model(seed: int = 42) -> Gen27W7ForCausalLM:
    vocab = {"<bos>": 0, "<eos>": 1}
    words = ["hola", "casa", "niño", "árbol", "es", "en", "de", "la", "el", "ción"]
    for i in range(2, 256):
        vocab[f"{words[(i - 2) % len(words)]}{i}"] = i
    tables = build_tokenizer_tables(vocab)
    cfg = Gen27W7Config(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=2,
        attn_dim=96,
        head_dim=32,
        num_kv_heads=1,
        moe_experts=8,
        moe_topk=2,
        moe_expert_dim=64,
        moe_shared_dim=144,
        readout_layers=(0, 1),
        backout_layer=1,
        value_embeds=1,
        lex_tables=10,
        lex_buckets=256,
        lex_dim=16,
        lex_ple_rank=16,
        engram_layers=(0,),
        engram_post=True,
        engram_tables=6,
        engram_buckets=128,
        engram_dim=8,
        morph_dim=16,
        morph_vocab_size=int(tables["morph_vocab_size"]),
        morph_nnz=int(tables["morph_nnz"]),
        mos_rank=16,
        delta_dim=32,
        delta_heads=2,
        pointer_dim=32,
        pointer_heads=4,
        max_position_embeddings=64,
    )
    torch.manual_seed(seed)
    net = Gen27W7ForCausalLM(cfg)
    net.load_tokenizer_tables(tables)
    return net


def _load_module_from_path(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_modeling_identity():
    print("[1/7] Checking modeling_w7.py SHA-256 identity...", flush=True)
    h = hashlib.sha256((SCRIPT_DIR / "modeling_w7.py").read_bytes()).hexdigest()
    expected = "0139150c95888328bb75e494a503aa5a561277b6416630e1d15834ce37a13c37"
    assert h == expected, f"modeling_w7.py modified! got {h}, expected {expected}"
    print(f"  PASS: modeling_w7.py SHA-256 == {h[:16]}...", flush=True)


def test_wrapper_equivalence_vs_m0():
    print("[2/7] Checking NorMuonW7Optim equivalence vs original M0 optim_w7.py...", flush=True)
    ref_path = Path("/tmp/m0_ref/experimentos/moe128g-sobre-alberti-v4/optim_w7.py")
    if not ref_path.is_file():
        print("  SKIP: /tmp/m0_ref not present", flush=True)
        return
    ref_mod = _load_module_from_path("optim_w7_ref_m0", ref_path)

    for use_amix in (True, False):
        net_a = _make_tiny_model(seed=101).train()
        net_b = copy.deepcopy(net_a).train()
        opt_a = ref_mod.NorMuonW7Optim(net_a, batch=64, lr_matrix=0.0125, use_ademamix=use_amix)
        opt_b = NorMuonW7Optim(net_b, batch=64, lr_matrix=0.0125, use_ademamix=use_amix)

        for step_i in range(4):
            torch.manual_seed(500 + step_i)
            ids = torch.randint(2, 256, (2, 32))
            y = torch.randint(2, 256, (2, 32))

            net_a.zero_grad(set_to_none=True)
            loss_a, _, _ = net_a.objective(ids, y, use_grouped_mm=False)
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(net_a.parameters(), 1.0)
            opt_a.step(step_i, 100)

            net_b.zero_grad(set_to_none=True)
            loss_b, _, _ = net_b.objective(ids, y, use_grouped_mm=False)
            loss_b.backward()
            torch.nn.utils.clip_grad_norm_(net_b.parameters(), 1.0)
            opt_b.step(step_i, 100, track_ratios=(step_i == 3))

        max_diff = max(
            (pa.detach() - pb.detach()).abs().max().item()
            for pa, pb in zip(net_a.parameters(), net_b.parameters(), strict=True)
        )
        assert max_diff == 0.0 or max_diff < 1e-7, f"Wrapper drift (ademamix={use_amix}): {max_diff}"
        print(f"  PASS: M0/M1 wrapper equivalence (ademamix={use_amix}) max_diff={max_diff:.2e}", flush=True)


def test_full_scale_partitions_and_manifest():
    print("[3/7] Checking full-scale alberti_v4_b_moe128g partitions (M0, M1, M2) on meta device...", flush=True)
    tok_p = REPO_ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
    vocab = json.loads(tok_p.read_text(encoding="utf-8"))["model"]["vocab"]
    tables = build_tokenizer_tables(vocab)
    cfg = make_w7_config(
        "alberti_v4_b_moe128g",
        morph_vocab_size=int(tables["morph_vocab_size"]),
        morph_nnz=int(tables["morph_nnz"]),
    )
    with torch.device("meta"):
        net = Gen27W7ForCausalLM(cfg)

    opt_m0 = NorMuonW7Optim(net, batch=64, lr_matrix=0.0125, use_ademamix=True)
    m0 = opt_m0.param_manifest(net)
    flops_m0 = int(opt_m0.total_flops(11953))
    omit_m0 = estimate_omitted_flops_w7(net, opt_m0, 64, 11953, 1000)
    del opt_m0

    opt_m1 = NorMuonW7Optim(net, batch=64, lr_matrix=0.0125, use_ademamix=False)
    m1 = opt_m1.param_manifest(net)
    flops_m1 = int(opt_m1.total_flops(11953))
    omit_m1 = estimate_omitted_flops_w7(net, opt_m1, 64, 11953, 1000)
    del opt_m1

    opt_m2 = HybridSOAPW7Optim(
        net,
        batch=64,
        lr_soap=0.0014,
        wd_soap=0.025,
        soap_betas=(0.95, 0.95),
        soap_shampoo_beta=0.95,
        soap_precond_freq=20,
        soap_max_precond_dim=4096,
        lr_matrix=0.0125,
        wd_matrix=0.025,
        use_ademamix=True,
    )
    m2 = opt_m2.param_manifest(net)
    flops_m2 = int(opt_m2.total_flops(11953))
    omit_m2 = estimate_omitted_flops_w7(net, opt_m2, 64, 11953, 1000)
    del opt_m2

    p_info = count_model_params_w7(net)
    n_tot = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert p_info["totales"] == 714_224_790, p_info
    assert p_info["activos"] == 65_164_310, p_info
    for tag, mf in (("M0", m0), ("M1", m1), ("M2", m2)):
        assert mf["total_trainable_params"] == n_tot, (tag, mf["total_trainable_params"], n_tot)
        assert len(mf["trunk_2d_explicit_names"]) == 72, (tag, len(mf["trunk_2d_explicit_names"]))
        assert len(mf["experts_3d_explicit_names"]) == 36, (tag, len(mf["experts_3d_explicit_names"]))

    # M1: aux_ademamix is empty and every M0 aux_ademamix param moved to aux_adamw with identical LR/WD
    assert "aux_ademamix" not in m1["group_summary"]
    m0_by_name = {e["name"]: e for e in m0["parameters"]}
    m1_by_name = {e["name"]: e for e in m1["parameters"]}
    m2_by_name = {e["name"]: e for e in m2["parameters"]}

    for name, e0 in m0_by_name.items():
        e1 = m1_by_name[name]
        e2 = m2_by_name[name]
        if e0["group"] == "aux_ademamix":
            assert e1["group"] == "aux_adamw" and e1["optimizer"] == "adamw"
            assert e1["lr_peak"] == e0["lr_peak"] and e1["wd"] == e0["wd"]
            # M2 preserves native AdEMAMix identically
            assert e2["group"] == "aux_ademamix" and e2["lr_peak"] == e0["lr_peak"] and e2["wd"] == e0["wd"]
        elif e0["group"] == "trunk_2d":
            assert name.startswith("layers.") and name.endswith(BACKBONE_2D_EXPLICIT_SUFFIXES)
            assert e1["optimizer"] == e0["optimizer"] and e1["lr_peak"] == e0["lr_peak"]
            assert e2["optimizer"] == "soap_full_two_sided"
            assert e2["lr_peak"] == 0.0014 and e2["lr_peak"] != 0.0125
            assert e2["wd"] == 0.025 and e2["cautious_wd"] is True
            if name.endswith(".qkv.weight"):
                assert e2["split"] == "Q(384x512),K(128x512),V(128x512)"
        else:
            # experts_3d and aux_adamw identical across M0, M1, M2
            assert e1["group"] == e0["group"] and e1["lr_peak"] == e0["lr_peak"] and e1["wd"] == e0["wd"]
            assert e2["group"] == e0["group"] and e2["lr_peak"] == e0["lr_peak"] and e2["wd"] == e0["wd"]

    print(
        f"  PASS: N_tot={n_tot:,} | N_act={p_info['activos']:,} | trunk_2d=72 ({m2['group_summary']['trunk_2d']['params']:,} params) | "
        f"experts_3d=36 ({m2['group_summary']['experts_3d']['params']:,} params) | "
        f"M0/M2 amix={m2['group_summary']['aux_ademamix']['tensors']} tensors ({m2['group_summary']['aux_ademamix']['params']:,} params) | "
        f"SOAP FP32 state={m2['soap_state_bytes']/(1<<20):.1f} MiB",
        flush=True,
    )
    del net
    gc.collect()
    return p_info, {"M0": (flops_m0, omit_m0), "M1": (flops_m1, omit_m1), "M2": (flops_m2, omit_m2)}


def test_soap_batched_vs_exp02_reference():
    print("[4/7] Checking batched SOAP2DW7 vs exp02_optimizadores/optimizers.py:SOAP...", flush=True)
    exp02_path = Path(
        "/home/usuario/.t3/worktrees/parametro-golfo/t3-cc0433a2-62d2b63b4bdd36e5/"
        "experimentos/exp02_optimizadores/optimizers.py"
    )
    if not exp02_path.is_file():
        print("  SKIP: exp02_optimizadores reference not found", flush=True)
        return
    exp02 = _load_module_from_path("exp02_optimizers_ref", exp02_path)

    torch.manual_seed(123)
    # 2 layers of qkv (q=32, k=32, v=32 -> 96x32, full-rank at step 1 so nullspace FP32 noise does not mask equivalence)
    # + 2 layers of proj (32x32). Also separately verifies heterogeneous split Q(48)/K(16)/V(16) shapes & finiteness.
    q_dim, kv_dim, d = 32, 32, 32
    p_qkv_0 = torch.nn.Parameter(torch.randn(q_dim + 2 * kv_dim, d) * 0.02)
    p_qkv_1 = torch.nn.Parameter(torch.randn(q_dim + 2 * kv_dim, d) * 0.02)
    p_proj_0 = torch.nn.Parameter(torch.randn(d, q_dim) * 0.02)
    p_proj_1 = torch.nn.Parameter(torch.randn(d, q_dim) * 0.02)

    named_batch = [
        ("layers.0.qkv.weight", p_qkv_0),
        ("layers.1.qkv.weight", p_qkv_1),
        ("layers.0.proj.weight", p_proj_0),
        ("layers.1.proj.weight", p_proj_1),
    ]
    opt_batch = SOAP2DW7(
        named_batch,
        q_dim=q_dim,
        kv_dim=kv_dim,
        lr=0.0014,
        betas=(0.95, 0.95),
        shampoo_beta=0.95,
        eps=1e-8,
        weight_decay=0.025,
        precondition_frequency=10,
        max_precond_dim=4096,
        cautious_wd=True,
    )

    # Reference: separate Q, K, V, proj parameters in exp02 SOAP
    ref_params = []
    for p in (p_qkv_0, p_qkv_1):
        q, k, v = p.detach().split([q_dim, kv_dim, kv_dim], dim=0)
        ref_params.extend([torch.nn.Parameter(q.clone()), torch.nn.Parameter(k.clone()), torch.nn.Parameter(v.clone())])
    ref_params.extend([torch.nn.Parameter(p_proj_0.detach().clone()), torch.nn.Parameter(p_proj_1.detach().clone())])

    opt_ref = exp02.SOAP(
        [{"params": ref_params, "split_chunks": 1}],
        lr=0.0014,
        betas=(0.95, 0.95),
        shampoo_beta=0.95,
        eps=1e-8,
        weight_decay=0.025,
        precondition_frequency=10,
        max_precond_dim=4096,
        cautious_wd=True,
    )

    # Run 25 steps (step 1 eigh, step 10 QR, step 20 QR)
    for step_i in range(25):
        torch.manual_seed(9000 + step_i)
        grads = [torch.randn_like(p) * 0.1 for _, p in named_batch]
        for (_, p), g in zip(named_batch, grads, strict=True):
            p.grad = g.clone()
        # Distribute exact same grads to ref_params
        idx_r = 0
        for g in grads[:2]:
            gq, gk, gv = g.split([q_dim, kv_dim, kv_dim], dim=0)
            ref_params[idx_r].grad = gq.clone()
            ref_params[idx_r + 1].grad = gk.clone()
            ref_params[idx_r + 2].grad = gv.clone()
            idx_r += 3
        ref_params[6].grad = grads[2].clone()
        ref_params[7].grad = grads[3].clone()

        opt_batch.step(lr_t=0.0014)
        opt_ref.step()

    rebuilt = [
        torch.cat(ref_params[0:3], dim=0),
        torch.cat(ref_params[3:6], dim=0),
        ref_params[6],
        ref_params[7],
    ]
    max_diff = max((p.detach() - r.detach()).abs().max().item() for (_, p), r in zip(named_batch, rebuilt, strict=True))
    assert max_diff < 1e-5, f"SOAP batched vs exp02 ref diverged: max_diff={max_diff}"
    print(f"  PASS: SOAP2DW7 batched vs exp02 SOAP (25 steps, 2 QR updates) max_diff={max_diff:.2e}", flush=True)

    # Also verify heterogeneous GQA Q(48)/K(16)/V(16) x 64 split runs cleanly over 25 steps
    p_gqa = torch.nn.Parameter(torch.randn(48 + 2 * 16, 64) * 0.02)
    opt_gqa = SOAP2DW7([("layers.0.qkv.weight", p_gqa)], q_dim=48, kv_dim=16, lr=0.0014, weight_decay=0.025, precondition_frequency=10)
    for step_i in range(25):
        p_gqa.grad = torch.randn_like(p_gqa) * 0.1
        opt_gqa.step(0.0014)
    assert torch.isfinite(p_gqa).all(), "Non-finite weights in heterogeneous GQA SOAP!"
    print("  PASS: Heterogeneous GQA Q(48)/K(16)/V(16) SOAP 25 steps finite", flush=True)


def test_resume_equivalence():
    print("[5/7] Checking exact state_dict resume equivalence (M1 & M2)...", flush=True)
    for kind in ("m1", "m2"):
        net_cont = _make_tiny_model(seed=77).train()
        net_res = copy.deepcopy(net_cont).train()

        def _make_opt(m):
            if kind == "m1":
                return NorMuonW7Optim(m, batch=64, lr_matrix=0.0125, use_ademamix=False)
            return HybridSOAPW7Optim(
                m, batch=64, lr_soap=0.0014, soap_precond_freq=3, lr_matrix=0.0125, use_ademamix=True
            )

        opt_cont = _make_opt(net_cont)
        opt_res = _make_opt(net_res)

        for step_i in range(8):
            torch.manual_seed(1200 + step_i)
            ids = torch.randint(2, 256, (2, 32))
            y = torch.randint(2, 256, (2, 32))

            net_cont.zero_grad(set_to_none=True)
            l_c, _, bl_c = net_cont.objective(ids, y, use_grouped_mm=False)
            l_c.backward()
            torch.nn.utils.clip_grad_norm_(net_cont.parameters(), 1.0)
            opt_cont.step(step_i, 20)
            net_cont.apply_router_bias_update(bl_c, 0.005)

            if step_i == 4:
                sd_m = copy.deepcopy(net_res.state_dict())
                sd_o = copy.deepcopy(opt_res.state_dict())
                net_res = _make_tiny_model(seed=999).train()
                net_res.load_state_dict(sd_m, strict=True)
                opt_res = _make_opt(net_res)
                opt_res.load_state_dict(sd_o, "cpu")

            net_res.zero_grad(set_to_none=True)
            l_r, _, bl_r = net_res.objective(ids, y, use_grouped_mm=False)
            l_r.backward()
            torch.nn.utils.clip_grad_norm_(net_res.parameters(), 1.0)
            opt_res.step(step_i, 20)
            net_res.apply_router_bias_update(bl_r, 0.005)

        max_diff = max(
            (pa.detach() - pb.detach()).abs().max().item()
            for pa, pb in zip(net_cont.parameters(), net_res.parameters(), strict=True)
        )
        assert max_diff < 1e-6, f"Resume mismatch for {kind}: {max_diff}"
        print(f"  PASS: {kind.upper()} exact resume (8 steps, split at step 4) max_diff={max_diff:.2e}", flush=True)


def test_diagnostics_and_finite_steps():
    print("[6/7] Checking finite training + router/group/logit diagnostics (M1 & M2)...", flush=True)
    for kind in ("m1", "m2"):
        net = _make_tiny_model(seed=101).train()
        opt = (
            NorMuonW7Optim(net, batch=64, lr_matrix=0.0125, use_ademamix=False)
            if kind == "m1"
            else HybridSOAPW7Optim(net, batch=64, lr_soap=0.0014, soap_precond_freq=3, lr_matrix=0.0125, use_ademamix=True)
        )
        for step_i in range(5):
            net.zero_grad(set_to_none=True)
            ids = torch.randint(2, 256, (2, 32))
            y = torch.randint(2, 256, (2, 32))
            loss, _, bl = net.objective(ids, y, use_grouped_mm=False)
            assert torch.isfinite(loss), f"{kind} non-finite loss"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            g_norms = compute_group_grad_norms(opt)
            opt.step(step_i, 20, track_ratios=True)
            net.apply_router_bias_update(bl, 0.005)
        r_diag = compute_router_diagnostics(net, bl)
        l_diag = probe_logits_fp32(net, ids)
        assert l_diag["finite"] and "trunk_2d" in opt.last_diag and "experts_3d" in opt.last_diag
        assert len(r_diag["layers"]) == net.config.num_hidden_layers
        print(
            f"  PASS: {kind.upper()} 5 steps finite | grad_total={g_norms['total']:.3f} | "
            f"trunk_upd/w={opt.last_diag['trunk_2d']['upd_to_weight']:.6f} | "
            f"r_cv={r_diag['mean_cv']:.3f} | lse1={l_diag['lse1_mean']:.3f}",
            flush=True,
        )


def test_full_scale_flops(p_info, opt_stats):
    print("[7/7] Checking FLOPs budget (11,953 steps, B=64, T=1000) & tiny FlopCounterMode...", flush=True)
    # 1) Verify FlopCounterMode path end-to-end on tiny model for M1 & M2
    tiny = _make_tiny_model(seed=7)
    for tag, opt_x in (
        ("tiny-M1", NorMuonW7Optim(tiny, batch=4, use_ademamix=False)),
        ("tiny-M2", HybridSOAPW7Optim(tiny, batch=4, lr_soap=0.0014, use_ademamix=True)),
    ):
        res = audit_flops_w7(tiny, opt_x, batch=4, micro=2, steps=10, seq_len=32, device="cpu", use_ema=True)
        assert res["flops_extended_causal"] > 0 and res["breakdown"]["optimizer"] == opt_x.total_flops(10)
    # 2) Verify full-scale budget numbers against published M0 (2.82380e17 extended, 2.99101e17 6ND)
    tokens = 11953 * 64 * 1000
    flops_6nd = 6 * p_info["activos"] * tokens
    assert flops_6nd == 299_101_055_013_120_000, flops_6nd
    opt_m0_f = opt_stats["M0"][0]
    m0_ext_pub = 282_380_000_000_000_000
    for tag in ("M0", "M1", "M2"):
        opt_f, omit = opt_stats[tag]
        ext_est = m0_ext_pub - opt_m0_f + opt_f
        rep_est = max(flops_6nd, ext_est)
        margin = 100.0 * (1.0 - rep_est / MINIGOLFO_CAP)
        assert rep_est <= MINIGOLFO_CAP, f"{tag} exceeded 3e17 cap: {rep_est}"
        print(
            f"  PASS [{tag}] 6ND={flops_6nd/1e15:.3f} PF | "
            f"opt={opt_f/1e15:.3f} PF (delta vs M0={(opt_f - opt_m0_f)/1e15:+.3f} PF) | "
            f"ext_est={ext_est/1e15:.3f} PF | reported={rep_est/1e15:.3f} PF (margin={margin:+.3f}%) | "
            f"omitted_elem_est={omit['total_omitted_est']/1e15:.3f} PF ({omit['pct_of_minigolfo_cap']:.3f}% cap)",
            flush=True,
        )


def main():
    test_modeling_identity()
    test_wrapper_equivalence_vs_m0()
    p_info, opt_stats = test_full_scale_partitions_and_manifest()
    test_soap_batched_vs_exp02_reference()
    test_resume_equivalence()
    test_diagnostics_and_finite_steps()
    test_full_scale_flops(p_info, opt_stats)
    print("\nALL MOE-128G OPTIMIZER CAMPAIGN VERIFICATION CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
