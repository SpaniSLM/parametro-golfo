#!/usr/bin/env python3
"""Tests completos para GolfoMoEV4ForCausalLM (Vía 2 custom v4, trust_remote_code=True).

Comprueba:
1. Presupuesto de parámetros y auditoría estricta <= 3,00e17 FLOPs (los 3 presets).
2. Invariancia causal + aislamiento entre documentos (<eos>=1) + aislamiento entre filas del lote (PR #149).
3. Equivalencia matemática exacta de compute_multibranch_nll (chunked) vs forward() log-probs.
4. Guardado autocontenido (incl. buffers ByteLevel canon/suf3/ps + SplineKAN7 FP32) + AutoModel reload + lm_eval.
5. Equivalencia grouped_mm vs loop y SDPA vs FlexAttention (CUDA BF16).
6. Particionado NorMuon V5 (verificando que .coeff, tablas, routers, gates y convs NO van a Muon) + 3 pasos + EMA.
7. (Opcional --bench) Benchmark GPU en A100/L4 con throughput (tok/s), VRAM y ETA real para ~1,95B tokens.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from configuration_golfo_moe_v4 import PRESET_NAMES, GolfoMoEV4Config, get_preset_config  # noqa: E402
from modeling_golfo_moe_v4 import (  # noqa: E402
    FineGrainedMoEV4,
    GolfoMoEV4ForCausalLM,
    compute_multibranch_nll,
    count_params_v4,
    estimate_flops_v4,
    save_checkpoint_v4,
)
from optim_v4 import NorMuonV5V4  # noqa: E402
from train_v4 import EMAHelper, build_flex_doc_mask, compute_max_legal_steps  # noqa: E402

TOKENIZER_JSON = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
TASKS_DIR = ROOT / "evals" / "bpb_heldout" / "tasks"


def _toy_config() -> GolfoMoEV4Config:
    return GolfoMoEV4Config(
        vocab_size=16384,
        max_position_embeddings=1000,
        num_hidden_layers=4,
        hidden_size=128,
        attn_dim=128,
        head_dim=32,
        num_key_value_heads=2,
        shared_intermediate_size=128,
        moe_intermediate_size=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        lex_buckets=2048,
        lex_dim=16,
        ple_rank=16,
        engram_layers=(1, 3),
        engram_buckets=1024,
        engram_dim=16,
        rosa_mid_layer=2,
        pointer_dim=16,
        pointer_heads=2,
        pointer_mid_layer=2,
    )


def _activate_branches(net: GolfoMoEV4ForCausalLM) -> None:
    with torch.no_grad():
        if hasattr(net.model, "smear_lag"):
            net.model.smear_lag.fill_(0.15)
        if hasattr(net.model, "smear_lag2"):
            net.model.smear_lag2.fill_(0.10)
        if hasattr(net.model, "lex_mem"):
            net.model.lex_mem.gate.weight.normal_(0.0, 0.2)
        if hasattr(net.model, "rosa0_scale"):
            net.model.rosa0_scale.fill_(0.2)
            net.model.rosa0_gate.weight.normal_(0.0, 0.2)
        if hasattr(net.model, "rosam_scale"):
            net.model.rosam_scale.fill_(0.2)
            net.model.rosam_gate.weight.normal_(0.0, 0.2)
        if hasattr(net.model, "unet_scales"):
            net.model.unet_scales.fill_(0.2)
        if hasattr(net.model, "x0_lambdas"):
            net.model.x0_lambdas.fill_(0.1)
        if hasattr(net.model, "readout_weights"):
            net.model.readout_weights.normal_(0.0, 0.2)
        net.model.branch_router.weight.normal_(0.0, 0.2)
        net.model.branch_router.bias.fill_(0.0)
        net.model.logit_scale.fill_(1.05)
        net.model.logit_bias.fill_(-0.02)
        for eg in net.model.engrams.values():
            if eg.dw_weight is not None:
                eg.dw_weight.normal_(0.0, 0.05)
        for layer in net.model.layers:
            if layer.use_conv:
                layer.conv_a.normal_(0.0, 0.05)
                layer.conv_c.normal_(0.0, 0.05)
            if layer.use_ple:
                layer.ple_gate.weight.normal_(0.0, 0.2)
            if layer.self_attn.use_gated_attention:
                layer.self_attn.attn_gate.weight.normal_(0.0, 0.1)
            if isinstance(layer.mlp, FineGrainedMoEV4):
                layer.mlp.e_score_correction_bias.copy_(
                    torch.linspace(-0.2, 0.2, net.config.n_routed_experts, device=layer.mlp.e_score_correction_bias.device)
                )
                if layer.mlp.shared_gate is not None:
                    layer.mlp.shared_gate.weight.normal_(0.0, 0.1)
                if layer.mlp.expert_act is not None:
                    layer.mlp.expert_act.coeff.add_(torch.randn_like(layer.mlp.expert_act.coeff) * 0.05)


def test_budget() -> None:
    print("\n=== 1. Conteo de parámetros y auditoría estricta de FLOPs (V4, regla 500k filas) ===")
    for name in PRESET_NAMES:
        cfg = get_preset_config(name)
        bsz = 64 if ("500m" in name or "750m" in name) else 128
        with torch.device("meta"):
            net = GolfoMoEV4ForCausalLM(cfg)
            opt = NorMuonV5V4(net, batch=bsz, use_fused=False)
        p = count_params_v4(net)
        steps = compute_max_legal_steps(cfg, p, opt.step_flops(), batch=bsz, max_flops=3.0e17, max_rows=2_000_000)
        toks = steps * bsz * cfg.max_position_embeddings
        ep = toks / 500_000_000.0
        f = estimate_flops_v4(cfg, p, toks, steps=steps, optim_step_flops=opt.step_flops())
        print(
            f"{name:28s} | b={bsz:3d} | mm_act={p['activos_matmul']/1e6:5.2f}M | tot={p['totales']/1e6:6.1f}M "
            f"| steps={steps:>6,} ({toks/1e6:6.1f}M tok, {ep:.2f} ep) | estricto={f['flops_detallados_estrictos']:.4e} "
            f"| NS+opt={f['flops_optimizador']:.2e}"
        )
        assert f["flops_detallados_estrictos"] <= 3.0e17
    print("OK: presupuestos estrictos <= 3,00e17 FLOPs.")


def test_isolation_pr149() -> None:
    print("\n=== 2. Causalidad + aislamiento <eos> + aislamiento de lote (PR #149) ===")
    cfg = _toy_config()
    torch.manual_seed(11)
    net = GolfoMoEV4ForCausalLM(cfg, moe_backend="loop").eval()
    net.install_token_maps(TOKENIZER_JSON)
    _activate_branches(net)

    # Forzar repeticiones de tokens dentro de cada documento para ejercitar ROSA, sufijos y puntero
    x_full = torch.randint(2, 128, (2, 48))
    x_full[:, 0] = 1
    x_full[:, 18] = 1

    # (a) Perturbar futuro
    x_fut = x_full.clone()
    x_fut[:, 25:] = torch.randint(2, 128, (2, 23))
    # (b) Perturbar doc 0
    x_doc0 = x_full.clone()
    x_doc0[:, 1:18] = torch.randint(2, 128, (2, 17))
    # (c) Perturbar fila vecina del lote (PR #149!)
    x_batch = x_full.clone()
    x_batch[1] = torch.randint(2, 128, (48,))
    x_batch[1, 0] = 1
    # (d) Evaluar doc 1 aislado
    x_doc1_only = x_full[:, 18:]

    with torch.no_grad():
        l_full = net(x_full).logits
        l_fut = net(x_fut).logits
        l_doc0 = net(x_doc0).logits
        l_batch = net(x_batch).logits
        l_doc1 = net(x_doc1_only).logits

    d_fut = (l_full[:, :25] - l_fut[:, :25]).abs().max().item()
    d_doc = (l_full[:, 18:] - l_doc0[:, 18:]).abs().max().item()
    d_bat = (l_full[0] - l_batch[0]).abs().max().item()
    d_iso = (l_full[:, 18:] - l_doc1).abs().max().item()
    print(f"diff_future={d_fut:.3e} | diff_cross_doc={d_doc:.3e} | diff_batch_neighbor={d_bat:.3e} | diff_isolated_doc1={d_iso:.3e}")
    assert d_fut < 1e-4 and d_doc < 1e-4 and d_bat < 1e-4 and d_iso < 1e-4
    print("OK: cero fugas (futuro, doc previo y lote).")


def test_multibranch_nll_equivalence() -> None:
    print("\n=== 3. Equivalencia compute_multibranch_nll (chunked) vs forward() ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _toy_config()
    torch.manual_seed(99)
    m_chk = GolfoMoEV4ForCausalLM(cfg, moe_backend="loop").to(device)
    m_chk.install_token_maps(TOKENIZER_JSON)
    _activate_branches(m_chk)
    m_ref = GolfoMoEV4ForCausalLM(cfg, moe_backend="loop").to(device)
    m_ref.load_state_dict(m_chk.state_dict())

    seq = torch.randint(2, 48, (3, 41), device=device)
    seq[:, 0] = 1
    seq[:, 20] = 1
    inp, tgt = seq[:, :-1], seq[:, 1:]

    out_ref = m_ref(inp)
    logp = out_ref.logits
    ls_err = (F.log_softmax(logp, dim=-1) - logp).abs().max().item()
    loss_ref = F.nll_loss(logp.flatten(0, 1), tgt.flatten())
    loss_ref.backward()

    h, mix_pack, _, _, _ = m_chk.model(inp)
    nll_tok, _ = compute_multibranch_nll(
        h, m_chk.lm_head.weight, inp, tgt, mix_pack, m_chk.model.logit_scale, m_chk.model.logit_bias, chunk_size=32, softcap=30.0
    )
    loss_chk = nll_tok.mean()
    loss_chk.backward()

    ldiff = abs(loss_ref.item() - loss_chk.item())
    gdiff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_ref.parameters(), m_chk.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    print(f"loss_diff={ldiff:.3e} | max_grad_diff={gdiff:.3e} | log_softmax_idempotency={ls_err:.3e}")
    assert ldiff < 1e-4 and gdiff < 1e-3 and ls_err < 1e-4
    print("OK: NLL chunked multi-rama equivalente a forward() y lm_eval.")


def test_hf_reload_and_lmeval() -> None:
    print("\n=== 4. Guardado autocontenido + AutoModel reload + lm_eval --batch_size 4 ===")
    from transformers import AutoModelForCausalLM

    cfg = _toy_config()
    torch.manual_seed(42)
    net = GolfoMoEV4ForCausalLM(cfg, moe_backend="loop").eval()
    net.install_token_maps(TOKENIZER_JSON)
    _activate_branches(net)
    x = torch.randint(2, cfg.vocab_size, (2, 37))
    x[:, 0] = 1
    with torch.no_grad():
        logits_orig = net(x).logits

    tmp = Path(tempfile.mkdtemp(prefix="test_golfo_v4_"))
    ev_out = Path(tempfile.mkdtemp(prefix="test_golfo_v4_eval_"))
    try:
        save_checkpoint_v4(net, tmp, TOKENIZER_JSON, dtype=torch.float32)
        reloaded = AutoModelForCausalLM.from_pretrained(tmp, trust_remote_code=True).eval()
        with torch.no_grad():
            logits_rel = reloaded(x).logits
        diff = (logits_orig - logits_rel).abs().max().item()
        print(f"AutoModel reload | max_abs_diff={diff:.3e} | max_pos={reloaded.config.max_position_embeddings}")
        assert diff < 1e-5
        assert torch.equal(reloaded.model.canon_id_map, net.model.canon_id_map)

        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        cmd = [
            sys.executable, "-m", "lm_eval", "--model", "hf",
            "--model_args", f"pretrained={tmp},prefix_token_id=1,trust_remote_code=True",
            "--tasks", "spanislm_bpb_es", "--include_path", str(TASKS_DIR),
            "--batch_size", "4", "--limit", "2", "--device", dev, "--output_path", str(ev_out),
        ]
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout[-2000:])
            print(proc.stderr[-2000:])
            raise RuntimeError(f"lm_eval falló rc={proc.returncode}")
        print(f"OK: lm_eval --batch_size 4 --limit 2 pasó limpio en {dev}.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(ev_out, ignore_errors=True)


def test_cuda_backends() -> None:
    print("\n=== 5. Equivalencia grouped_mm vs loop y SDPA vs FlexAttention (CUDA BF16) ===")
    if not torch.cuda.is_available():
        print("SKIP: sin GPU CUDA.")
        return
    cfg = _toy_config()
    torch.manual_seed(7)
    m_gmm = GolfoMoEV4ForCausalLM(cfg, moe_backend="grouped_mm").cuda()
    m_gmm.install_token_maps(TOKENIZER_JSON)
    _activate_branches(m_gmm)
    m_loop = GolfoMoEV4ForCausalLM(cfg, moe_backend="loop").cuda()
    m_loop.load_state_dict(m_gmm.state_dict())

    seq = torch.randint(2, 128, (4, 65), device="cuda")
    seq[:, 0] = 1
    seq[:, 30] = 1
    x, y = seq[:, :-1], seq[:, 1:]

    with torch.autocast("cuda", dtype=torch.bfloat16):
        h1, mp1, _, _, _ = m_gmm.model(x)
        n1, _ = compute_multibranch_nll(h1, m_gmm.lm_head.weight, x, y, mp1, m_gmm.model.logit_scale, m_gmm.model.logit_bias, chunk_size=64)
        l1 = n1.mean()
    l1.backward()

    with torch.autocast("cuda", dtype=torch.bfloat16):
        h2, mp2, _, _, _ = m_loop.model(x)
        n2, _ = compute_multibranch_nll(h2, m_loop.lm_head.weight, x, y, mp2, m_loop.model.logit_scale, m_loop.model.logit_bias, chunk_size=64)
        l2 = n2.mean()
    l2.backward()
    print(f"grouped_mm vs loop | h_diff={(h1.float() - h2.float()).abs().max().item():.3e} | loss_diff={abs(l1.item() - l2.item()):.3e}")
    assert abs(l1.item() - l2.item()) < 5e-3

    m_gmm.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        h_s, _, _, _, _ = m_gmm.model(x, attn_mask=None)
        bm = build_flex_doc_mask(x, cfg.eos_token_id)
        h_f, _, _, _, _ = m_gmm.model(x, attn_mask=bm)
    print(f"SDPA vs FlexAttention | max_abs_diff={(h_s.float() - h_f.float()).abs().max().item():.3e}")
    assert (h_s.float() - h_f.float()).abs().max().item() < 5e-2
    print("OK: backends CUDA verificados.")


def test_normuon_and_ema() -> None:
    print("\n=== 6. Particionado NorMuon V5 + Cautious WD + 3 pasos + EMA ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _toy_config()
    torch.manual_seed(123)
    net = GolfoMoEV4ForCausalLM(cfg, moe_backend="auto").to(device)
    net.install_token_maps(TOKENIZER_JSON)
    opt = NorMuonV5V4(net, batch=4, lr_muon=0.015, use_fused=device.type == "cuda")
    parts = opt.param_partition

    seen = set()
    uniq = [p for p in net.parameters() if p.requires_grad and not (id(p) in seen or seen.add(id(p)))]
    part_ids = [id(p) for grp in parts.values() for _, p in grp]
    assert len(uniq) == len(part_ids) and set(id(p) for p in uniq) == set(part_ids)

    forbidden = (".coeff", "embed_tokens", "lm_head", "lex_mem", "ple_embed", "ple_proj", "ple_gate", "engrams", "ptr_", "branch_router", "rosa", "conv_", "mlp.gate", "shared_gate", "attn_gate", "norm")
    muon_names = [n for n, _ in parts["muon"]]
    bad = [n for n in muon_names if any(f in n for f in forbidden)]
    assert not bad, f"Parámetros prohibidos en NorMuon: {bad}"
    print(f"Grupos OK: muon={len(parts['muon'])} | adamw_decay={len(parts['adamw_decay'])} | adamw_no_decay={len(parts['adamw_no_decay'])}")

    ema = EMAHelper(net, rate=0.0025, device="cpu")
    seq = torch.randint(2, cfg.vocab_size, (4, 33), device=device)
    seq[:, 0] = 1
    x, y = seq[:, :-1], seq[:, 1:]
    losses = []
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        h, mp, zl, al, _ = net.model(x)
        nll, lz = compute_multibranch_nll(h, net.lm_head.weight, x, y, mp, net.model.logit_scale, net.model.logit_bias, chunk_size=64)
        loss = nll.mean() + 5e-4 * zl + 1e-4 * lz + 5e-3 * al
        loss.backward()
        opt.step()
        stats = net.update_expert_biases(gamma=0.005)
        ema.update(net)
        losses.append(loss.item())
        print(f"  paso {step+1}: loss={loss.item():.4f} | router={stats}")
    assert losses[-1] < losses[0]
    ema_model = ema.build_model_copy(net).eval()
    assert torch.equal(ema_model.model.canon_id_map, net.model.canon_id_map.cpu()), "EMA corrompió canon_id_map"
    with torch.no_grad():
        net_eval = net.eval()
        l_raw = net_eval(x).logits.cpu()
        l_ema = ema_model(x).logits
        ema_diff = (l_raw - l_ema).abs().max().item()
        l_raw_nll = F.nll_loss(l_raw.flatten(0, 1), y.cpu().flatten()).item()
        l_ema_nll = F.nll_loss(l_ema.flatten(0, 1), y.cpu().flatten()).item()
    print(f"  EMA CPU check | raw_nll={l_raw_nll:.4f} | ema_nll={l_ema_nll:.4f} | max_logit_diff={ema_diff:.3e}")
    assert abs(l_ema_nll - l_raw_nll) < 1.0 and ema_diff < 5.0
    print("OK: NorMuon V5 + Cautious WD + EMA CPU verificados.")


def run_bench(preset: str, microbatch: int) -> None:
    print(f"\n=== 7. Benchmark GPU ({preset}, microbatch={microbatch}) ===")
    if not torch.cuda.is_available():
        return
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    torch.set_float32_matmul_precision("high")
    cfg = get_preset_config(preset)
    seq = torch.randint(2, cfg.vocab_size, (microbatch, cfg.max_position_embeddings + 1), device="cuda")
    seq[:, 0] = 1
    seq[:, 333] = 1
    seq[:, 667] = 1
    x, y = seq[:, :-1], seq[:, 1:]

    bsz = 64 if ("500m" in preset or "750m" in preset) else 128
    net = GolfoMoEV4ForCausalLM(cfg, moe_backend="grouped_mm").cuda()
    net.install_token_maps(TOKENIZER_JSON)
    opt = NorMuonV5V4(net, batch=bsz, use_fused=True)
    ema = EMAHelper(net, rate=0.0025, device="cuda")
    steps_full = compute_max_legal_steps(cfg, count_params_v4(net), opt.step_flops(), batch=bsz, max_flops=3.0e17, max_rows=2_000_000)
    toks_full = steps_full * bsz * cfg.max_position_embeddings
    body_fn = torch.compile(net.model)

    torch.cuda.reset_peak_memory_stats()

    def _step():
        opt.zero_grad(set_to_none=True)
        am = build_flex_doc_mask(x, cfg.eos_token_id)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, mp, zl, al, _ = body_fn(x, am)
            nll, lz = compute_multibranch_nll(h, net.lm_head.weight, x, y, mp, net.model.logit_scale, net.model.logit_bias, chunk_size=4096)
            loss = nll.mean() + 5e-4 * zl + 1e-4 * lz + 5e-3 * al
        loss.backward()
        opt.step()
        net.update_expert_biases(gamma=0.005)
        ema.update(net)

    for _ in range(3):
        _step()
    torch.cuda.synchronize()
    n_it = 10
    t0 = time.time()
    for _ in range(n_it):
        _step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    tps = n_it * microbatch * cfg.max_position_embeddings / dt
    vram = torch.cuda.max_memory_allocated() / 2**30
    eta_h = (toks_full / tps) / 3600.0
    print(f"flex+compile | {tps:>9,.0f} tok/s | VRAM={vram:5.2f} GiB | ETA {toks_full/1e9:.2f}B={eta_h:.2f} h ({steps_full:,} pasos)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--preset", choices=list(PRESET_NAMES), default="golfo_moe_v4_14l_d640_32e_500m")
    ap.add_argument("--microbatch", type=int, default=16)
    args = ap.parse_args()

    test_budget()
    test_isolation_pr149()
    test_multibranch_nll_equivalence()
    test_hf_reload_and_lmeval()
    test_cuda_backends()
    test_normuon_and_ema()
    if args.bench:
        run_bench(args.preset, args.microbatch)
    print("\nTODOS LOS TESTS DE GOLFO_MOE V4 COMPLETADOS OK.")


if __name__ == "__main__":
    main()
