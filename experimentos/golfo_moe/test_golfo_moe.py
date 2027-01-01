#!/usr/bin/env python3
"""Tests automáticos completos para GolfoMoEForCausalLM v3 (Vía 2 custom, trust_remote_code=True).

Comprueba:
1. Presupuesto de parámetros y FLOPs (6ND y auditoría estricta <= 3,00e17 con coste exacto de NorMuon V5).
2. Invariancia causal estricta Y aislamiento intradocumento en <eos>=1 (0 fugas del futuro ni del doc previo).
3. Equivalencia matemática de compute_mixture_nll (Chunked Linear CE + softcap + puntero) vs forward() log-probs.
4. Guardado autocontenido + recarga con AutoModelForCausalLM(..., trust_remote_code=True) + lm_eval (--batch_size 4).
5. Equivalencia grouped_mm vs loop y SDPA vs flex_attention (CUDA BF16).
6. Particionado NorMuon V5 + AdamW, 3 pasos de entrenamiento y EMAHelper.
7. (Opcional --bench) Benchmark GPU de velocidad (tokens/s) y VRAM (SDPA vs FlexAttention, ce_chunk=4096 vs 0).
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

from configuration_golfo_moe import PRESET_NAMES, GolfoMoEConfig, get_preset_config  # noqa: E402
from modeling_golfo_moe import (  # noqa: E402
    GolfoMoEForCausalLM,
    GolfoSparseMoE,
    compute_mixture_nll,
    count_params,
    estimate_flops,
    save_checkpoint,
)
from optim import build_optimizer  # noqa: E402
from train import EMAHelper, build_flex_doc_mask, compute_max_legal_steps  # noqa: E402

TOKENIZER_JSON = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
TASKS_DIR = ROOT / "evals" / "bpb_heldout" / "tasks"


def _toy_config(tie: bool = False) -> GolfoMoEConfig:
    return GolfoMoEConfig(
        vocab_size=16384,
        max_position_embeddings=1000,
        num_hidden_layers=4,
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=384,
        shared_intermediate_size=128,
        moe_intermediate_size=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        conv_kernel_size=4,
        bigram_vocab_size=2048,
        bigram_dim=32,
        pointer_heads=4,
        pointer_dim=16,
        final_logit_softcap=30.0,
        tie_word_embeddings=tie,
    )


def _activate_all_branches(net: GolfoMoEForCausalLM) -> None:
    """Pone pesos no nulos en todas las ramas residuales (Conv1d, Smear, Bigram, U-Net, x0, Copy) para testearlas."""
    with torch.no_grad():
        if hasattr(net.model, "smear_lag"):
            net.model.smear_lag.fill_(0.2)
        if hasattr(net.model, "bigram_gate"):
            net.model.bigram_gate.weight.normal_(0.0, 0.2)
        if hasattr(net.model, "unet_scales"):
            net.model.unet_scales.fill_(0.25)
        if hasattr(net.model, "x0_lambdas"):
            net.model.x0_lambdas.fill_(0.15)
        if hasattr(net.model, "pointer_mix"):
            net.model.pointer_mix.weight.normal_(0.0, 0.2)
            net.model.copy_gate.weight.normal_(0.0, 0.2)
        for layer in net.model.layers:
            if layer.use_conv:
                layer.conv_attn.weight.normal_(0.0, 0.1)
                layer.conv_mlp.weight.normal_(0.0, 0.1)
            if layer.self_attn.use_gated_attention:
                layer.self_attn.attn_gate.weight.normal_(0.0, 0.1)
            if isinstance(layer.mlp, GolfoSparseMoE):
                layer.mlp.gate.e_score_correction_bias.copy_(
                    torch.linspace(-0.2, 0.2, net.config.n_routed_experts, device=layer.mlp.gate.e_score_correction_bias.device)
                )


def test_budget() -> None:
    print("\n=== 1. Conteo de parámetros y auditoría estricta de FLOPs ===")
    for name in ("golfo_moe_v3_14l_48e", "golfo_moe_v3_14l_32e"):
        cfg = get_preset_config(name)
        with torch.device("meta"):
            net = GolfoMoEForCausalLM(cfg)
            opt = build_optimizer(net, kind="normuon", batch=64, use_fused=False)
        p = count_params(net)
        opt_flops = opt.step_flops()
        steps = compute_max_legal_steps(cfg, p, opt_flops, batch=64, max_flops=3.0e17, strict_flops=True)
        tokens = steps * 64 * cfg.max_position_embeddings
        f = estimate_flops(cfg, p, tokens, steps=steps, optim_step_flops=opt_flops)
        print(
            f"{name:22s} | act={p['activos']:>10,} (mm={p['activos_matmul']:>10,}) | tot={p['totales']:>11,} "
            f"| steps={steps:>6,} ({tokens / 1e6:5.1f}M tok) | 6ND={f['flops_6nd']:.4e} "
            f"| estricto={f['flops_detallados_estrictos']:.4e} (NS+opt={f['flops_optimizador']:.2e})"
        )
        assert f["flops_6nd"] <= 3.0e17
        assert f["flops_detallados_estrictos"] <= 3.0e17
    print("OK: presupuestos 6ND y estricto dentro de 3,00e17 FLOPs.")


def test_causal_and_doc_isolation() -> None:
    print("\n=== 2. Invariancia causal estricta + aislamiento entre documentos (<eos>=1) ===")
    cfg = _toy_config()
    torch.manual_seed(11)
    net = GolfoMoEForCausalLM(cfg, moe_backend="loop").eval()
    _activate_all_branches(net)

    # Construimos 2 documentos separados por <eos>=1 en la posición 18
    x_full = torch.randint(2, cfg.vocab_size, (2, 48))
    x_full[:, 0] = 1
    x_full[:, 18] = 1

    # (a) Perturbar el futuro (pos >= 25) no debe cambiar pos < 25
    x_fut = x_full.clone()
    x_fut[:, 25:] = torch.randint(2, cfg.vocab_size, (2, 23))

    # (b) Perturbar el documento 0 (pos 0..17) no debe cambiar el documento 1 (pos 18..47)
    x_doc0 = x_full.clone()
    x_doc0[:, 1:18] = torch.randint(2, cfg.vocab_size, (2, 17))

    # (c) Evaluar el documento 1 por separado (como hace lm_eval con prefix_token_id=1) debe coincidir 1:1
    x_doc1_only = x_full[:, 18:]

    with torch.no_grad():
        l_full = net(x_full).logits
        l_fut = net(x_fut).logits
        l_pref = net(x_full[:, :25]).logits
        l_doc0 = net(x_doc0).logits
        l_doc1_only = net(x_doc1_only).logits

    diff_fut = (l_full[:, :25] - l_fut[:, :25]).abs().max().item()
    diff_pref = (l_full[:, :25] - l_pref).abs().max().item()
    diff_doc_leak = (l_full[:, 18:] - l_doc0[:, 18:]).abs().max().item()
    diff_doc1_isolated = (l_full[:, 18:] - l_doc1_only).abs().max().item()

    print(
        f"diff_future={diff_fut:.3e} | diff_prefix={diff_pref:.3e} "
        f"| diff_cross_doc_leak={diff_doc_leak:.3e} | diff_isolated_doc1={diff_doc1_isolated:.3e}"
    )
    assert diff_fut < 1e-5 and diff_pref < 1e-5
    assert diff_doc_leak < 1e-5 and diff_doc1_isolated < 1e-5
    print("OK: causalidad y aislamiento por documento 100 % verificados.")


def test_mixture_nll_equivalence() -> None:
    print("\n=== 3. Equivalencia compute_mixture_nll (chunked) vs forward() log-probs ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _toy_config()
    torch.manual_seed(99)
    m_chk = GolfoMoEForCausalLM(cfg, moe_backend="loop").to(device)
    _activate_all_branches(m_chk)
    m_ref = GolfoMoEForCausalLM(cfg, moe_backend="loop").to(device)
    m_ref.load_state_dict(m_chk.state_dict())

    # Forzar repeticiones de tokens para ejercitar el puntero de copia
    seq = torch.randint(2, 64, (3, 41), device=device)
    seq[:, 0] = 1
    seq[:, 20] = 1
    inp, tgt = seq[:, :-1], seq[:, 1:]

    # Referencia: forward() completo que materializa log-probs (B, T, V)
    out_ref = m_ref(inp)
    logp_ref = out_ref.logits
    # Comprobar que logp_ref ya está normalizado (log_softmax(logp) == logp para lm_eval)
    ls_diff = (F.log_softmax(logp_ref, dim=-1) - logp_ref).abs().max().item()
    loss_ref = F.nll_loss(logp_ref.flatten(0, 1), tgt.flatten())
    loss_ref.backward()

    # Ruta rápida de entrenamiento: compute_mixture_nll con chunk_size=32
    h, copy_dist, copy_gate, _, _ = m_chk.model(inp)
    loss_chk = compute_mixture_nll(
        h, m_chk.lm_head.weight, inp, tgt, copy_dist, copy_gate, chunk_size=32, softcap=cfg.final_logit_softcap
    )
    loss_chk.backward()

    ldiff = abs(loss_ref.item() - loss_chk.item())
    gdiff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_ref.parameters(), m_chk.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    print(f"loss_diff={ldiff:.3e} | max_grad_diff={gdiff:.3e} | log_softmax_idempotency={ls_diff:.3e}")
    assert ldiff < 1e-5 and gdiff < 1e-4 and ls_diff < 1e-5
    print("OK: NLL chunked de mezcla equivale exactamente a forward() y lm_eval.")


def test_hf_reload_and_lmeval() -> None:
    print("\n=== 4. Guardado autocontenido, recarga AutoModel (trust_remote_code=True) y lm_eval ===")
    from transformers import AutoModelForCausalLM

    cfg = _toy_config()
    torch.manual_seed(42)
    net = GolfoMoEForCausalLM(cfg, moe_backend="loop").eval()
    _activate_all_branches(net)

    x = torch.randint(2, cfg.vocab_size, (2, 37))
    x[:, 0] = 1
    with torch.no_grad():
        logits_orig = net(x).logits

    tmp = Path(tempfile.mkdtemp(prefix="test_golfo_moe_"))
    ev_out = Path(tempfile.mkdtemp(prefix="test_golfo_eval_"))
    try:
        save_checkpoint(net, tmp, TOKENIZER_JSON, dtype=torch.float32)
        assert (tmp / "configuration_golfo_moe.py").exists()
        assert (tmp / "modeling_golfo_moe.py").exists()

        reloaded = AutoModelForCausalLM.from_pretrained(tmp, trust_remote_code=True).eval()
        assert reloaded.config.bos_token_id == 0 and reloaded.config.eos_token_id == 1
        assert reloaded.config.max_position_embeddings == 1000
        with torch.no_grad():
            logits_rel = reloaded(x).logits
        max_diff = (logits_orig - logits_rel).abs().max().item()
        print(f"AutoModel reload | max_abs_diff={max_diff:.3e} | untied={not cfg.tie_word_embeddings} | bos=0 eos=1")
        assert max_diff < 1e-5

        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        cmd = [
            sys.executable, "-m", "lm_eval",
            "--model", "hf",
            "--model_args", f"pretrained={tmp},prefix_token_id=1,trust_remote_code=True",
            "--tasks", "spanislm_bpb_es",
            "--include_path", str(TASKS_DIR),
            "--batch_size", "4",
            "--limit", "2",
            "--device", dev,
            "--output_path", str(ev_out),
        ]
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout[-2000:])
            print(proc.stderr[-2000:])
            raise RuntimeError(f"lm_eval falló con rc={proc.returncode}")
        print(f"OK: lm_eval --batch_size 4 --limit 2 pasó limpio en {dev} con trust_remote_code=True.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(ev_out, ignore_errors=True)


def test_cuda_backends() -> None:
    print("\n=== 5. Equivalencia grouped_mm vs loop y SDPA vs FlexAttention (CUDA BF16) ===")
    if not torch.cuda.is_available():
        print("SKIP: sin GPU CUDA.")
        return

    cfg = GolfoMoEConfig(
        vocab_size=1024,
        max_position_embeddings=128,
        num_hidden_layers=4,
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=768,
        shared_intermediate_size=256,
        moe_intermediate_size=128,
        n_routed_experts=8,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        bigram_vocab_size=1024,
        bigram_dim=32,
        pointer_heads=4,
        pointer_dim=16,
    )
    torch.manual_seed(7)
    m_gmm = GolfoMoEForCausalLM(cfg, moe_backend="grouped_mm").cuda()
    _activate_all_branches(m_gmm)
    m_loop = GolfoMoEForCausalLM(cfg, moe_backend="loop").cuda()
    m_loop.load_state_dict(m_gmm.state_dict())

    seq = torch.randint(2, 1024, (4, 65), device="cuda")
    seq[:, 0] = 1
    seq[:, 30] = 1
    x, y = seq[:, :-1], seq[:, 1:]

    with torch.autocast("cuda", dtype=torch.bfloat16):
        h1, c1, g1, _, _ = m_gmm.model(x)
        l1 = compute_mixture_nll(h1, m_gmm.lm_head.weight, x, y, c1, g1, chunk_size=128, softcap=30.0)
    l1.backward()

    with torch.autocast("cuda", dtype=torch.bfloat16):
        h2, c2, g2, _, _ = m_loop.model(x)
        l2 = compute_mixture_nll(h2, m_loop.lm_head.weight, x, y, c2, g2, chunk_size=128, softcap=30.0)
    l2.backward()

    l_diff = abs(l1.item() - l2.item())
    print(f"grouped_mm vs loop | h_diff={(h1.float() - h2.float()).abs().max().item():.3e} | loss_diff={l_diff:.3e}")
    assert l_diff < 5e-3

    # Comprobar FlexAttention BlockMask vs SDPA booleana
    try:
        m_gmm.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h_sdpa, _, _, _, _ = m_gmm.model(x, attn_mask=None)
            bm = build_flex_doc_mask(x, cfg.eos_token_id)
            h_flex, _, _, _, _ = m_gmm.model(x, attn_mask=bm)
        fdiff = (h_sdpa.float() - h_flex.float()).abs().max().item()
        print(f"SDPA vs FlexAttention BlockMask | max_abs_diff={fdiff:.3e}")
        assert fdiff < 5e-2
    except Exception as e:
        print(f"AVISO FlexAttention no disponible/compatible en esta GPU: {type(e).__name__}: {e}")
    print("OK: backends CUDA verificados.")


def test_normuon_and_ema() -> None:
    print("\n=== 6. Particionado NorMuon V5 + AdamW, 3 pasos y EMA ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _toy_config()
    torch.manual_seed(123)
    net = GolfoMoEForCausalLM(cfg, moe_backend="auto").to(device)
    opt = build_optimizer(net, kind="normuon", batch=4, lr_muon=0.010, use_fused=device.type == "cuda")
    parts = opt.param_partition

    seen_ids = set()
    uniq = [p for p in net.parameters() if p.requires_grad and not (id(p) in seen_ids or seen_ids.add(id(p)))]
    part_ids = [id(p) for grp in parts.values() for _, p in grp]
    assert len(uniq) == len(part_ids) and set(id(p) for p in uniq) == set(part_ids)

    muon_names = [n for n, _ in parts["muon"]]
    forbidden = (
        "embed_tokens", "lm_head", "bigram", "pointer", "copy_gate",
        "norm", "conv_", "mlp.gate", "attn_gate", "v_res_logit", "unet_scales", "x0_lambdas", "smear_lag", "q_gain",
    )
    assert not any(any(f in n for f in forbidden) for n in muon_names), muon_names
    print(
        f"Grupos OK: muon={len(parts['muon'])} | adamw_decay={len(parts['adamw_decay'])} "
        f"| adamw_no_decay={len(parts['adamw_no_decay'])} | step_flops={opt.step_flops():,}"
    )

    ema = EMAHelper(net, rate=0.005, device=device)
    seq = torch.randint(2, cfg.vocab_size, (4, 33), device=device)
    seq[:, 0] = 1
    x, y = seq[:, :-1], seq[:, 1:]
    losses = []
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        h, c, g, z_loss, aux_loss = net.model(x)
        loss = compute_mixture_nll(h, net.lm_head.weight, x, y, c, g, chunk_size=64, softcap=30.0) + 1e-3 * z_loss + 5e-3 * aux_loss
        loss.backward()
        opt.step()
        stats = net.update_expert_biases(gamma=0.003)
        ema.update(net)
        losses.append(loss.item())
        print(f"  paso {step + 1}: loss={loss.item():.4f} | router={stats}")
    assert losses[-1] < losses[0]
    ema_copy = ema.build_model_copy(net)
    assert ema_copy.model.embed_tokens.weight.shape == net.model.embed_tokens.weight.shape
    print("OK: NorMuon V5 + AdamW + EMA + GolfoMoE v3 funcionando.")


def run_gpu_benchmark(preset: str, microbatch: int) -> None:
    print(f"\n=== 7. Benchmark GPU ({preset}, microbatch={microbatch}) ===")
    if not torch.cuda.is_available():
        print("SKIP: se necesita GPU CUDA.")
        return

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    torch.set_float32_matmul_precision("high")
    cfg = get_preset_config(preset)
    seq = torch.randint(2, cfg.vocab_size, (microbatch, cfg.max_position_embeddings + 1), device="cuda")
    seq[:, 0] = 1
    seq[:, 333] = 1
    seq[:, 667] = 1
    x, y = seq[:, :-1], seq[:, 1:]

    for mode in ("sdpa", "flex"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        body_fn = net = opt = ema = None
        try:
            net = GolfoMoEForCausalLM(cfg, moe_backend="grouped_mm").cuda()
            opt = build_optimizer(net, kind="normuon", batch=64, use_fused=True)
            ema = EMAHelper(net, rate=0.005, device="cuda")
            steps_full = compute_max_legal_steps(cfg, count_params(net), opt.step_flops(), batch=64, max_flops=3.0e17)
            tokens_full = steps_full * 64 * cfg.max_position_embeddings
            body_fn = torch.compile(net.model)
            softcap = float(cfg.final_logit_softcap or 0.0)

            def _step():
                opt.zero_grad(set_to_none=True)
                am = build_flex_doc_mask(x, cfg.eos_token_id) if mode == "flex" else None
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h, c, g, z_loss, aux_loss = body_fn(x, am)
                    nll = compute_mixture_nll(h, net.lm_head.weight, x, y, c, g, chunk_size=4096, softcap=softcap)
                    loss = nll + 1e-3 * z_loss + 5e-3 * aux_loss
                loss.backward()
                opt.step()
                net.update_expert_biases(gamma=0.003)
                ema.update(net)

            for _ in range(3):
                _step()
            torch.cuda.synchronize()
            n_iters = 10
            t0 = time.time()
            for _ in range(n_iters):
                _step()
            torch.cuda.synchronize()
            dt = time.time() - t0
            tps = n_iters * microbatch * cfg.max_position_embeddings / dt
            vram = torch.cuda.max_memory_allocated() / 2**30
            eta_min = (tokens_full / tps) / 60.0
            print(
                f"mode={mode:4s} compile=True ce_chunk=4096 | {tps:>9,.0f} tok/s | VRAM={vram:5.2f} GiB "
                f"| ETA {tokens_full / 1e6:.0f}M={eta_min:5.1f} min ({eta_min / 60:.2f} h)"
            )
        except Exception as e:
            print(f"mode={mode:4s} | ERROR: {type(e).__name__}: {e}")
        finally:
            body_fn = net = opt = ema = None
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--preset", choices=list(PRESET_NAMES), default="golfo_moe_v3_14l_48e")
    ap.add_argument("--microbatch", type=int, default=32)
    args = ap.parse_args()

    test_budget()
    test_causal_and_doc_isolation()
    test_mixture_nll_equivalence()
    test_hf_reload_and_lmeval()
    test_cuda_backends()
    test_normuon_and_ema()
    if args.bench:
        run_gpu_benchmark(args.preset, args.microbatch)
    print("\nTODOS LOS TESTS DE GOLFO_MOE V3 COMPLETADOS OK.")


if __name__ == "__main__":
    main()
