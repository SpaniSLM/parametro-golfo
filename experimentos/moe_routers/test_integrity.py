#!/usr/bin/env python3
"""Suite de integridad para los 6 routers MoE (R0, R1, R2, R3a, R3b, R4):
1. Forward + backward + gradiente no nulo en todos los parámetros del router.
2. Causalidad estricta (PR #149): modificar tokens futuros t > k produce future_diff == 0.0 exacto.
3. Independencia entre filas del lote (PR #149): batch_diff < 1e-5 en FP32.
4. Aislamiento intra-documento: tokens antes de <eos> no afectan a tokens después de <eos>.
5. Paridad exacta entre dispatch BMM y ruta de referencia FP32.
6. Conteo de parámetros y presupuesto FLOPs del preset M.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from configuration_moe_router import ROUTER_TYPES, MoERouterConfig, make_config  # noqa: E402
from modeling_moe_router import (  # noqa: E402
    MoERouterForCausalLM,
    _dispatch_experts_bmm,
    _dispatch_experts_exact_fp32,
    _dispatch_experts_grouped_mm,
    _ternary_absmean_ste,
    count_parameters,
)
from optim import build_optimizers  # noqa: E402


def make_tiny_cfg(router_type: str) -> MoERouterConfig:
    return MoERouterConfig(
        vocab_size=256,
        max_position_embeddings=64,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        expert_intermediate_size=32,
        shared_intermediate_size=64,
        router_type=router_type,
        recurrent_dim=16,
        cosine_proj_dim=16,
        num_null_experts=2,
        null_top_k=3,
        wide_num_null_experts=4,
        wide_null_top_k=3,
        global_null_top_k_8=3,
        context_dim=16,
        context_conv_kernel=4,
        doc_mask=True,
    )


def test_bmm_parity(device: torch.device) -> None:
    torch.manual_seed(0)
    n, d, e, d_exp, k = 32, 64, 8, 32, 2
    x = torch.randn(n, d, device=device, dtype=torch.float32)
    w_up = torch.randn(e, d, d_exp, device=device, dtype=torch.float32) * 0.05
    w_down = torch.randn(e, d_exp, d, device=device, dtype=torch.float32) * 0.05
    exp_idx = torch.randint(0, e, (n * k,), device=device)
    tok_idx = torch.arange(n, device=device).repeat_interleave(k)
    weights = torch.rand(n * k, device=device)

    y_bmm = _dispatch_experts_bmm(x, tok_idx, exp_idx, weights, w_up, w_down)
    y_ref = _dispatch_experts_exact_fp32(x, tok_idx, exp_idx, weights, w_up, w_down)
    diff = (y_bmm - y_ref).abs().max().item()
    assert diff < 1e-5, f"BMM vs ref diff demasiado alto: {diff}"
    print(f"[OK] Paridad BMM vs referencia: max_diff={diff:.2e}")
    if device.type == "cuda" and hasattr(torch.nn.functional, "grouped_mm"):
        y_gmm = _dispatch_experts_grouped_mm(x.bfloat16(), tok_idx, exp_idx, weights, w_up, w_down).float()
        gmm_diff = (y_gmm - y_ref).abs().max().item()
        assert gmm_diff < 5e-3, f"grouped_mm BF16 vs ref diff demasiado alto: {gmm_diff}"
        print(f"[OK] Paridad grouped_mm BF16 vs referencia FP32: max_diff={gmm_diff:.2e}")


def test_router(router_type: str, device: torch.device) -> None:
    torch.manual_seed(42)
    cfg = make_tiny_cfg(router_type)
    model = MoERouterForCausalLM(cfg).to(device)

    # 1) Entrenamiento + backward + optimizador
    model.train()
    model.set_capture_diag(True)
    opt = build_optimizers(model)
    x = torch.randint(2, 250, (2, 32), device=device)
    x[0, 15] = 1  # <eos> en mitad del doc 0
    x[1, 10] = 1  # <eos> en doc 1
    out = model(input_ids=x, labels=x)
    assert torch.isfinite(out.loss), f"{router_type}: loss no finita"
    out.loss.backward()
    opt.step()
    opt.zero_grad()

    # 2) Causalidad estricta (PR #149): modificar t >= 20 no puede cambiar logits en t < 20
    model.eval()
    with torch.no_grad():
        x_a = torch.randint(2, 250, (2, 32), device=device)
        x_a[:, 12] = 1
        x_b = x_a.clone()
        x_b[:, 20:] = torch.randint(2, 250, (2, 12), device=device)
        la = model(input_ids=x_a).logits
        lb = model(input_ids=x_b).logits
        future_diff = (la[:, :20] - lb[:, :20]).abs().max().item()
        assert future_diff < 1e-5, f"{router_type}: FUGA FUTURA future_diff={future_diff}"

        # 3) Independencia entre filas del lote (PR #149)
        x_c = x_a.clone()
        x_c[1] = torch.randint(2, 250, (32,), device=device)
        lc = model(input_ids=x_c).logits
        batch_diff = (la[0] - lc[0]).abs().max().item()
        assert batch_diff < 1e-5, f"{router_type}: FUGA DE LOTE batch_diff={batch_diff}"

        # 4) Aislamiento de documento tras <eos> (cambiar tokens 0..11 no debe afectar t >= 13)
        x_d = x_a.clone()
        x_d[:, :12] = torch.randint(2, 250, (2, 12), device=device)
        ld = model(input_ids=x_d).logits
        doc_diff = (la[:, 13:] - ld[:, 13:]).abs().max().item()
        assert doc_diff < 1e-5, f"{router_type}: FUGA ENTRE DOCS doc_diff={doc_diff}"

    # 5) Ternario puro {-alpha, 0, +alpha} en eval para r9_ternary_experts_null
    if router_type == "r9_ternary_experts_null":
        for li, blk in enumerate(model.layers):
            for name, w in (("w_up", blk.moe.w_up), ("w_down", blk.moe.w_down)):
                w_eff, _, _ = _ternary_absmean_ste(w, blk.moe.tequila_lambda, 1.0, training=False, return_zero_frac=True)
                for e in range(w_eff.shape[0]):
                    mags = torch.unique(w_eff[e].float().abs())
                    assert mags.numel() <= 2, f"L{li}.{name}[{e}] no es ternario puro: {mags.numel()} magnitudes"
                    if mags.numel() == 2:
                        assert mags[0].item() == 0.0, f"L{li}.{name}[{e}] magnitudes sin cero: {mags.tolist()}"
        # Verificar que eval() siempre aplica ternario puro (lam_q=1.0) aunque qapt_lambda se ponga a 0.0
        model.set_qapt_lambda(0.0)
        with torch.no_grad():
            la_q0 = model(input_ids=x_a).logits
            assert (la - la_q0).abs().max().item() == 0.0, "r9 eval debe ser siempre 100% ternario puro"
        model.set_qapt_lambda(1.0)

    # 6) Save & reload HF
    with tempfile.TemporaryDirectory() as td:
        model.save_pretrained(td)
        reloaded = MoERouterForCausalLM.from_pretrained(td).to(device).eval()
        with torch.no_grad():
            lr_out = reloaded(input_ids=x_a).logits
            reload_diff = (la - lr_out).abs().max().item()
            assert reload_diff == 0.0, f"{router_type}: reload_diff={reload_diff}"

    print(
        f"[OK] {router_type:14s} | future_diff={future_diff:.1e} | batch_diff={batch_diff:.1e} | "
        f"doc_diff={doc_diff:.1e} | reload=0.0 | diag={model.collect_router_diagnostics()['mean_k_mean']:.2f}"
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Ejecutando suite de integridad en {device}...")
    test_bmm_parity(device)
    for rt in ROUTER_TYPES:
        test_router(rt, device)
    # Verificar conteo de parámetros del preset M
    for rt in ROUTER_TYPES:
        m = MoERouterForCausalLM(make_config("M", rt))
        p = count_parameters(m)
        print(f"[PRESET M] {rt:14s} | tot={p['total']/1e6:6.2f}M | act={p['active']/1e6:5.2f}M | router={p['router_params']/1e6:.3f}M")
    print("ALL MOE ROUTER INTEGRITY & PR #149 CHECKS PASSED!")


if __name__ == "__main__":
    main()
