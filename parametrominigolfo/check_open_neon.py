"""Contrasta tres módulos en FP32. PYTHONPATH=../Open-Neon python -m parametrominigolfo.check_open_neon"""

import math

import torch
from open_neon import AttentionResidual, Gemma4Attention, NeonConfig, SparseMoE

from .modeling_doryneon import (
    BlockReadout,
    DoryNeonConfig,
    HybridAttention,
    SparseExperts,
    positions,
)


def compare(label, left, right):
    torch.testing.assert_close(left, right, atol=1e-5, rtol=2e-5)
    print(f"{label} · error absoluto máximo {(left - right).abs().max().item():.3g}")


def main():
    torch.manual_seed(101)
    cfg = DoryNeonConfig()
    ref = NeonConfig(
        dim=cfg.hidden_size,
        num_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        num_global_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        global_head_dim=cfg.head_dim,
        rms_norm_eps=cfg.rms_norm_eps,
        sliding_window_size=cfg.window,
        num_experts=cfg.experts,
        num_experts_per_tok=cfg.top_k_experts,
        moe_intermediate_dim=cfg.expert_dim,
        shared_intermediate_dim=cfg.shared_dim,
    )
    x = torch.randn(2, cfg.window + 13, cfg.hidden_size, requires_grad=True)
    pos = positions(cfg, x.size(1), x.device)
    for kind in ("local", "global"):
        src = Gemma4Attention(ref, is_global=kind == "global")
        dst = HybridAttention(cfg, kind)
        with torch.no_grad():
            projections = [src.q_proj, src.k_proj, src.v_proj]
            dst.qkv.weight.copy_(torch.cat([p.weight for p in projections if p is not None]))
            dst.out.weight.copy_(src.o_proj.weight)
            # Igualar la temperatura de SDPA para aislar las diferencias de implementación.
            src.scale = 1 / math.sqrt(cfg.head_dim)
        a = src(x)[0]
        b = dst(x, pos[kind])
        compare(kind, a, b)
        compare(
            kind + " grad",
            torch.autograd.grad(a.square().sum(), x)[0],
            torch.autograd.grad(b.square().sum(), x)[0],
        )

    src = SparseMoE(ref)
    dst = SparseExperts(cfg)
    with torch.no_grad():
        dst.router.weight.copy_(src.router.weight)
        for expert, up, down in zip(
            [*src.experts, src.shared_expert],
            [*dst.up, dst.shared_in.weight],
            [*dst.down, dst.shared_out.weight],
            strict=True,
        ):
            up.copy_(torch.cat((expert.gate_proj.weight, expert.up_proj.weight)))
            down.copy_(expert.down_proj.weight)
    a, aux_a = src(x)
    b, aux_b = dst(x)
    compare("GeGLU MoE", a, b)
    compare("Balance por asignación", aux_a / cfg.top_k_experts, aux_b)
    compare(
        "GeGLU MoE grad",
        torch.autograd.grad(a.square().sum(), x)[0],
        torch.autograd.grad(b.square().sum(), x)[0],
    )

    src = AttentionResidual(cfg.hidden_size, eps=cfg.rms_norm_eps)
    dst = BlockReadout(cfg)
    with torch.no_grad():
        src.query.normal_(std=0.02)
        dst.query.copy_(src.query)
        state, last = torch.randn_like(x), torch.randn_like(x)
        compare("Lectura AttnRes", 3 * src([x, state - x, last - state]), dst(x, state, last))


if __name__ == "__main__":
    main()
