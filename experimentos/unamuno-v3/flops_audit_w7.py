"""100% honest dual FLOPs auditor for Wave 7 (`alberti-v4`) under the 3e17 Minigolfo cap.

Critical fix over naive `FlopCounterMode` on `F.grouped_mm`:
- PyTorch 2.6–2.10 `FlopCounterMode` omits `F.grouped_mm` matmuls (~76-79 PF!).
- Therefore this auditor runs `net.objective(..., use_grouped_mm=False)` under `SDPBackend.MATH`,
  so 100% of MoE expert matmuls (`F.linear`) are counted directly by `FlopCounterMode`!
- Runs at B=1 and B=2 to cleanly separate per-row FLOPs from batch-amortized `MorphEmbed`
  (`[V, M] -> [V, D]`) fixed per-microbatch FLOPs.
- Subtracts ONLY the strictly unexecuted upper triangle of causal SDPA:
    `6 * L * attn_dim * T * (T - 1)`
- Adds explicit `6 * N_canon * tokens` (Canon-A/C k=8 + Engram conv k=4), exact `opt.total_flops(steps)`,
  EMA (`3 * N_tot * steps`), 2-depth ROSA (`2 * 64 * T * tokens`), and lexical/Engram hash index ops.
- Conservatively counts `morph_emb` AND `value_emb_tables` as 100% ACTIVE in `6 * N_act * D`!

mHC option additions:
- mHC: its projections and the FP32 stream-mixing matmul are counted by `FlopCounterMode`; the
  element-wise rest (RMSNorm over n*D, softmax/sigmoid, Sinkhorn, stream read/write, stream means
  and broadcasts) is added explicitly by `mhc_elementwise_flops_per_token` x 3 (forward + backward).
- `measure_net`: optional FLOP-equivalent copy used only for the FlopCounterMode measurement (fewer
  experts and smaller hash tables, so it fits in a laptop). Lookups are not FLOPs and the expert loop
  costs top-k per token whatever the expert count, so only the router differs; that difference
  (6 * L * D * dE per token) is added back exactly.

unamuno-v3 addition:
- Ternary QAT (`tq2_qat`): element-wise, so invisible to FlopCounterMode. Counted explicitly for every
  step of the run (also while lam = 0, when the code still runs it): the per-step refresh,
  `TQ2_REFRESH_FLOPS_PER_ELEMENT` per eligible weight, plus the W + delta add of every micro-batch, counted
  twice (forward, and again in case the compiled backward recomputes it instead of saving W_eff).
"""
from __future__ import annotations

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from modeling_w7 import Gen27W7ForCausalLM

MINIGOLFO_CAP = 300_000_000_000_000_000


def count_model_params_w7(net: Gen27W7ForCausalLM) -> dict[str, int]:
    n_tot = sum(p.numel() for p in net.parameters())
    inactive_moe = 0
    inactive_lex = 0
    inactive_engram = 0
    canon_params = 0

    for name, p in net.named_parameters():
        if ".canon_" in name or ".conv.weight" in name:
            canon_params += p.numel()

    for layer in net.layers:
        n_inact = layer.moe_experts - layer.moe_topk
        exp_w = layer.w_up[0].numel() + layer.w_down[0].numel()
        inactive_moe += n_inact * exp_w

    for tbl in net.lex_embs:
        inactive_lex += (tbl.num_embeddings - 1) * tbl.embedding_dim

    for eng in net.engrams:
        for tbl in eng.embs:
            inactive_engram += (tbl.num_embeddings - 1) * tbl.embedding_dim

    inactive_total = inactive_moe + inactive_lex + inactive_engram
    return {
        "totales": n_tot,
        "activos": n_tot - inactive_total,
        "inactivos_total": inactive_total,
        "inactivos_moe": inactive_moe,
        "inactivos_lex": inactive_lex,
        "inactivos_engram": inactive_engram,
        "canon": canon_params,
    }


def mhc_elementwise_flops_per_token(c) -> int:
    """Forward FLOPs per token of the mHC operations FlopCounterMode does not see (generous count)."""
    n, d, iters = int(getattr(c, "mhc_streams", 1)), c.hidden_size, int(getattr(c, "mhc_sinkhorn_iters", 6))
    if n <= 1:
        return 0
    per_sublayer = (
        4 * n * d                    # RMSNorm over the n*D concatenation
        + 10 * (2 * n + n * n)       # alpha scaling, biases, softmax (H_pre), 2*sigmoid (H_post)
        + n * n * (2 + 4 * iters)    # exp + max-shift, then per iteration row and column sums and divisions
        + 2 * n * d                  # read: sum_i H_pre[i] x_i
        + 3 * n * d                  # write: H_post * y + add (H_res @ x itself is a counted matmul)
    )
    per_layer_outside = 6 * 2 * n * d  # up to 6 stream means + broadcast adds per layer (PLE, lex, ROSA, Engram, taps)
    return 2 * c.num_hidden_layers * per_sublayer + c.num_hidden_layers * per_layer_outside


# abs, block sum, divide, round, clamp (2), q * alpha, Q - W, * lam, plus 1 for the per-block scale work
TQ2_REFRESH_FLOPS_PER_ELEMENT = 10


def tq2_flops(net, n_micros_per_step: int, steps: int) -> int:
    """Per step: one refresh + 2 adds per micro-batch. Per run: 12 more quantizer passes, which covers the
    exports (5 cuts + ck_100_raw) and the refreshes of the optional proxy evaluation (2 per call, 2 calls)."""
    if not getattr(net.config, "tq2_qat", False):
        return 0
    n_elig = sum(w.numel() for _, w, _ in net.tq2_targets())
    per_step = n_elig * (TQ2_REFRESH_FLOPS_PER_ELEMENT + 2 * n_micros_per_step)
    return per_step * steps + 12 * TQ2_REFRESH_FLOPS_PER_ELEMENT * n_elig


def _measure_math_flops(net: Gen27W7ForCausalLM, bsz: int, seq_len: int, device: str) -> int:
    c = net.config
    ids = torch.randint(2, c.vocab_size, (bsz, seq_len), device=device)
    y = torch.randint(2, c.vocab_size, (bsz, seq_len), device=device)
    net.zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.MATH):
        with FlopCounterMode(display=False) as fc:
            loss, _, _ = net.objective(ids, y, use_grouped_mm=False)
            loss.backward()
    net.zero_grad(set_to_none=True)
    return int(fc.get_total_flops())


def audit_flops_w7(
    net: Gen27W7ForCausalLM,
    opt,
    batch: int,
    micro: int,
    steps: int,
    seq_len: int,
    device: str,
    use_ema: bool = True,
    measure_net: Gen27W7ForCausalLM | None = None,
) -> dict:
    c = net.config
    p_info = count_model_params_w7(net)
    n_tot = p_info["totales"]
    n_act = p_info["activos"]
    tokens = batch * seq_len * steps
    n_micros_per_step = max(1, (batch + micro - 1) // micro)

    m_net = net if measure_net is None else measure_net
    router_fix = 6 * c.num_hidden_layers * c.hidden_size * (c.moe_experts - m_net.config.moe_experts) * seq_len
    was_training = m_net.training
    m_net.train()
    f1 = _measure_math_flops(m_net, 1, seq_len, device) + router_fix
    f2 = _measure_math_flops(m_net, 2, seq_len, device) + 2 * router_fix
    if not was_training:
        m_net.eval()

    row_flops_math = max(0, f2 - f1)
    micro_fixed_flops = max(0, f1 - row_flops_math)
    upper_tri_sdpa = 6 * c.num_hidden_layers * c.attn_dim * seq_len * (seq_len - 1)
    row_flops_causal = max(0, row_flops_math - upper_tri_sdpa)

    model_and_attn_flops = row_flops_causal * batch * steps + micro_fixed_flops * n_micros_per_step * steps
    canon_flops = 6 * p_info["canon"] * tokens
    opt_flops = int(opt.total_flops(steps))
    ema_flops = (3 * n_tot * steps) if use_ema else 0
    n_hash_tables = c.lex_tables + len(net.engrams) * c.engram_tables
    idx_flops = 16 * tokens * n_hash_tables
    rosa_flops = 2 * 64 * seq_len * tokens
    mhc_flops = 3 * mhc_elementwise_flops_per_token(c) * tokens
    tq2_ops = tq2_flops(net, n_micros_per_step, steps)

    flops_extended = (
        model_and_attn_flops + canon_flops + opt_flops + ema_flops + idx_flops + rosa_flops + mhc_flops + tq2_ops
    )
    flops_6nd = 6 * n_act * tokens
    reported = max(flops_6nd, flops_extended)

    return {
        "parametros": p_info,
        "tokens": tokens,
        "steps": steps,
        "batch": batch,
        "micro": micro,
        "seq_len": seq_len,
        "flops_6nd_active": flops_6nd,
        "flops_extended_causal": flops_extended,
        "flops_reported": reported,
        "within_minigolfo_cap": reported <= MINIGOLFO_CAP,
        "margin_pct": round(100.0 * (1.0 - reported / MINIGOLFO_CAP), 3),
        "breakdown": {
            "f1_math": f1,
            "f2_math": f2,
            "row_flops_math": row_flops_math,
            "micro_fixed_morph": micro_fixed_flops,
            "upper_tri_sdpa_sub": upper_tri_sdpa,
            "row_flops_causal": row_flops_causal,
            "model_and_attn": model_and_attn_flops,
            "canon_6n": canon_flops,
            "rosa_reserve": rosa_flops,
            "optimizer": opt_flops,
            "ema": ema_flops,
            "hash_indices": idx_flops,
            "mhc_elementwise": mhc_flops,
            "tq2_qat": tq2_ops,
            "router_fix_per_row": router_fix,
        },
    }
