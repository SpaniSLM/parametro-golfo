# Iberia Marea, 2026. Adaptación de Neorichi e Iznardo, Apache-2.0. Véase NOTICE.
"""Audit the forward and backward pass, optimizer, EMA and extra operations.

Use independent linear products in place of grouped_mm inside the PyTorch
counter so all selected experts are charged. Run the math backend with
one and two rows to separate per-row work from fixed microbatch work.

The masked reference charges every entry of the square attention matrix.
For packed training, replace only the QK and PV products, record the exact
segment lengths and include a QK recomputation in backward. The reported
budget is the larger of the operational estimate and active 6ND."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from modeling_marea import IberiaMareaForCausalLM

MINIGOLFO_CAP = 300_000_000_000_000_000


def cumulative_lengths(x: np.ndarray, max_segments: int) -> np.ndarray:
    """Start a segment at each row boundary and each EOS, including EOS in it."""
    if x.ndim != 2 or not x.size:
        raise ValueError("An input matrix is required")
    boundary = x == 1
    boundary[:, 0] = True
    starts = np.flatnonzero(boundary)
    if len(starts) > max_segments:
        raise ValueError("Too many segments in the microbatch")
    result = np.full(max_segments + 1, x.size, dtype=np.int32)
    result[:len(starts)] = starts
    return result


def segment_stats(tokens, rows: int, micro: int, seq: int = 1000) -> dict:
    """Count all segments of the *actual* ordered input, including repeats.

    Charge the complete diagonal and boundary tiles. Record both mathematical
    pairs and a sensitivity to the use of larger blocks on another device.
    """
    if not len(tokens) or tokens.shape[1] != seq + 1 or rows % micro:
        raise ValueError("Invalid segmentation input")
    hist = np.zeros(seq+1, dtype=np.int64)
    peak = 0
    for start in range(0, rows, 1024*micro):
        stop = min(rows, start+1024*micro)
        x = tokens[np.arange(start, stop) % len(tokens), :seq]
        boundary = x == 1
        boundary[:,0] = True
        peak = max(peak, int(boundary.reshape(-1, seq*micro).sum(1).max()))
        lengths = np.diff(np.flatnonzero(boundary), append=x.size)
        hist += np.bincount(lengths, minlength=seq+1)
    available = np.arange(seq+1, dtype=np.int64)
    if hist[0] or int(hist @ available) != seq*rows:
        raise ValueError("Inconsistent lengths")
    def charge(tile):
        blocks = (available + tile-1)//tile
        return int(hist @ (blocks*(blocks+1)//2)) * tile**2
    def rectangle(m, n):
        # A query block ending at q attends to keys 0..q-1. Round both
        # dimensions up, including a partial final query block.
        return np.asarray([
            m*n*sum((min(length, i+m)+n-1)//n for i in range(0, length, m))
            for length in range(seq+1)
        ], dtype=np.int64)
    # Head size 64 on the CUDA build used for training. Take a per-segment
    # envelope, independent of which applicable kernel is selected at run time.
    fw = np.maximum.reduce([rectangle(m,n) for m,n in
                            ((128,128),(64,128),(128,64),(64,256))])
    bw = np.maximum(rectangle(128,128),rectangle(64,128))
    return {
        "segments": int(hist.sum()), "max_per_micro": peak,
        "rows": rows, "tokens": rows*seq,
        "pairs": charge(1), "pairs_tiled128": charge(128), "pairs_tiled256": charge(256),
        "pairs_fwd_bound": int(hist @ fw), "pairs_bwd_bound": int(hist @ bw),
        "pairs_dense": int(hist @ (available**2)),
        "pairs_unsplit": rows*seq**2,
    }


def budget_segments(budget: dict, cfg, counts: dict) -> dict:
    """Replace only the self-attention QK and PV term of the dense reference.

    Charge 2 matmuls in forward, 4 in backward, plus one QK recomputation
    in the fused backward. No discount on pointer logits, other branches,
    optimizer, EMA, elementwise work or stream lookups.
    """
    if counts["tokens"] != budget["tokens"] or not cfg.intra_doc_mask:
        raise ValueError("Inconsistent attention budget")
    count = cfg.num_hidden_layers * cfg.attn_dim
    square = 12 * count * counts["pairs_unsplit"]
    if square > budget["breakdown"]["model_and_attn"] + budget["breakdown"]["square_reserve"]:
        raise ValueError("Missing attention term in reference")
    other = budget["flops_extended_square"] - square
    def extended(key):
        return other + 14 * count * counts[key]
    if cfg.head_dim != 64:
        raise ValueError("The kernel envelope is specific to head size 64")
    tiled = other + count * (4 * counts["pairs_fwd_bound"] + 10 * counts["pairs_bwd_bound"])
    total = max(budget["flops_6nd_active"], tiled)
    return dict(budget,
                segments=counts,
                segment_reference_qk_pv=square,
                flops_extended_segments=extended("pairs"),
                flops_extended_tiled128=extended("pairs_tiled128"),
                flops_extended_kernel_bound=tiled,
                flops_extended_tiled256=extended("pairs_tiled256"),
                flops_reported=total,
                within_minigolfo_cap=total<=MINIGOLFO_CAP,
                margin_pct=round(100.0*(1.-total/MINIGOLFO_CAP),3))


def count_model_params_w7(net: IberiaMareaForCausalLM) -> dict[str, int]:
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


def _measure_math_flops(net: IberiaMareaForCausalLM, bsz: int, seq_len: int, device: str) -> int:
    c = net.config
    ids = torch.randint(2, c.vocab_size, (bsz, seq_len), device=device)
    y = torch.randint(2, c.vocab_size, (bsz, seq_len), device=device)
    net.zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.MATH):
        stats = None
        if net.memory is not None:
            stats = torch.ones(bsz, seq_len, 20, dtype=torch.uint8, device=device)
            stats[..., 19] = 0
        with FlopCounterMode(display=False) as fc:
            loss, _, _ = net.objective(ids, y, use_grouped_mm=False, memory_stats=stats)
            loss.backward()
    net.zero_grad(set_to_none=True)
    return int(fc.get_total_flops())


def audit_flops_w7(
    net: IberiaMareaForCausalLM,
    opt,
    batch: int,
    micro: int,
    steps: int,
    seq_len: int,
    device: str,
    use_ema: bool = True,
) -> dict:
    c = net.config
    p_info = count_model_params_w7(net)
    n_tot = p_info["totales"]
    n_act = p_info["activos"]
    tokens = batch * seq_len * steps
    n_micros_per_step = max(1, (batch + micro - 1) // micro)

    was_training = net.training
    net.train()
    f1 = _measure_math_flops(net, 1, seq_len, device)
    f2 = _measure_math_flops(net, 2, seq_len, device)
    if not was_training:
        net.eval()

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

    flops_extended = model_and_attn_flops + canon_flops + opt_flops + ema_flops + idx_flops + rosa_flops
    flops_6nd = 6 * n_act * tokens
    # Include masked scores even if a kernel happens to skip them. FlopCounter
    # covers the learned memory projections. Counting each consulted integer
    # as a floating point parameter would be a different convention. For the
    # integer replay we also include a nominal lookup cost for sensitivity.
    square_reserve = upper_tri_sdpa * batch * steps
    memory_reserve = 4096 * tokens if net.memory is not None else 0
    # Allow for elementwise work outside the matmul counter (splines, pointwise
    # mixer functions, normalization, optimizer updates). This is an estimate,
    # not a hardware performance counter.
    elementwise_reserve = 4_000_000 * tokens + 32 * n_tot * steps
    # FlopCounter includes the controller projections. Reserve an additional
    # 192 operations/channel/layer for the two reads, two rotations, separate
    # writes and their gradients, plus the small control and readout functions.
    pair_reserve = 192 * c.num_hidden_layers * c.hidden_size * tokens if c.paired_residual else 0
    extended_square = flops_extended + square_reserve + memory_reserve + elementwise_reserve + pair_reserve
    reported = max(flops_6nd, extended_square)

    return {
        "parametros": p_info,
        "tokens": tokens,
        "steps": steps,
        "batch": batch,
        "micro": micro,
        "seq_len": seq_len,
        "flops_6nd_active": flops_6nd,
        "flops_extended_causal": flops_extended,
        "flops_extended_square": extended_square,
        "flops_6nd_full_lexical_tables_sensitivity": 6 * (n_act + p_info["inactivos_lex"] + p_info["inactivos_engram"]) * tokens,
        "flops_reported": reported,
        "within_minigolfo_cap": reported <= MINIGOLFO_CAP,
        "margin_pct": round(100.0 * (1.0 - reported / MINIGOLFO_CAP), 3),
        "breakdown": {
            "f1_math": f1,
            "f2_math": f2,
            "row_flops_math": row_flops_math,
            "micro_fixed_morph": micro_fixed_flops,
            "upper_tri_sdpa_sub": upper_tri_sdpa,
            "square_reserve": square_reserve,
            "memory_non_matmul": memory_reserve,
            "elementwise_reserve": elementwise_reserve,
            "pair_reserve": pair_reserve,
            "row_flops_causal": row_flops_causal,
            "model_and_attn": model_and_attn_flops,
            "canon_6n": canon_flops,
            "rosa_reserve": rosa_flops,
            "optimizer": opt_flops,
            "ema": ema_flops,
            "hash_indices": idx_flops,
        },
    }
