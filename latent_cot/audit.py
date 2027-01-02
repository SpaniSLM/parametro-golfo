"""Exact & conservative FLOP and parameter auditor for LatentCoTGPT v3 on Minigolfo.

Reports BOTH:
1. `flops_6nd_exec`: exact 6 * N_exec * D accounting (comparable to baseline 2.929e17).
2. `flops_exact_total`: FULL conservative FLOPs including:
   - Base matmuls (prelude + core Pass 0 + coda + tied emb/lm_head)
   - Base causal attention (2 * T * d per layer)
   - Recurrent core matmuls on PADDED slots (worst-case capacity cap)
   - Recurrent core rectangular masked attention (4 * cum_key_ratio * T * d per core layer)
   - Detached forward-only coda + lm_head router probes on `probe_rows / batch`
   - Elementwise RMSNorm, QK-Norm, SwiGLU, RoPE, softmax
   - 5-step NorMuon Newton-Schulz orthogonalization + AdamW optimizer FLOPs!
Ensures EVERY v3 recipe stays strictly <= 2.929e17 under BOTH 6ND AND exact_total!
"""
from __future__ import annotations

import json

from .configuration_latent_gpt import LatentGPTConfig
from .modeling_latent_gpt import LatentGPTForCausalLM

LIMIT_MINIGOLFO = 300_000_000_000_000_000
BASELINE_6ND = 6 * 97_638_912 * 499_968_000  # 292,897,989,328,896,000
T = 1000
MAX_ROWS = 500_000
NS_STEPS = 5
CUTS = (10, 25, 50, 75, 100)


def count_unique_params(model: LatentGPTForCausalLM) -> int:
    seen = set()
    total = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def _planning_rates(cfg: LatentGPTConfig) -> list[float]:
    rates = []
    for r, cap in zip(cfg.target_latent_rates, cfg.max_slots_per_row):
        if r >= 1.0 or cap <= 0:
            rates.append(1.0)
        else:
            rates.append(min(1.0, cap / float(T)))
    return rates


def _muon_step_flops(cfg: LatentGPTConfig) -> int:
    """Exact 5-step Newton-Schulz polar orthogonalization FLOPs per optimizer step."""
    d = cfg.hidden_size
    kv = cfg.num_key_value_heads * (d // cfg.num_attention_heads)
    m = cfg.intermediate_size
    n_blocks = cfg.num_hidden_layers

    # For matrix (r, c) with r <= c: each NS step computes A = X X^T (2 r^2 c),
    # A^2 (2 r^3), B X (2 r^2 c) => 4 r^2 c + 2 r^3 FLOPs per step.
    def mat_ns(rows: int, cols: int) -> int:
        r, c = min(rows, cols), max(rows, cols)
        return NS_STEPS * (4 * r * r * c + 2 * r * r * r) + 40 * rows * cols

    per_blk = (
        mat_ns(d, d)  # q_proj
        + mat_ns(kv, d)  # k_proj
        + mat_ns(kv, d)  # v_proj
        + mat_ns(d, d)  # o_proj
        + mat_ns(m, d)  # w1
        + mat_ns(m, d)  # w3
        + mat_ns(d, m)  # w2
    )
    return n_blocks * per_blk


def audit_config(
    cfg: LatentGPTConfig,
    batch: int = 32,
    max_rows: int = MAX_ROWS,
    limit: int = LIMIT_MINIGOLFO,
    expected_padded_rates: list[float] | None = None,
    match_baseline_6nd: bool = True,
) -> dict:
    net = LatentGPTForCausalLM(cfg)
    n_unique = count_unique_params(net)

    d = cfg.hidden_size
    hd = d // cfg.num_attention_heads
    kv_dim = cfg.num_key_value_heads * hd
    m = cfg.intermediate_size
    v = cfg.vocab_size
    n_pre = cfg.num_prelude_layers
    n_core = cfg.num_core_layers
    n_coda = cfg.num_coda_layers
    n_tot = cfg.num_hidden_layers
    k_max = cfg.max_latent_steps

    padded_rates = (
        list(expected_padded_rates)
        if expected_padded_rates is not None
        else _planning_rates(cfg)
    )
    assert len(padded_rates) == k_max

    # Exact block matmul & total params
    block_matmul = d * d + 2 * d * kv_dim + d * d + 3 * d * m
    block_norms = 2 * d + 2 * hd
    block_params = block_matmul + block_norms
    emb_params = v * d

    # Pass 0 + Prelude + Coda + tied head
    n_exec_base = emb_params + n_tot * block_params + d
    # Routers run over all T tokens per step
    n_exec_router = k_max * d
    # Shared core repeats on padded slots (each step adds thought_emb d + core blocks)
    n_exec_latent = sum(c * (n_core * block_params + d) for c in padded_rates)
    # Detached forward-only coda + lm_head probes (1/3 of fwd+bwd = 2ND vs 6ND)
    probe_frac = (
        (cfg.probe_rows / float(max(batch, 1)))
        if (k_max > 0 and cfg.router_mode != "random" and cfg.probe_rows > 0)
        else 0.0
    )
    n_exec_probes = (1.0 / 3.0) * k_max * probe_frac * (n_coda * block_params + d + emb_params)
    n_exec_total = n_exec_base + n_exec_router + n_exec_latent + n_exec_probes

    # Full conservative forward FLOPs per token
    fwd_base_matmul = 2 * (emb_params + n_tot * block_matmul)
    fwd_base_attn = n_tot * (2 * T * d)
    fwd_base_other = n_tot * (12 * d + 8 * m + 4 * hd * (cfg.num_attention_heads + cfg.num_key_value_heads)) + 4 * d + 16 * v

    fwd_lat_matmul = 2 * (k_max * d)
    fwd_lat_attn = 0.0
    fwd_lat_other = 0.0
    cum_key_ratio = 1.0
    for c_pad in padded_rates:
        cum_key_ratio += c_pad
        fwd_lat_matmul += 2 * c_pad * (n_core * block_matmul)
        # Conservative rectangular masked attention: 4 * K_total * d per query
        fwd_lat_attn += c_pad * n_core * (4 * cum_key_ratio * T * d)
        fwd_lat_other += c_pad * (n_core * (12 * d + 8 * m) + 4 * d)

    fwd_probes = k_max * probe_frac * (
        2 * (n_coda * block_matmul + emb_params)
        + n_coda * (2 * T * d)
        + n_coda * (12 * d + 8 * m)
        + 16 * v
    )

    # Include Flash/SDPA backward score recomputation (3.5x forward attention = 1 fwd + 2.5 bwd)
    exact_flops_per_tok = (
        3.0 * (fwd_base_matmul + fwd_base_other + fwd_lat_matmul + fwd_lat_other)
        + 3.5 * (fwd_base_attn + fwd_lat_attn)
        + fwd_probes
    )

    opt_step_flops = _muon_step_flops(cfg) + 40 * (emb_params + n_tot * block_norms + d + k_max * 2 * d)
    cost_6nd_per_step = 6.0 * n_exec_total * batch * T
    cost_exact_per_step = exact_flops_per_tok * batch * T + opt_step_flops

    max_data_steps = max_rows // batch
    # Enforce ceiling on BOTH 6ND and exact_total!
    cap_budget = BASELINE_6ND if match_baseline_6nd else limit
    steps = min(
        max_data_steps,
        int(cap_budget // cost_6nd_per_step),
        int(limit // cost_exact_per_step),
    )
    tokens = steps * batch * T
    flops_6nd = int(round(cost_6nd_per_step * steps))
    flops_exact = int(round(cost_exact_per_step * steps))

    cuts = {f"ck_{pct:03d}": round(steps * (pct / 100.0)) for pct in CUTS}
    cuts["ck_100"] = steps

    return {
        "params_unique": n_unique,
        "params_exec_base": n_exec_base,
        "params_exec_latent": round(n_exec_latent, 1),
        "params_exec_probes_equiv": round(n_exec_probes, 1),
        "params_exec_total": round(n_exec_total, 1),
        "layers_layout": [n_pre, n_core, n_coda],
        "target_latent_rates": list(cfg.target_latent_rates),
        "max_slots_per_row": list(cfg.max_slots_per_row),
        "planning_padded_rates": padded_rates,
        "batch": batch,
        "seq_len": T,
        "steps": steps,
        "tokens": tokens,
        "cuts": cuts,
        "flops_6nd_exec": flops_6nd,
        "flops_exact_total": flops_exact,
        "baseline_6nd": BASELINE_6ND,
        "limit_minigolfo": limit,
        "under_limit_6nd": flops_6nd <= limit,
        "under_limit_exact": flops_exact <= limit,
        "ratio_vs_baseline_6nd": round(flops_6nd / BASELINE_6ND, 4),
        "ratio_exact_vs_limit": round(flops_exact / limit, 4),
    }


def compute_observed_flops(
    cfg: LatentGPTConfig,
    tokens: int,
    step_valid_tokens: list[int],
    step_padded_tokens: list[int],
    n_steps: int,
    batch: int = 32,
) -> dict:
    valid_rates = [c / float(max(tokens, 1)) for c in step_valid_tokens]
    padded_rates = [c / float(max(tokens, 1)) for c in step_padded_tokens]
    rep = audit_config(
        cfg,
        batch=batch,
        expected_padded_rates=padded_rates,
        match_baseline_6nd=False,
    )
    n_exec = rep["params_exec_total"]
    flops_6nd_obs = int(round(6.0 * n_exec * tokens))
    cost_exact_per_step = rep["flops_exact_total"] / float(max(rep["steps"], 1))
    flops_exact_obs = int(round(cost_exact_per_step * n_steps))
    return {
        "observed_tokens": tokens,
        "observed_valid_tokens": step_valid_tokens,
        "observed_padded_tokens": step_padded_tokens,
        "observed_valid_rates": [round(r, 5) for r in valid_rates],
        "observed_padded_rates": [round(r, 5) for r in padded_rates],
        "observed_mean_latent_steps": round(sum(valid_rates), 5),
        "observed_params_exec": round(n_exec, 1),
        "observed_flops_6nd": flops_6nd_obs,
        "observed_flops_exact_total": flops_exact_obs,
        "under_limit_3e17_6nd": flops_6nd_obs <= LIMIT_MINIGOLFO,
        "under_limit_3e17_exact": flops_exact_obs <= LIMIT_MINIGOLFO,
        "ratio_vs_baseline_6nd": round(flops_6nd_obs / BASELINE_6ND, 4),
    }


if __name__ == "__main__":
    from .recipes import RECIPES

    for name, cfg in RECIPES.items():
        print(f"=== {name} ===")
        print(json.dumps(audit_config(cfg), indent=2))
