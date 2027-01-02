"""Count 6ND and forward + backward GEMMs separately (multiply-add = 2 FLOPs).

Each dense projection has one forward and two backward matmuls. QKᵀ and AV
each cost 6 * head_dim per query/key pair per head including backward.
Report both full rectangular SDPA and useful causal pairs. Kernel tile padding,
elementwise operations, softmax, recomputation and optimizer work are excluded.
"""
import json
from collections import Counter

import numpy as np
import torch
from torch import nn

from .configuration_tlm import TaperedLMConfig
from .modeling_tlm import TaperedLMForCausalLM


def document_pairs(rows, eos=1):
    """Count allowed pairs in packed inputs (exclude the final target column)."""
    total = 0
    for start in range(0, len(rows), 2048):
        x = rows[start:start + 2048, :-1]
        idx = np.arange(x.shape[1], dtype=np.int32)
        last = np.maximum.accumulate(np.where(x == eos, idx, 0), axis=1)
        total += int((idx + 1 - last).sum())
    return total


def audit_model(model, tokens=499_968_000, allowed_pairs=None):
    cfg = model.config
    length, d = cfg.max_position_embeddings, cfg.hidden_size
    if tokens <= 0 or tokens % length:
        raise ValueError("Expected complete context windows")
    causal = tokens * (length + 1) // 2
    if allowed_pairs is not None and not tokens <= allowed_pairs <= causal:
        raise ValueError("Invalid number of causal attention pairs")
    if cfg.arch == "baseline":
        allowed_pairs = causal
    breakdown = Counter()
    for name, p in model.named_parameters():
        key = name.split(".")[2] if name.startswith("blocks.") else name.split(".")[0]
        breakdown[key] += p.numel()
    params = sum(breakdown.values())
    moe = cfg.arch == "tlm_moe"
    active = params
    layers = []
    for i, block in enumerate(model.blocks):
        projections = {name: 6 * module.weight.numel() * tokens
                       for name, module in block.named_children()
                       if isinstance(module, (nn.Linear, nn.Conv1d))}
        if moe:
            experts = cfg.moe_expert_counts[i]
            dims = dict(experts=experts, expert_dim=cfg.moe_expert_dims[i],
                        shared_dim=cfg.moe_shared_dims[i], top_k=cfg.moe_top_k)
            for name in ("w_gate", "w_up", "w_down"):
                per_expert = getattr(block, name).numel() // experts
                active -= (experts - cfg.moe_top_k) * per_expert
                projections[name] = 6 * tokens * cfg.moe_top_k * per_expert
        else:
            dims = dict(mlp_dim=cfg.mlp_dims[i])
        layers.append(dict(layer=i, **dims, projections=projections,
                           matmul=sum(projections.values()), attention_dense=12 * d * tokens * length,
                           attention_causal=12 * d * causal,
                           attention_allowed=None if allowed_pairs is None else 12 * d * allowed_pairs))
    head = 6 * model.emb.weight.numel() * tokens
    matmul = head + sum(layer["matmul"] for layer in layers)
    # Independent uniform reference for the same number of attention and FFN matrices.
    kv = d * cfg.num_key_value_heads // cfg.num_attention_heads
    gated = cfg.arch != "baseline"
    canon = cfg.canon_kernel_size if getattr(cfg, "use_canon_conv", False) else 0
    per_block = d * (2 * d + 2 * kv + gated * d + canon)
    reference = {}
    if moe:
        n = len(layers)
        per_block += d * (cfg.moe_mean_experts + 3 * (cfg.moe_shared_dim + cfg.moe_top_k * cfg.moe_expert_dim))
        norms = d + n * (2 * d + 2 * (d // cfg.num_attention_heads))
        scalars = (n - 1) * (cfg.use_x0_residual + cfg.use_value_residual) + (n - n // 2) * cfg.use_unet_skip
        uniform_active = d * cfg.vocab_size + n * per_block + norms + scalars
        uniform_params = uniform_active + 3 * n * d * (cfg.moe_mean_experts - cfg.moe_top_k) * cfg.moe_expert_dim
        # Simultaneous count and width tapers add a covariance term to total storage.
        delta = 3 * d * sum((e - cfg.moe_mean_experts) * (w - cfg.moe_expert_dim)
                            for e, w in zip(cfg.moe_expert_counts, cfg.moe_expert_dims))
        if active != uniform_active or params != uniform_params + delta:
            raise ValueError("MoE parameters disagree with the uniform budget and count-width covariance")
        reference = dict(uniform_params=uniform_params, uniform_active_params=uniform_active,
                         params_delta_vs_uniform=delta)
    else:
        per_block += d * (2 + gated) * cfg.intermediate_size
    uniform = head + 6 * tokens * len(layers) * per_block
    if matmul != uniform:
        raise ValueError("Taper changed the uniform matmul budget")
    return dict(params=params, active_params=active, **reference, breakdown=dict(breakdown),
                tokens=tokens, flops_6nd=6 * active * tokens,
                layers=layers, lm_head=head, matmul=matmul, uniform_matmul=uniform,
                matmul_plus_dense_attention=matmul + sum(l["attention_dense"] for l in layers),
                matmul_plus_causal_attention=matmul + sum(l["attention_causal"] for l in layers),
                matmul_plus_allowed_attention=None if allowed_pairs is None else
                matmul + sum(l["attention_allowed"] for l in layers))


if __name__ == "__main__":
    with torch.device("meta"):
        for arch in ("baseline", "tlm_gated", "tlm_v2", "tlm_moe"):
            for schedule in ("uniform", "cosine"):
                model = TaperedLMForCausalLM(TaperedLMConfig(arch=arch, schedule=schedule))
                audit = audit_model(model)
                print(arch, schedule, json.dumps({k: audit[k] for k in
                                                  ("params", "active_params", "flops_6nd", "matmul")}))
