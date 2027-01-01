"""Group-256 ternary QAT (TQ2_0) for unamuno-v3: lam schedule, per-step refresh, export and audit.

The quantizer is the one of RHerAle/ternary (src/quant_group256.py at 55022e3, Apache-2.0):
blocks of 256 consecutive weights along in_features, FP32 absmean scale per block,
q = clamp(round(W / alpha), -1, 1), straight-through estimator, and on export
W = q.to(float16) * alpha_fp16. `_compute_absmean_q_alpha`, `compute_group256_q_alpha` and the core of
`snap_tensor_group256` are copied from there (absmean only, statistics dropped).

Training (see TQ2Linear in modeling_w7.py): every eligible matrix W gets an offset
delta = lam * (Q(W) - W), computed here once per optimizer step in FP32, outside autocast and without
grad. The forward uses W + delta, which is the forward value of the fork's
W_eff = (1 - lam) * W + lam * STE(W), and its gradient w.r.t. W is the identity, as with the STE.
Weights do not change between micro-batches of one step, so quantizing once per step is exact.
Expert tensors [E, out, in] are quantized as E matrices [out, in] (rows of 256-blocks along in), as the
GGUF converter would store them.

Phase 2 (qat_tq2.py) also takes from here the distillation pieces: `mix_logprobs` (the model's final
11-branch distribution), `topk_tail_kl` and `distill_loss` (cross-entropy + Top-K/tail KL of
RHerAle/ternary src/distill_loss.py, T = 1), `teacher_topk` and `freeze_for_qat`.
"""
from __future__ import annotations

import math

import torch

QK_K = 256
FP16_MAX = 65504.0
TQ2_0_BITS_PER_WEIGHT = 2.0625  # ggml block_tq2_0: 64 bytes of trits + one FP16 scale per 256 weights


def _compute_absmean_q_alpha(w_g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 absmean scale and ternary codes for blocks ``(..., 256)``."""
    alpha_g = w_g.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    q_g = torch.clamp(torch.round(w_g / alpha_g), -1.0, 1.0)
    return alpha_g, q_g


def compute_group256_q_alpha(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 ``(alpha_g, q_g)`` for a 2D weight with ``in_features % 256 == 0``."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    if in_features % QK_K != 0:
        raise ValueError(f"in_features ({in_features}) must be divisible by QK_K ({QK_K})")
    w_g = weight.detach().to(torch.float32).reshape(out_features, in_features // QK_K, QK_K)
    return _compute_absmean_q_alpha(w_g)


@torch.no_grad()
def snap_tensor_group256(weight: torch.Tensor) -> torch.Tensor:
    """Exact TQ2_0 weights ``q.to(float16) * alpha_fp16`` of a 2D matrix, returned in float32."""
    out_features, in_features = weight.shape
    alpha_g, q_g = compute_group256_q_alpha(weight)
    alpha_g = torch.nan_to_num(alpha_g, nan=0.0, posinf=FP16_MAX, neginf=0.0)
    alpha_fp16 = alpha_g.clamp(min=0.0, max=FP16_MAX).to(torch.float16)
    q_clean = torch.where(alpha_fp16 > 0, q_g, torch.zeros_like(q_g))  # zero trits if the scale underflows
    return (q_clean.to(torch.float16) * alpha_fp16).reshape(out_features, in_features).to(torch.float32)


def _as_rows(w: torch.Tensor) -> torch.Tensor:
    return w.reshape(-1, w.shape[-1])  # [E, out, in] -> [E*out, in]: blocks stay along in


def tq2_lambda(step: int, steps: int, start: float, full: float) -> float:
    """lam of optimizer step `step` (1-based): 0 up to floor(start*steps), linear ramp, 1 from floor(full*steps)
    on. Integer step boundaries as the checkpoint cuts (steps * p // 100), so ck_025 is fully ternary."""
    s0 = math.floor(start * steps + 1e-9)
    s1 = math.floor(full * steps + 1e-9)
    if step >= s1:
        return 1.0
    if step <= s0:
        return 0.0
    return (step - s0) / (s1 - s0)


@torch.no_grad()
def tq2_refresh(net, lam: float) -> None:
    """delta = lam * (Q(W) - W) for every ternary matrix, in FP32 outside autocast."""
    with torch.autocast(next(net.parameters()).device.type, enabled=False):
        for _, w, delta in net.tq2_targets():
            w32 = w.detach().float()
            alpha, q = compute_group256_q_alpha(_as_rows(w32))
            wq = (q * alpha).reshape(w.shape)
            delta.copy_((wq - w32) if lam >= 1.0 else lam * (wq - w32))


@torch.no_grad()
def tq2_export_state_dict(net, state_dict: dict, lam: float) -> dict:
    """State dict to save: (1 - lam) * W + lam * Q(W) on the ternary matrices, with Q the exact TQ2_0 snap.
    lam = 1 stores q.to(float16) * alpha_fp16 in float32; lam = 0 stores W untouched."""
    out = dict(state_dict)
    if lam <= 0.0:
        return out
    for name, _, _ in net.tq2_targets():
        w = state_dict[name].detach().float()
        snap = snap_tensor_group256(_as_rows(w)).reshape(w.shape)
        out[name] = snap if lam >= 1.0 else (1.0 - lam) * w + lam * snap
    return out


def _table_param_names(net) -> set[str]:
    names = {f"{n}.weight" for n, m in net.named_modules() if isinstance(m, torch.nn.Embedding)}
    return names | {"mos_base"}  # [V, mos_rank] per-token table


def tq2_audit(net, lam: float) -> dict:
    """Ternary / float split of a checkpoint exported with `lam` (`tq2_audit.json`)."""
    targets = net.tq2_targets()
    tern_names = [n for n, _, _ in targets]
    n_elig = sum(w.numel() for _, w, _ in targets)
    n_elig_mats = sum(w.shape[0] if w.ndim == 3 else 1 for _, w, _ in targets)
    params = dict(net.named_parameters())
    tables = _table_param_names(net)
    linear_names = {f"{n}.weight" for n, m in net.named_modules() if isinstance(m, torch.nn.Linear)}
    expert_names = {n for n in params if n.endswith(".w_up") or n.endswith(".w_down")}
    matrix_names = (linear_names | expert_names) - tables
    n_matrix = sum(params[n].numel() for n in matrix_names)
    n_all = sum(p.numel() for p in params.values())
    n_tables = sum(params[n].numel() for n in tables if n in params)
    ternary = n_elig if lam >= 1.0 else 0  # 0 < lam < 1 is a blend, not ternary yet
    n_experts = sum(params[n].numel() for n in expert_names)
    return {
        "lam": lam,
        "matrices_ternarias": n_elig_mats if lam >= 1.0 else 0,
        "tensores_ternarios": len(targets) if lam >= 1.0 else 0,
        "matrices_elegibles": n_elig_mats,
        "elementos_elegibles": n_elig,
        "elementos_ternarios": ternary,
        "elementos_float": n_all - ternary,
        "pct_ternario_matrices_sin_tablas": round(100.0 * ternary / max(1, n_matrix), 3),
        "pct_ternario_con_tablas_y_embeddings": round(100.0 * ternary / max(1, n_matrix + n_tables), 3),
        "pct_ternario_todos_los_parametros": round(100.0 * ternary / max(1, n_all), 3),
        "elementos_matrices_sin_tablas": n_matrix,
        "elementos_tablas_y_embeddings": n_tables,
        "parametros_totales": n_all,
        "mib_expertos_tq2_0": round(n_experts * TQ2_0_BITS_PER_WEIGHT / 8 / 2**20, 2),
        "tensores_ternarios_nombres": tern_names,
        "matrices_float_nombres": sorted(matrix_names - set(tern_names)),
    }


def mix_logprobs(net, out_pkg, ids: torch.Tensor) -> torch.Tensor:
    """Normalised log-probabilities [B, T, V] of the final 11-branch mixture (generative MoS + pointer and
    suffix copy branches): the computation of Gen27W7ForCausalLM.forward after `distributions`, copied here so
    that modeling_w7.py, which ships inside the phase-1 checkpoints, stays untouched. A test checks that it
    equals `forward` bit for bit."""
    x_final, w_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg
    t = ids.size(1)
    l1, _, l2, _ = net._compute_gen_logprobs_chunk(x_final, w_lm, mos_h, w_mos, mos_pi)
    p_gen_vocab = mos_pi[..., 0:1] * l1.softmax(dim=-1) + mos_pi[..., 1:2] * l2.softmax(dim=-1)
    w_gen = mix_probs[..., 0:1]
    cpy_total = None
    for hi in range(3):
        w_h = mix_probs[..., 1 + hi : 2 + hi]
        w_gen = w_gen + w_h * ptr_null[:, hi].unsqueeze(-1)
        term = w_h * ptr_w[:, hi]
        cpy_total = term if cpy_total is None else (cpy_total + term)
    w_ind = mix_probs[..., 4:5]  # head 3 is induction (emits cont_toks = ids[j+1])
    w_gen = w_gen + w_ind * ptr_null[:, 3].unsqueeze(-1)
    cont_w_total = w_ind * ptr_w[:, 3]
    for idx_k, wk in enumerate(suf_w_list):
        cont_w_total = cont_w_total + mix_probs[..., 5 + idx_k : 6 + idx_k] * wk
    probs = w_gen * p_gen_vocab
    probs.scatter_add_(-1, ids.unsqueeze(1).expand(-1, t, -1), cpy_total)
    probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), cont_w_total)
    logprobs = probs.clamp_min(1e-30).log()
    return logprobs - logprobs.logsumexp(dim=-1, keepdim=True)


def topk_tail_kl(log_p_s: torch.Tensor, t_logp: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
    """Mean per token of KL(teacher || student) over the teacher's Top-K tokens plus one bucket with the
    rest of the vocabulary (`_chunk_loss_fn` of RHerAle/ternary src/distill_loss.py with T = 1). Both
    distributions are normalised, so the tail mass is 1 - sum(top-k); it is floored at 1e-6."""
    s_logp = log_p_s.gather(-1, t_idx)
    p_t = t_logp.exp()
    kl = (p_t * (t_logp - s_logp)).sum(dim=-1)
    tail_t = (1.0 - p_t.sum(dim=-1)).clamp_min(1e-6)
    tail_s = (1.0 - s_logp.exp().sum(dim=-1)).clamp_min(1e-6)
    return (kl + tail_t * (tail_t.log() - tail_s.log())).mean()


@torch.no_grad()
def teacher_topk(teacher, ids: torch.Tensor, k: int, use_grouped_mm: bool = True):
    """(log-probabilities, token ids) [B, T, K] of the K most likely tokens of the teacher's final mixture."""
    lp = mix_logprobs(teacher, teacher.distributions(ids, aux=False, use_grouped_mm=use_grouped_mm), ids)
    return lp.topk(k, dim=-1)


def distill_loss(net, ids, y, t_logp, t_idx, kl_weight: float, use_grouped_mm: bool = True):
    """(1 - kl_weight) * CE + kl_weight * KL_topk_tail on the student's final mixture; no dropout, no row
    weights and no auxiliary losses. Returns (loss, CE, KL)."""
    lp = mix_logprobs(net, net.distributions(ids, aux=False, use_grouped_mm=use_grouped_mm), ids)
    ce = -lp.gather(-1, y.unsqueeze(-1)).mean()
    kl = topk_tail_kl(lp, t_logp, t_idx)
    return (1.0 - kl_weight) * ce + kl_weight * kl, ce.detach(), kl.detach()


def freeze_for_qat(net) -> list[str]:
    """Freeze what phase 2 does not train: every table indexed by token or by hash (nn.Embedding) and the
    MoE routers. Returns the frozen parameter names."""
    frozen = []
    for name, mod in net.named_modules():
        if isinstance(mod, torch.nn.Embedding) or (isinstance(mod, torch.nn.Linear) and name.endswith(".router")):
            mod.weight.requires_grad_(False)
            frozen.append(f"{name}.weight")
    return frozen
