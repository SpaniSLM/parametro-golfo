"""Operadores de proyección ternaria exacta por proyección: AbsMean, AltMin, Babai bloqueado e ICD."""
from __future__ import annotations

import torch


@torch.no_grad()
def project_absmean(v: torch.Tensor, eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """Proyección BitNet b1.58 estándar (escala escalar α = mean(|V|))."""
    vf = v.float()
    alpha = vf.abs().mean().clamp(min=eps)
    t = torch.round(vf / alpha).clamp(-1.0, 1.0).to(torch.int8)
    return t, alpha


@torch.no_grad()
def project_altmin(
    v: torch.Tensor,
    n_iters: int = 3,
    eps: float = 1e-8,
    alpha_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Minimización alternante exacta min_{α>0, T∈{-1,0,+1}} ||V - α·T||_F^2.

    Garantiza reducción monótona del MSE en cada iteración con 1 escala escalar α por proyección.
    """
    vf = v.float()
    alpha = alpha_init.float().clamp(min=eps) if alpha_init is not None else vf.abs().mean().clamp(min=eps)
    t = torch.round(vf / alpha).clamp(-1.0, 1.0)
    for _ in range(max(n_iters, 1)):
        nnz = (t != 0).sum()
        if nnz.item() > 0:
            alpha = ((vf * t).sum() / nnz.float()).clamp(min=eps)
        t = torch.round(vf / alpha).clamp(-1.0, 1.0)
    return t.to(torch.int8), alpha


@torch.no_grad()
def quadratic_objective(
    t: torch.Tensor,
    alpha: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor | None,
    h_tilde: torch.Tensor,
) -> float:
    """Evalúa f(Z) = 0.5·tr((Z-W) H̃ (Z-W)^T) - <U, Z> con Z = α·T."""
    z = t.float() * alpha.float()
    diff = z - w.float()
    quad = 0.5 * ((diff @ h_tilde) * diff).sum()
    if u is not None:
        quad = quad - (u.float() * z).sum()
    return float(quad.item())


@torch.no_grad()
def hessian_altmin_alpha(
    t: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor | None,
    h_tilde: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Solución exacta en forma cerrada de min_{α>0} 0.5·tr((αT-W) H̃ (αT-W)^T) - <U, αT>."""
    tf = t.float()
    th = tf @ h_tilde
    num = (th * w.float()).sum()
    if u is not None:
        num = num + (tf * u.float()).sum()
    den = (th * tf).sum().clamp(min=eps)
    return (num / den).clamp(min=eps)


@torch.no_grad()
def prepare_curvature_factors(
    h_norm: torch.Tensor,
    mu: float,
    act_order: bool = True,
    damp_extra: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Precalcula los factores de curvatura compartidos para una capa lineal (p. ej. Q, K, V).

    H̃ = μ·Ĥ + (1 + damp_extra)·I es estrictamente definida positiva (λ_min ≥ 1).
    Devuelve perm, inv_perm, h_tilde (permutada), h_inv (permutada) y u_chol (Cholesky superior de H̃^{-1}).
    """
    n = h_norm.shape[0]
    device = h_norm.device
    eye = torch.eye(n, dtype=torch.float32, device=device)
    h_tilde = mu * h_norm.float() + (1.0 + damp_extra) * eye
    h_tilde = 0.5 * (h_tilde + h_tilde.T)

    if act_order:
        perm = torch.argsort(torch.diagonal(h_tilde), descending=True)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(n, device=device)
        h_tilde = h_tilde[perm][:, perm].contiguous()
    else:
        perm = torch.arange(n, device=device)
        inv_perm = perm

    # Cholesky robusto con fallback de damping progresivo si hiciera falta
    chol_l = None
    extra = 0.0
    for _ in range(5):
        h_try = h_tilde if extra == 0.0 else h_tilde + extra * eye
        chol_l, info = torch.linalg.cholesky_ex(h_try)
        if int(info.item()) == 0:
            if extra > 0.0:
                h_tilde = h_try
            break
        extra = 1e-2 if extra == 0.0 else extra * 10.0
    assert chol_l is not None, "Fallo en Cholesky de H̃"

    h_inv = torch.cholesky_inverse(chol_l)
    h_inv = 0.5 * (h_inv + h_inv.T)
    u_chol, info_u = torch.linalg.cholesky_ex(h_inv, upper=True)
    if int(info_u.item()) != 0:
        u_chol = torch.linalg.cholesky(h_inv + 1e-5 * eye, upper=True)

    return {
        "perm": perm,
        "inv_perm": inv_perm,
        "h_tilde": h_tilde,
        "h_inv": h_inv,
        "u_chol": u_chol,
    }


@torch.no_grad()
def _icd_refine(
    t: torch.Tensor,
    alpha: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor | None,
    h_tilde: torch.Tensor,
    sweeps: int = 1,
    refit_alpha: bool = True,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Refinamiento exacto por Integer Coordinate Descent (ICD) vectorizado por filas.

    Mantiene el gradiente residual R = (α·T - W) H̃ - U y realiza actualizaciones exactas
    en 1D por columna j en paralelo sobre todas las filas m.
    """
    n = h_tilde.shape[0]
    h_diag = torch.diagonal(h_tilde).clamp(min=eps)
    wf = w.float()
    uf = u.float() if u is not None else None
    t_cur = t.clone()
    a_cur = alpha.float().clamp(min=eps)
    total_flips = 0

    for _ in range(max(sweeps, 0)):
        r = (t_cur.float() * a_cur - wf) @ h_tilde
        if uf is not None:
            r.sub_(uf)

        sweep_flips = 0
        for j in range(n):
            t_old = t_cur[:, j]
            z_old = t_old.float() * a_cur
            target = z_old - r[:, j] / h_diag[j]
            t_new = torch.round(target / a_cur).clamp(-1.0, 1.0).to(torch.int8)
            diff_t = t_new - t_old
            nz_mask = diff_t != 0
            if bool(nz_mask.any().item()):
                idx = torch.nonzero(nz_mask, as_tuple=False).squeeze(1)
                dz = diff_t[idx].float() * a_cur
                t_cur[idx, j] = t_new[idx]
                r.index_add_(0, idx, torch.outer(dz, h_tilde[j]))
                sweep_flips += int(idx.numel())

        total_flips += sweep_flips
        if refit_alpha:
            a_cur = hessian_altmin_alpha(t_cur, wf, uf, h_tilde, eps=eps)
        if sweep_flips == 0:
            break

    return t_cur, a_cur, total_flips


@torch.no_grad()
def project_babai_icd(
    w: torch.Tensor,
    u: torch.Tensor | None,
    factors: dict[str, torch.Tensor],
    block_size: int = 128,
    icd_sweeps: int = 0,
    altmin_iters: int = 2,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Proyección discreta informada por curvatura: Babai bloqueado (GPTQ) + Hessian-AltMin + ICD opcional.

    Resuelve:
        min_{α>0, T∈{-1,0,+1}^{m×n}} 0.5·tr((αT - W) H̃ (αT - W)^T) - <U, αT>
    equivalente a min 0.5·tr((αT - V) H̃ (αT - V)^T) con V = W + U·H̃^{-1}.

    Incluye salvaguarda estricta: compara el objetivo cuadrático exacto frente a AltMin euclídeo
    y siempre garantiza obj_final <= obj_euclid.
    """
    perm = factors["perm"]
    inv_perm = factors["inv_perm"]
    h_tilde = factors["h_tilde"]
    h_inv = factors["h_inv"]
    u_chol = factors["u_chol"]

    wf = w.float()[:, perm].contiguous()
    uf = u.float()[:, perm].contiguous() if u is not None else None
    v = wf if uf is None else (wf + uf @ h_inv)

    # Referencia euclídea (AltMin sobre V) para inicializar α y comprobar ganancia exacta
    t_euc, alpha = project_altmin(v, n_iters=altmin_iters, eps=eps)
    alpha_euc_h = hessian_altmin_alpha(t_euc, wf, uf, h_tilde, eps=eps)
    obj_euc = quadratic_objective(t_euc, alpha_euc_h, wf, uf, h_tilde)

    # Babai Nearest Plane por bloques (BLAS-3) con escala escalar α
    m, n = v.shape
    e_mat = v.clone()
    t_babai = torch.empty((m, n), dtype=torch.int8, device=w.device)
    a_val = alpha_euc_h.float().clamp(min=eps)

    for b in range(0, n, block_size):
        end = min(b + block_size, n)
        bs = end - b
        e_blk = e_mat[:, b:end].clone()
        err_blk = torch.zeros_like(e_blk)
        u_blk = u_chol[b:end, b:end]

        for k in range(bs):
            w_col = e_blk[:, k]
            t_col = torch.round(w_col / a_val).clamp(-1.0, 1.0)
            t_babai[:, b + k] = t_col.to(torch.int8)
            err_k = (w_col - a_val * t_col) / u_blk[k, k].clamp(min=eps)
            err_blk[:, k] = err_k
            if k + 1 < bs:
                e_blk[:, k + 1 :].add_(torch.outer(err_k, u_blk[k, k + 1 :]), alpha=-1.0)

        if end < n:
            e_mat[:, end:].addmm_(err_blk, u_chol[b:end, end:], alpha=-1.0)

    # Re-escala exacta α* bajo la métrica de curvatura H̃, acotada a ±15 % de α_euc
    # para que outliers extremos de activación no distorsionen la escala global de la proyección
    alpha_h = hessian_altmin_alpha(t_babai, wf, uf, h_tilde, eps=eps)
    alpha_cur = alpha_h.clamp(min=float(alpha_euc_h.item()) * 0.85, max=float(alpha_euc_h.item()) * 1.15)
    t_cur = t_babai
    icd_flips = 0

    if icd_sweeps > 0:
        t_cur, alpha_icd, icd_flips = _icd_refine(
            t_cur,
            alpha_cur,
            wf,
            uf,
            h_tilde,
            sweeps=icd_sweeps,
            refit_alpha=True,
            eps=eps,
        )
        alpha_cur = alpha_icd.clamp(min=float(alpha_euc_h.item()) * 0.85, max=float(alpha_euc_h.item()) * 1.15)

    obj_curv = quadratic_objective(t_cur, alpha_cur, wf, uf, h_tilde)

    # Salvaguarda de monotonía estricta
    accepted = obj_curv <= obj_euc
    if not accepted:
        t_cur = t_euc
        alpha_cur = alpha_euc_h
        obj_final = obj_euc
    else:
        obj_final = obj_curv

    t_out = t_cur[:, inv_perm].contiguous()
    gain_abs = obj_euc - obj_final
    denom = abs(obj_euc) + 1e-12
    info = {
        "accepted": accepted,
        "obj_euc": obj_euc,
        "obj_final": obj_final,
        "gain_rel": gain_abs / denom,
        "icd_flips": icd_flips,
    }
    return t_out, alpha_cur, info
