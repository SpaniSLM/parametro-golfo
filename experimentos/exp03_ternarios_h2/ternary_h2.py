"""Capas lineales ternarias H2: STE (AbsMean/AltMin), ProxQuant, ADMM y ADMM + Curvatura (Babai/ICD)."""
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from projections import (
    prepare_curvature_factors,
    project_absmean,
    project_altmin,
    project_babai_icd,
)


def homotopy_schedule(
    progress: float,
    start: float,
    end: float,
    v_min: float,
    v_max: float,
    kind: str = "cosine",
) -> float:
    """Calendario suave para τ_t (ProxQuant) o ρ_t (ADMM)."""
    if progress < start:
        return 0.0
    if end <= start or progress >= end:
        return float(v_max)
    u = min(max((progress - start) / (end - start), 0.0), 1.0)
    if kind == "linear":
        s = u
    elif kind == "cosine":
        s = 0.5 * (1.0 - math.cos(math.pi * u))
    elif kind == "quad":
        s = u * u
    elif kind == "exp":
        if v_min <= 0.0:
            s = u * u
        else:
            return float(v_min * ((v_max / v_min) ** u))
    else:
        raise ValueError(f"Calendario desconocido: {kind}")
    return float(v_min + (v_max - v_min) * s)


class TernaryH2Linear(nn.Module):
    """Capa lineal ternaria con soporte unificado para L0 (STE), L1 (ProxQuant), L2 (ADMM) y L3 (Curvatura).

    `forward` solo usa tensores/buffers + un modo booleano estático por fase para máxima compatibilidad
    con `torch.compile` (0 graph breaks). Toda la lógica proximal, dual y de curvatura vive fuera del grafo.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        splits: tuple[int, ...] | None = None,
        split_names: tuple[str, ...] | None = None,
        use_dual: bool = False,
        use_discrete_forward: bool = True,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.splits = tuple(splits) if splits is not None else (out_features,)
        if sum(self.splits) != out_features:
            raise ValueError(f"sum(splits)={sum(self.splits)} != out_features={out_features}")
        self.split_names = tuple(split_names) if split_names is not None else tuple(
            f"s{i}" for i in range(len(self.splits))
        )
        if len(self.split_names) != len(self.splits):
            raise ValueError("split_names debe tener la misma longitud que splits")
        self.use_dual = bool(use_dual)
        self.eps = float(eps)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # Estado discreto Z = diag_split(alpha_cur) * q_cur
        self.register_buffer("q_cur", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("alpha_cur", torch.ones(len(self.splits), dtype=torch.float32))
        self.register_buffer("_split_sizes", torch.tensor(self.splits, dtype=torch.long), persistent=False)
        # Flag en tensor escalar para cambiar entre forward continuo W y forward discreto Z sin recompilar torch.compile
        self.register_buffer(
            "discrete_fwd_flag",
            torch.tensor(1.0 if use_discrete_forward else 0.0, dtype=torch.float32),
            persistent=True,
        )

        # Variable dual escalada U para ADMM (FP32 para preservar incrementos pequeños sin pérdida de precisión)
        if self.use_dual:
            self.register_buffer("u_dual", torch.zeros(out_features, in_features, dtype=torch.float32))
        else:
            self.register_buffer("u_dual", None, persistent=False)

        # Cache opcional de EMA de curvatura H_ema (se asigna bajo demanda solo en L3 con EMA > 0)
        self._h_ema: torch.Tensor | None = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, 0.0, 0.02)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _split_ranges(self) -> list[tuple[int, int, int, str]]:
        ranges = []
        offset = 0
        for idx, (sz, name) in enumerate(zip(self.splits, self.split_names)):
            ranges.append((idx, offset, offset + sz, name))
            offset += sz
        return ranges

    @torch.no_grad()
    def set_discrete_forward(self, enabled: bool) -> None:
        self.discrete_fwd_flag.fill_(1.0 if enabled else 0.0)

    def quantized_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Devuelve Z = α·T con exactamente <= 3 valores únicos por proyección."""
        target_dtype = dtype or self.weight.dtype
        if len(self.splits) == 1:
            return self.q_cur.to(target_dtype) * self.alpha_cur[0].to(target_dtype)
        scales = torch.repeat_interleave(self.alpha_cur, self._split_sizes).unsqueeze(1).to(target_dtype)
        return self.q_cur.to(target_dtype) * scales

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Combinación sin ramas Python: flag=1 -> STE(Z), flag=0 -> W continuo exacto (sin sesgo STE)
        w_q = self.quantized_weight(self.weight.dtype)
        flag = self.discrete_fwd_flag.to(self.weight.dtype)
        w_eff = self.weight + flag * (w_q - self.weight).detach()
        return F.linear(x, w_eff, self.bias)

    @torch.no_grad()
    def init_ternary_state(self, projector: str = "altmin", altmin_iters: int = 3) -> None:
        w = self.weight.detach().float()
        for idx, start, end, _ in self._split_ranges():
            ws = w[start:end]
            if projector == "absmean":
                q, a = project_absmean(ws, eps=self.eps)
            else:
                q, a = project_altmin(ws, n_iters=altmin_iters, eps=self.eps)
            self.alpha_cur[idx] = a
            self.q_cur[start:end].copy_(q)
        if self.u_dual is not None:
            self.u_dual.zero_()
        self._h_ema = None

    @torch.no_grad()
    def sync_euclidean(
        self,
        projector: str = "altmin",
        altmin_iters: int = 3,
        use_dual_shift: bool = False,
        record_flips: bool = True,
    ) -> dict[str, tuple[int, torch.Tensor, torch.Tensor]]:
        """Proyecta W (o W + U en ADMM) sobre T_ℓ con AbsMean o AltMin exacto."""
        w = self.weight.detach().float()
        v_full = w + self.u_dual if (use_dual_shift and self.u_dual is not None) else w
        stats: dict[str, tuple[int, torch.Tensor, torch.Tensor]] = {}
        for idx, start, end, name in self._split_ranges():
            vs = v_full[start:end]
            q_old = self.q_cur[start:end]
            z_old = q_old.float() * self.alpha_cur[idx]

            if projector == "absmean":
                q_new, a_new = project_absmean(vs, eps=self.eps)
            else:
                q_new, a_new = project_altmin(vs, n_iters=altmin_iters, eps=self.eps, alpha_init=self.alpha_cur[idx])

            if record_flips:
                flips = (q_new != q_old).sum()
                z_new = q_new.float() * a_new
                dz_sq = (z_new - z_old).pow(2).sum()
                stats[name] = (vs.numel(), flips, dz_sq)

            self.alpha_cur[idx] = a_new
            self.q_cur[start:end].copy_(q_new)
        return stats

    @torch.no_grad()
    def apply_proxquant(self, tau: float, projector: str = "altmin", altmin_iters: int = 3) -> dict[str, tuple[int, torch.Tensor, torch.Tensor]]:
        """Paso ProxQuant exacto: calcula Z = Π_T(W̃) y contrae W ← (1 - τ)W̃ + τ Z."""
        stats = self.sync_euclidean(projector=projector, altmin_iters=altmin_iters, use_dual_shift=False, record_flips=True)
        if tau > 0.0:
            z = self.quantized_weight(self.weight.dtype)
            self.weight.data.mul_(1.0 - tau).add_(z, alpha=tau)
        return stats

    @torch.no_grad()
    def apply_admm_anchor(self, gamma: float) -> None:
        """Paso proximal implícito desacoplado hacia el ancla (Z - U): W ← (W + γ(Z - U)) / (1 + γ).

        Estable incondicionalmente para cualquier γ = η·ρ ≥ 0 y no interfiere con `clip_grad_norm_`.
        """
        if gamma <= 0.0:
            return
        z = self.quantized_weight(torch.float32)
        anchor = z - self.u_dual if self.u_dual is not None else z
        inv = 1.0 / (1.0 + gamma)
        w_new = (self.weight.data.float() + gamma * anchor) * inv
        self.weight.data.copy_(w_new.to(self.weight.dtype))

    @torch.no_grad()
    def update_dual(
        self,
        beta_u: float = 1.0,
        rho_ratio: float = 1.0,
        u_clip_mult: float = 1.5,
    ) -> None:
        """Actualiza U ← (ρ_t / ρ_{t+1}) · (U + β_u · (W - Z)) con cota suave opcional."""
        if self.u_dual is None:
            return
        z = self.quantized_weight(torch.float32)
        res = self.weight.detach().float() - z
        self.u_dual.add_(res, alpha=beta_u)
        if rho_ratio != 1.0:
            self.u_dual.mul_(rho_ratio)
        if u_clip_mult > 0.0:
            for idx, start, end, _ in self._split_ranges():
                lim = float(self.alpha_cur[idx].item()) * u_clip_mult
                if lim > 0.0:
                    self.u_dual[start:end].clamp_(-lim, lim)

    @torch.no_grad()
    def sync_curvature(
        self,
        h_batch: torch.Tensor,
        mu: float = 0.5,
        hessian_ema: float = 0.7,
        block_size: int = 128,
        icd_sweeps: int = 0,
        act_order: bool = True,
        altmin_iters: int = 2,
    ) -> tuple[dict[str, tuple[int, torch.Tensor, torch.Tensor]], list[dict]]:
        """Proyección discreta informada por curvatura (Babai bloqueado + ICD + Hessian-AltMin)."""
        hf = h_batch.float()
        n = hf.shape[0]
        mean_diag = (torch.trace(hf) / max(n, 1)).clamp(min=self.eps)
        h_norm = hf / mean_diag

        if hessian_ema > 0.0:
            if self._h_ema is None or self._h_ema.shape != h_norm.shape:
                self._h_ema = h_norm.clone()
            else:
                self._h_ema.mul_(hessian_ema).add_(h_norm, alpha=1.0 - hessian_ema)
            h_use = self._h_ema
        else:
            h_use = h_norm

        factors = prepare_curvature_factors(h_use, mu=mu, act_order=act_order)
        w = self.weight.detach().float()
        stats: dict[str, tuple[int, torch.Tensor, torch.Tensor]] = {}
        curv_infos: list[dict] = []

        for idx, start, end, name in self._split_ranges():
            ws = w[start:end]
            us = self.u_dual[start:end] if self.u_dual is not None else None
            q_old = self.q_cur[start:end]
            z_old = q_old.float() * self.alpha_cur[idx]

            q_new, a_new, info = project_babai_icd(
                ws,
                us,
                factors=factors,
                block_size=block_size,
                icd_sweeps=icd_sweeps,
                altmin_iters=altmin_iters,
                eps=self.eps,
            )
            flips = (q_new != q_old).sum()
            z_new = q_new.float() * a_new
            dz_sq = (z_new - z_old).pow(2).sum()
            stats[name] = (ws.numel(), flips, dz_sq)
            info["split"] = name
            curv_infos.append(info)

            self.alpha_cur[idx] = a_new
            self.q_cur[start:end].copy_(q_new)

        return stats, curv_infos

    @torch.no_grad()
    def collect_diagnostics(self) -> list[dict]:
        w = self.weight.detach().float()
        out = []
        for idx, start, end, name in self._split_ranges():
            ws = w[start:end]
            a = self.alpha_cur[idx].float().clamp(min=self.eps)
            q = self.q_cur[start:end]
            z = q.float() * a
            w_norm = ws.norm().clamp(min=1e-8)
            primal_rel = float(((ws - z).norm() / w_norm).item())
            u_rel = float((self.u_dual[start:end].norm() / w_norm).item()) if self.u_dual is not None else 0.0
            out.append({
                "split": name,
                "n": ws.numel(),
                "alpha": round(float(a.item()), 6),
                "p_0": float((q == 0).float().mean().item()),
                "r_primal": primal_rel,
                "u_rel": u_rel,
            })
        return out


class H2Diagnostics:
    """Telemetría compacta de consenso primal/dual, tasa de flips, esparsidad y ganancia de curvatura."""

    def __init__(self, modules: Iterable[tuple[str, TernaryH2Linear]]):
        self.modules = list(modules)
        self.reset_window()

    def reset_window(self) -> None:
        self._steps = 0
        self._flips = 0.0
        self._n_flips = 0
        self._dz_sq_sum = 0.0
        self._curv_calls = 0
        self._curv_accepted = 0
        self._curv_gain_sum = 0.0
        self._curv_icd_flips = 0

    @torch.no_grad()
    def record_step(self, step_stats: dict[str, tuple[int, torch.Tensor, torch.Tensor]]) -> None:
        for _, (n, flips, dz_sq) in step_stats.items():
            self._n_flips += n
            self._flips += float(flips.item())
            self._dz_sq_sum += float(dz_sq.item())

    def record_curvature(self, curv_infos: list[dict]) -> None:
        for info in curv_infos:
            self._curv_calls += 1
            if info.get("accepted", False):
                self._curv_accepted += 1
            self._curv_gain_sum += float(info.get("gain_rel", 0.0))
            self._curv_icd_flips += int(info.get("icd_flips", 0))

    def step_done(self) -> None:
        self._steps += 1

    @torch.no_grad()
    def summarize_window(self, step: int, tokens: int, tau: float, rho: float, discrete_fwd: bool) -> dict:
        total_n = 0
        p0_sum = 0.0
        primal_sum = 0.0
        u_rel_sum = 0.0
        w_sq_sum = 0.0
        by_proj: dict[str, dict] = {}

        for _, mod in self.modules:
            w_sq_sum += float(mod.weight.detach().float().pow(2).sum().item())
            for d in mod.collect_diagnostics():
                n = d["n"]
                total_n += n
                p0_sum += d["p_0"] * n
                primal_sum += d["r_primal"] * n
                u_rel_sum += d["u_rel"] * n
                pa = by_proj.setdefault(d["split"], {"n": 0, "p0": 0.0, "primal": 0.0, "alpha": 0.0, "cnt": 0})
                pa["n"] += n
                pa["p0"] += d["p_0"] * n
                pa["primal"] += d["r_primal"] * n
                pa["alpha"] += d["alpha"]
                pa["cnt"] += 1

        denom = max(total_n, 1)
        steps = max(self._steps, 1)
        r_flip = self._flips / max(self._n_flips, 1)
        # Residuo dual relativo s^{(k)} = ||Z^{(k)} - Z^{(k-1)}||_F / ||W||_F (media por paso)
        r_dual = math.sqrt(self._dz_sq_sum / steps) / math.sqrt(max(w_sq_sum, 1e-12))

        summary = {
            "paso": step,
            "tokens": tokens,
            "discrete_fwd": discrete_fwd,
            "tau": round(tau, 6),
            "rho": round(rho, 4),
            "r_flip": round(r_flip, 6),
            "r_primal": round(primal_sum / denom, 5),
            "r_dual": round(r_dual, 5),
            "u_rel": round(u_rel_sum / denom, 5),
            "p_0": round(p0_sum / denom, 4),
            "curv_calls": self._curv_calls,
            "curv_accept_rate": round(self._curv_accepted / max(self._curv_calls, 1), 4) if self._curv_calls else 0.0,
            "curv_gain_pct": round(100.0 * self._curv_gain_sum / max(self._curv_calls, 1), 3) if self._curv_calls else 0.0,
            "curv_icd_flips": self._curv_icd_flips,
            "por_proyeccion": {
                k: {
                    "p_0": round(v["p0"] / max(v["n"], 1), 4),
                    "r_primal": round(v["primal"] / max(v["n"], 1), 5),
                    "alpha_mean": round(v["alpha"] / max(v["cnt"], 1), 6),
                }
                for k, v in sorted(by_proj.items())
            },
        }
        self.reset_window()
        return summary
