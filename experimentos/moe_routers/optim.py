"""Optimizador NorMuon 2D/3D (con Cautious Weight Decay) + AdamW para routers/embeddings/1D.

Regla clave validada en la comunidad (PR #187/#236):
- NorMuon sobre matrices 2D de atención/FFN compartido y tensores 3D de expertos [E, d_in, d_out].
- AdamW estándar (sin momento lento AdEMAMix) sobre routers, puertas, normas y embeddings.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch


def _newton_schulz_5_impl(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Iteración Polar-Express / Newton-Schulz en BF16 para matrices 2D o lotes 3D [E, M, N]."""
    assert G.ndim in (2, 3)
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = False
    if X.shape[-2] > X.shape[-1]:
        X = X.transpose(-2, -1)
        transposed = True
    # Normalizar por norma Frobenius por matriz
    norm = X.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7)
    X = X / norm
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X


_newton_schulz_5 = _newton_schulz_5_impl


class NorMuon(torch.optim.Optimizer):
    """NorMuon para pesos 2D (NS=5) y bancos de expertos 3D (NS=3) con Cautious Weight Decay."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.015,
        momentum: float = 0.95,
        beta2: float = 0.95,
        weight_decay: float = 0.02,
        ns_steps_2d: int = 5,
        ns_steps_3d: int = 3,
        nesterov: bool = True,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta2=beta2,
            weight_decay=weight_decay,
            ns_steps_2d=ns_steps_2d,
            ns_steps_3d=ns_steps_3d,
            nesterov=nesterov,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            beta2 = group["beta2"]
            wd = group["weight_decay"]
            nesterov = group["nesterov"]
            ns2 = group["ns_steps_2d"]
            ns3 = group["ns_steps_3d"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["buf"] = torch.zeros_like(p)
                    # NorMuon: segundo momento por fila (reduce última dim)
                    state["v"] = torch.zeros((*p.shape[:-1], 1), device=p.device, dtype=torch.float32)

                buf = state["buf"]
                buf.mul_(mu).add_(g)
                upd = g.add(buf, alpha=mu) if nesterov else buf

                steps = ns3 if p.ndim == 3 else ns2
                orth = _newton_schulz_5(upd, steps=steps).float()

                # Normalización de varianza por filas (NorMuon) preservando escala Frobenius
                v = state["v"]
                row_mean_sq = orth.pow(2).mean(dim=-1, keepdim=True)
                v.mul_(beta2).add_(row_mean_sq, alpha=1.0 - beta2)
                norm_before = orth.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7)
                orth = orth / torch.sqrt(v + 1e-8)
                norm_after = orth.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7)
                orth = orth * (norm_before / norm_after)

                # Escalado espectral sqrt(max(1, rows / cols))
                rows, cols = p.shape[-2], p.shape[-1]
                scale = math.sqrt(max(1.0, rows / float(cols)))
                step_tensor = orth * scale

                # Cautious Weight Decay: solo decae donde signo(step) == signo(peso)
                if wd > 0.0:
                    mask = (step_tensor * p.float() >= 0.0).to(p.dtype)
                    p.mul_(1.0 - lr * wd * mask)

                p.add_(step_tensor.to(p.dtype), alpha=-lr)

        return loss


class CombinedOptimizer:
    """Envuelve NorMuon (2D/3D) + AdamW (embeddings/routers/1D) con interfaz estándar."""

    def __init__(self, muon: NorMuon, adamw: torch.optim.AdamW):
        self.muon = muon
        self.adamw = adamw
        self.param_groups = list(muon.param_groups) + list(adamw.param_groups)
        self.base_lrs = [g["lr"] for g in self.param_groups]

    def set_lr_scale(self, scale: float) -> None:
        for g, base_lr in zip(self.param_groups, self.base_lrs):
            g["lr"] = base_lr * scale

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.muon.step()
        self.adamw.step()

    def state_dict(self) -> dict:
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, sd: dict) -> None:
        self.muon.load_state_dict(sd["muon"])
        self.adamw.load_state_dict(sd["adamw"])


def build_optimizers(
    model: torch.nn.Module,
    muon_lr: float = 0.015,
    emb_lr: float = 0.003,
    router_lr: float = 0.0015,
    muon_wd: float = 0.02,
    emb_wd: float = 0.01,
) -> CombinedOptimizer:
    muon_params = []
    emb_params = []
    router_params = []
    other_1d_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_router = any(tok in name for tok in ("router", "r1_", "r2_", "r4_", "r5_", "r7_", "r8_", "r9_"))
        is_emb = name.startswith(("embed_tokens", "lm_head"))
        if is_emb:
            emb_params.append(p)
        elif is_router:
            router_params.append(p)
        elif p.ndim in (2, 3):
            muon_params.append(p)
        else:
            other_1d_params.append(p)

    muon = NorMuon(muon_params, lr=muon_lr, weight_decay=muon_wd)
    adam_groups = [
        {"params": emb_params, "lr": emb_lr, "weight_decay": emb_wd},
        {"params": router_params, "lr": router_lr, "weight_decay": 0.0},
        {"params": other_1d_params, "lr": router_lr, "weight_decay": 0.0},
    ]
    use_fused = torch.cuda.is_available()
    adamw = torch.optim.AdamW(adam_groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
    return CombinedOptimizer(muon, adamw)
