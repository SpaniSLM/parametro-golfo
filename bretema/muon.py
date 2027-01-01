"""Agrupa matrices de la misma forma en Muon sin mezclar sus normas o momentos.

Algoritmo de Keller Jordan y colaboradores (https://github.com/KellerJordan/Muon).
Se usan los hiperparámetros y el formato de estado de torch.optim.Muon.
"""
import math
from collections import defaultdict

import torch


class BatchedMuon(torch.optim.Muon):
    """Configuración de Brétema con Nesterov y escalado original por matriz."""

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("No se usan cierres en este entrenamiento")
        for group in self.param_groups:
            if not group["nesterov"] or group["adjust_lr_fn"] not in (None, "original"):
                raise ValueError("Configuración de Muon incompatible")
            by_shape = defaultdict(list)
            for p in group["params"]:
                if p.grad is not None:
                    by_shape[p.shape].append(p)
            for (rows, cols), matrices in by_shape.items():
                # Acotar los temporales aun con cientos de expertos.
                size = max(1, min(128, 16_777_216 // (rows * cols)))
                for i in range(0, len(matrices), size):
                    self._batch(matrices[i:i+size], group, rows, cols)

    def _batch(self, params, group, rows, cols):
        moments = []
        for p in params:
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p)
            moments.append(state["momentum_buffer"])
        beta, lr = group["momentum"], group["lr"]
        grads = [p.grad for p in params]
        torch._foreach_lerp_(moments, grads, 1-beta)
        z = torch.stack(torch._foreach_lerp(grads, moments, beta)).bfloat16()
        if rows > cols:
            z = z.mT
        z.div_(torch.linalg.vector_norm(z, dim=(-2, -1), keepdim=True).clamp_min_(group["eps"]))
        a, b, c = group["ns_coefficients"]
        for _ in range(group["ns_steps"]):
            gram = torch.bmm(z, z.mT)
            poly = torch.baddbmm(gram, gram, gram, alpha=c, beta=b)
            z = torch.baddbmm(z, poly, z, beta=a)
        if rows > cols:
            z = z.mT
        torch._foreach_mul_(params, 1-lr*group["weight_decay"])
        torch._foreach_add_(params, z.float().unbind(), alpha=-lr*math.sqrt(max(1, rows/cols)))
