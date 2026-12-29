"""Muon y NorMuon para matrices ocultas, con AdamW para el resto del GPT."""
import math

import torch


def orthogonalize(update, steps):
    """Newton–Schulz quíntico de Muon. Calcula el Gram de menor tamaño."""
    tall = update.size(0) > update.size(1)
    x = update.T if tall else update
    if x.is_cuda and torch.cuda.is_bf16_supported(including_emulation=False):
        x = x.bfloat16()
    x = x / x.norm().clamp_min(1e-7)
    for _ in range(steps):
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        x = torch.addmm(x, poly, x, beta=3.4445)
    return (x.T if tall else x).to(update.dtype)


def normalize_rows(update, variance, beta2):
    """NorMuon (Li et al., arXiv:2510.05491), en la orientación original."""
    norm = update.norm()
    variance.lerp_(update.square().mean(dim=1, keepdim=True), 1 - beta2)
    update.div_(variance.sqrt().add_(1e-10))
    update.mul_(norm / update.norm().clamp_min(1e-10))


class MatrixMuon(torch.optim.Optimizer):
    """Misma escala RMS de Moonlight para ambas variantes (arXiv:2502.16982)."""

    def __init__(self, params, *, lr, weight_decay, momentum, ns_steps, beta2=None):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                                     ns_steps=ns_steps, beta2=beta2))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum"] = torch.zeros_like(p)
                    if group["beta2"] is not None:
                        state["variance"] = p.new_zeros((p.size(0), 1))
                buf = state["momentum"]
                buf.lerp_(p.grad, 1 - momentum)
                update = orthogonalize(p.grad.lerp(buf, momentum), group["ns_steps"])
                if group["beta2"] is not None:
                    normalize_rows(update, state["variance"], group["beta2"])
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(update, alpha=-lr * 0.2 * math.sqrt(max(p.shape)))


def build_optimizers(net, *, lr, betas, weight_decay, matrix=None):
    """La salida comparte emb.weight. AdamW la actualiza una sola vez."""
    opts = {}
    if matrix:
        hidden = [p for p in net.blocks.parameters() if p.ndim == 2]
        opts["matrix"] = MatrixMuon(hidden, weight_decay=weight_decay, **matrix)
        decay = [net.emb.weight]
    else:
        decay = [p for p in net.parameters() if p.ndim >= 2]
    rest = [p for p in net.parameters() if p.ndim < 2]
    opts["adamw"] = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": rest, "weight_decay": 0.0}],
        lr=lr, betas=betas, fused=net.emb.weight.is_cuda)
    return opts
