"""Muon for block matrices, AdamW for embeddings and normalization gains."""

import math
from collections import defaultdict

import torch


NS_STEPS = 5


class Muon(torch.optim.Optimizer):
    """Single-device Muon, batched by matrix shape.

    Newton–Schulz coefficients and aspect-ratio scaling follow the original
    Muon algorithm (Keller Jordan et al., https://github.com/KellerJordan/Muon).
    """

    def __init__(self, parameters, lr=0.014):
        by_shape = defaultdict(list)
        for param in parameters:
            by_shape[tuple(param.shape)].append(param)
        groups = [dict(params=params) for params in by_shape.values()]
        super().__init__(groups, dict(lr=lr, momentum=0.95, weight_decay=0.02))

    def flops_per_step(self):
        cost = 0
        for group in self.param_groups:
            params = group["params"]
            a, b = sorted(params[0].shape)
            cost += len(params) * 2 * NS_STEPS * a * a * (2 * b + a)
        return cost

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            params = group["params"]
            rows, cols = params[0].shape
            lr, momentum = group["lr"], group["momentum"]
            buffer = self.state[params[0]]
            gradient = torch.stack([p.grad for p in params])
            if "velocity" not in buffer:
                # Anchor the optimizer state to one parameter without a batch
                # copy on every step. Groups and order are stable on resume.
                buffer["velocity"] = torch.zeros_like(gradient)
            velocity = buffer["velocity"]
            velocity.lerp_(gradient, 1 - momentum)
            update = gradient.lerp_(velocity, momentum)
            if rows > cols:
                update = update.mT
            update = update / (update.norm(dim=(-2, -1), keepdim=True) + 1e-7)
            if update.is_cuda:
                update = update.to(torch.bfloat16)
            for _ in range(NS_STEPS):
                gram = update @ update.mT
                polynomial = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
                update = torch.baddbmm(update, polynomial, update, beta=3.4445)
            if rows > cols:
                update = update.mT
            alpha = -lr * max(1.0, math.sqrt(rows / cols))
            for param, direction in zip(params, update.unbind(), strict=True):
                param.mul_(1 - lr * group["weight_decay"]).add_(direction, alpha=alpha)


def build_optimizers(model, recipe, fused):
    matrices, embedding, scales = [], [], []
    for name, parameter in model.named_parameters():
        if parameter.ndim < 2:
            scales.append(parameter)
        elif name == "model.embed_tokens.weight":
            embedding.append(parameter)
        else:
            matrices.append(parameter)
    if recipe == "muon":
        groups = [
            dict(params=embedding, lr=0.0025, weight_decay=0.1),
            dict(params=scales, lr=0.008, weight_decay=0.0),
        ]
        return [
            torch.optim.AdamW(groups, betas=(0.9, 0.96), fused=fused),
            Muon(matrices),
        ]
    groups = [
        dict(params=matrices + embedding, lr=6e-4 if recipe == "baseline" else 0.0015, weight_decay=0.1),
        dict(params=scales, lr=6e-4 if recipe == "baseline" else 0.0015, weight_decay=0.0),
    ]
    return [torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=fused)]


def lr_scale(step, total, recipe):
    warmup = max(round(total * 0.02), 1)
    if step < warmup:
        return (step + 1) / warmup
    progress = step / max(total - 1, 1)
    if recipe == "muon":
        return min(1.0, 0.03 + 0.97 * (1 - progress) / 0.45)
    progress = (step - warmup) / max(total - warmup - 1, 1)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))
