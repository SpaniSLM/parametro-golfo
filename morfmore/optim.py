# SPDX-License-Identifier: Apache-2.0
"""NorMuon V4 (@maarcoscuesta18, PR #67), adapted from ArthurOstapenko's
Apache-2.0 Pícaro. Golfo MoE adaptation for MorfMoRE. Each pool enters one batched NS update.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Recipe:
    max_rows: int = 500_000
    batch: int = 50
    micro: int = 10
    lr_muon: float = 0.012
    lr_tokens: float = 0.003
    ema_rate: float = 0.005
    ns_iters: int = 5
    expert_ns_iters: int = 5
    schedule: str = "wsd"
    cooldown: float = 0.25
    decay_shape: str = "1-sqrt"
    warmup_frac: float = 0.02
    lr_floor: float = 0.03
    wd_muon: float = 0.02
    lr_head: float = 0.0014
    lr_memory: float = 0.006
    lr_router: float = 0.0006
    lr_scalars: float = 0.008
    lr_other: float = 0.0014
    wd_tokens: float = 0.05
    wd_head: float = 0.1
    wd_memory: float = 0.08
    wd_other: float = 0.1
    warmup_steps: int = 0
    router_gamma_init: float = 0.001
    router_gamma_start: float = 0.70
    router_gamma_end: float = 0.80
    weighting: str = "uniform"

    @property
    def steps(self):
        if self.max_rows % self.batch or self.batch % self.micro:
            raise ValueError("Non-integral steps or microbatches")
        return self.max_rows // self.batch


def lr_scale(i, r):
    warm = r.warmup_steps or max(1, round(r.steps * r.warmup_frac))
    if i < warm:
        return (i + 1) / warm
    if r.schedule == "cosine":
        u = (i - warm) / max(1, r.steps - 1 - warm)
        shape = "cosine"
    elif r.schedule == "wsd":
        u = max(0.0, 1 - (1 - i / (r.steps - 1)) / r.cooldown)
        shape = r.decay_shape
    else:
        raise ValueError(r.schedule)
    decay = {"cosine": (1 + math.cos(math.pi * u)) / 2, "linear": 1 - u, "1-sqrt": 1 - math.sqrt(u)}[shape]
    return r.lr_floor + (1 - r.lr_floor) * decay


def router_gamma(done, total, r=Recipe()):
    if (r.router_gamma_start, r.router_gamma_end) == (0.7, 0.8):
        fraction = (8 * total - 10 * done) / total  # Preserve Wave-1 rounding.
    else:
        fraction = (r.router_gamma_end - done / total) / (r.router_gamma_end - r.router_gamma_start)
    return r.router_gamma_init * max(0, min(1, fraction))


def partition(model, r):
    muon, adam = {}, {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith((".w_up", ".w_down")):
            role = "expert_up" if name.endswith(".w_up") else "expert_down"
        elif name.endswith((".qkv.weight", ".proj.weight", ".up.weight", ".down.weight")):
            role = name.split(".")[-2]
        else:
            if name == "tokens.weight":
                key = (r.lr_tokens, r.wd_tokens)
            elif name == "head.weight":
                key = (r.lr_head, r.wd_head)
            elif name == "mos_base.weight" and r.wd_memory == 0:
                key = (r.lr_other, 0.0)
            elif name.startswith(("morph_emb.", "mos_base.", "tn.")):
                key = (r.lr_memory, r.wd_memory)
            elif name.endswith((".router.weight", ".depth_input")):
                key = (r.lr_router, 0.0)
            elif name.startswith("mos_gate.") and r.wd_memory == 0:
                key = (r.lr_head, 0.0)
            elif name.startswith("abstain.") and p.ndim != 2 and r.wd_memory == 0:
                key = (r.lr_other, 0.0)
            elif p.ndim != 2 or ".canon_" in name or name == "distance_bias":
                key = (r.lr_scalars, 0.0)
            else:
                key = (r.lr_other, r.wd_other)
            adam.setdefault(key, []).append(p)
            continue
        muon.setdefault((role, *p.shape[-2:]), []).append(p)
    return muon, adam


def split_sizes(role, m, n):
    if role == "qkv":
        kv = (m - n) // 2
        return (n // 2, n // 2, kv, kv)
    return (m,)


def ns_cost(muon, r):
    total = 0
    for (role, m, n), params in muon.items():
        count = sum(p.numel() // (m * n) for p in params)
        iters = r.expert_ns_iters if role.startswith("expert") else r.ns_iters
        for rows in split_sizes(role, m, n):
            a, b = sorted((rows, n))
            total += count * iters * 2 * a * a * (2 * b + a)
    return total


def orthogonalize(mat, iters=5):
    """One batch dimension, independent Frobenius norms, fixed-point final step."""
    x = mat / (mat.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if x.is_cuda:
        x = x.bfloat16()
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    for i in range(iters):
        a, b, c = (1.875, -1.25, 0.375) if i == iters - 1 else (3.4445, -4.775, 2.0315)
        gram = torch.bmm(x, x.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a)
    return (x.mT if transpose else x).to(mat.dtype)


def matrix_norm(x):
    return x.norm(dim=(-2, -1), keepdim=True)


class Optimizer:
    def __init__(self, model, recipe):
        self.recipe = recipe
        self.groups, buckets = partition(model, recipe)
        self.adam = torch.optim.AdamW(
            [
                {"params": params, "lr": lr, "peak": lr, "weight_decay": wd}
                for (lr, wd), params in buckets.items()
            ],
            betas=(0.9, 0.96 ** (recipe.batch / 100)),
            fused=next(model.parameters()).is_cuda,
        )
        self.buffers, self.variance = [], []
        for (role, m, n), params in self.groups.items():
            count = sum(p.numel() for p in params) // (m * n)
            self.buffers.append(params[0].new_zeros(count, m, n))
            shape = (1, n) if role.endswith("up") else (m, 1)
            self.variance.append(params[0].new_zeros(count, *shape))

    def state_dict(self):
        return {"adam": self.adam.state_dict(), "momentum": self.buffers, "variance": self.variance}

    def load_state_dict(self, state):
        self.adam.load_state_dict(state["adam"])
        for dst, src in ((self.buffers, state["momentum"]), (self.variance, state["variance"])):
            for buf, data in zip(dst, src, strict=True):
                if buf.shape != data.shape:
                    raise ValueError("Incompatible NorMuon state")
                buf.copy_(data)

    @torch.no_grad()
    def step(self, i):
        scale = lr_scale(i, self.recipe)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale
        self.adam.step()
        lr = self.recipe.lr_muon * scale
        beta = min(0.95, 0.85 + i / 1000)
        for (key, params), buf, var in zip(self.groups.items(), self.buffers, self.variance, strict=True):
            self._update(key, params, buf, var, lr, beta)
        return lr

    def _update(self, key, params, buf, var, lr, beta):
        role, m, n = key
        expert = role.startswith("expert")
        grad = torch.stack([p.grad for p in params]).view_as(buf)
        active = grad.ne(0).any((-2, -1), keepdim=True) if expert else None
        dot = (grad * buf).sum((-2, -1), keepdim=True)
        cosine = dot / (matrix_norm(grad) * matrix_norm(buf)).clamp_min(1e-30)
        mom = beta + 0.05 * cosine.clamp(-1, 0)
        buf.lerp_(grad, (1 - mom) * active if expert else 1 - mom)
        axis = -2 if role.endswith("up") else -1
        stat = grad.square().mean(axis, keepdim=True)
        var.lerp_(stat, active.float() * 0.05 if expert else 0.05)
        floor = stat.mean((-2, -1), keepdim=True) * 1e-4
        grad.lerp_(buf, mom)
        iters = self.recipe.expert_ns_iters if expert else self.recipe.ns_iters
        if role == "qkv":
            parts = grad.split(split_sizes(role, m, n), dim=-2)
            update = torch.cat([orthogonalize(part, iters) for part in parts], dim=-2)
        else:
            update = orthogonalize(grad, iters)
        del grad
        step_size = lr * max(1.0, math.sqrt(m / n))
        weights = torch.stack(params).view_as(buf)
        cap = matrix_norm(weights) * (0.02 / step_size)
        target = torch.minimum(matrix_norm(update), cap)
        update.div_(var.maximum(floor).clamp_min_(1e-30).pow_(0.25))
        update.mul_(target / matrix_norm(update).clamp_min_(1e-30))
        if expert:
            update.mul_(active)
        # Cautious weight decay only where the update points toward zero.
        weights.mul_((weights * update) > 0)
        torch._foreach_add_(
            params, weights.view(len(params), *params[0].shape).unbind(), alpha=-lr * self.recipe.wd_muon
        )
        torch._foreach_add_(params, update.view(len(params), *params[0].shape).unbind(), alpha=-step_size)
