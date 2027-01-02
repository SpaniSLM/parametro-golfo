# SPDX-License-Identifier: Apache-2.0
"""NorMuon V4 (maarcoscuesta18), from Apache-2.0 Pícaro (ArthurOstapenko)
via Golfo MoE and MorfMoRE (FranciscoAndreo). Independent layer-wise NS3.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Recipe:
    max_rows: int = 1_950_000
    batch: int = 100
    micro: int = 5
    lr_muon: float = .016
    wd_muon: float = .02
    lr_tokens: float = .008
    lr_head: float = .0016
    lr_memory: float = .007
    lr_mos: float = .003
    lr_router: float = .0008
    lr_lang: float = .001
    lr_scalars: float = .006
    lr_other: float = .003
    wd_other: float = .01
    ns_iters: int = 5
    expert_ns_iters: int = 3
    lr_floor: float = .005
    unique_rows: int | None = None
    weighting: str = "legacy"
    repeat_expert_mask: tuple[float, ...] = (0.,)
    repeat_table_mask_scale: float = 0.
    fresh_continuation: bool = False

    @property
    def total_rows(self):
        return self.steps * self.batch

    @property
    def prefix_rows(self):
        return self.total_rows if self.unique_rows is None or self.fresh_continuation else self.unique_rows

    @property
    def steps(self):
        if min(self.max_rows, self.batch, self.micro) <= 0 or self.max_rows % self.batch or self.batch % self.micro:
            raise ValueError("Non-integral steps or microbatches")
        return self.max_rows // self.batch

    @property
    def ema_rate(self):
        return 1 - (1 - .002) ** (19500 / self.steps)

    @property
    def warmup_steps(self):
        return max(1, round(.02 * self.steps))


def cooldown(done, total):
    return min(1., max(0., (done / total - .6) / .4))


def lr_scale(i, r):
    if i < r.warmup_steps:
        return (i+1) / r.warmup_steps
    return r.lr_floor + (1 - r.lr_floor) * (1 - math.sqrt(cooldown(i+1, r.steps)))


def router_gamma(done, total):
    return .004 * min(1., max(0., (.90 - done / total) / .15))


def partition(model, r):
    muon, adam = {}, {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith((".expert_up", ".expert_down")):
            role = name.split(".")[-1]
        elif name.endswith((".qkv.weight", ".out_proj.weight", ".shared_up.weight", ".shared_down.weight")):
            role = name.split(".")[-2]
        else:
            if name == "tokens.weight":
                key = (r.lr_tokens, 0.)
            elif name == "head.weight":
                key = (r.lr_head, 0.)
            elif name.startswith(("morph_emb.", "tables.")):
                key = (r.lr_memory, 0.)
            elif name == "mos_base.weight":
                key = (r.lr_mos, 0.)
            elif name.endswith(".router.weight") or name == "lang.router":
                key = (r.lr_router, 0.)
            elif name in ("lang.pred.weight", "lang.prior"):
                key = (r.lr_lang, 0.)
            elif (p.ndim < 2 or name == "skips" or "gate" in name or name.startswith("copy_out.")
                  or ".canon_" in name or name.endswith((".coeff", ".conv.weight", ".k_conv.weight"))):
                key = (r.lr_scalars, 0.)
            else:
                key = (r.lr_other, r.wd_other)
            adam.setdefault(key, []).append(p)
            continue
        muon.setdefault((role, *p.shape[-2:]), []).append(p)
    return muon, adam


def split_sizes(role, m, n):
    if role == "qkv":
        return (m // 2, m // 4, m // 4)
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
            betas=(0.9, 0.96),
            eps=1e-8, fused=next(model.parameters()).is_cuda,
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
            if key[0].startswith("expert"):
                for p, b, v in zip(params, buf.split(48), var.split(48), strict=True):
                    self._update(key, [p], b, v, lr, beta)
            else:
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
