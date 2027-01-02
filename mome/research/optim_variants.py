"""Experimental single-device MoME optimizers. The production trainer is unchanged.

    opt = NorMuonPolarExpress(model, total_steps=390, use_ademamix=True, swa_steps=12)
    # After accumulating and clipping gradients:
    opt.step()  # internal WSD, or step(factor) for an external schedule
    with opt.averaged_weights():
        ...  # export only, checkpoint live model + opt.state_dict() outside

Run python -m mome.research.optim_variants for the full-prefix audit. Use the
final post-budget horizon for both WSD and SWA. Uniform CE is unchanged.
"""

import math
from collections import defaultdict
from contextlib import contextmanager

import torch

from ..optim import MoMEOptimizer, is_memory

# Amsel et al. (arXiv:2505.16932), five-step coefficients as used in
# nanochat/muon.py (Karpathy, MIT, see ../NOTICE). Short runs take prefixes.
_POLAR = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def wsd_factor(step, steps, warmup_frac=0.02, warmdown_frac=0.40, min_lr_frac=0.0):
    """Zero-based WSD. The last decay step reaches the floor exactly."""
    if not (
        0 <= step < steps
        and 0 <= warmup_frac <= 1
        and 0 <= warmdown_frac <= 1
        and warmup_frac + warmdown_frac <= 1
        and 0 <= min_lr_frac <= 1
    ):
        raise ValueError("Invalid WSD step or fractions")
    warm = max(1, int(steps * warmup_frac)) if warmup_frac else 0
    if step < warm:
        return (step + 1) / warm
    start = max(warm, int(steps * (1 - warmdown_frac)))
    if step < start:
        return 1.0
    t = (step - start) / (steps - 1 - start) if start < steps - 1 else 1.0
    return min_lr_frac + (1 - min_lr_frac) * (1 - math.sqrt(t))


def polar_express(update, ns_iters=5):
    """Independent quintic iterations over the two trailing dimensions."""
    if ns_iters not in (3, 4, 5) or update.ndim < 2:
        raise ValueError("Expected matrices and 3, 4 or 5 iterations")
    shape = update.shape
    x = update.reshape(-1, *shape[-2:]).float()
    transposed = shape[-2] > shape[-1]
    if transposed:
        x = x.mT
    # FP32 normalization and a safety margin before reduced precision GEMMs.
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp_min_(1e-7).mul_(1.02)
    if x.is_cuda:
        x = x.bfloat16()
    for a, b, c in _POLAR[:ns_iters]:
        gram = torch.bmm(x, x.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a)
    return (x.mT if transposed else x).reshape(shape).float()


def normalize_rows_(delta, v_row, beta2=0.95):
    """Li et al. (arXiv:2510.05491). Preserve each matrix norm before CWD."""
    energy = delta.square().mean(-1, keepdim=True)
    v_row.lerp_(energy, 1 - beta2)
    inv = v_row.clamp_min(1e-10).rsqrt_()
    # The common column count cancels. Avoid a second full matrix reduction.
    before = energy.sum(-2, keepdim=True)
    after = (energy * inv.square()).sum(-2, keepdim=True)
    return delta.mul_(inv.mul_((before / after.clamp_min_(1e-30)).sqrt_()))


class AdEMAMix(torch.optim.Optimizer):
    """Pagliardini et al. (arXiv:2409.03137), dense FP32 moments and decoupled WD.

    Only fast momentum and variance are bias corrected. Optional warmup is
    linear in alpha and the slow EMA half-life. Missing gradients do not age.
    """

    def __init__(
        self,
        params,
        lr=0.005,
        betas=(0.9, 0.95),
        beta3=0.999,
        alpha=5.0,
        eps=1e-8,
        weight_decay=0.0,
        warmup_steps=0,
    ):
        super().__init__(
            params,
            {
                "lr": lr,
                "betas": betas,
                "beta3": beta3,
                "alpha": alpha,
                "eps": eps,
                "weight_decay": weight_decay,
                "warmup_steps": warmup_steps,
            },
        )
        for g in self.param_groups:
            b1, b2 = g["betas"]
            if not (
                0 < b1 <= g["beta3"] < 1
                and 0 <= b2 < 1
                and g["eps"] > 0
                and min(g["lr"], g["alpha"], g["weight_decay"], g["warmup_steps"]) >= 0
            ):
                raise ValueError("Invalid AdEMAMix settings")

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            by_age = defaultdict(list)
            for p in g["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise ValueError("AdEMAMix requires dense gradients")
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    for key in ("fast", "slow", "variance"):
                        state[key] = torch.zeros_like(p, dtype=torch.float32)
                state["step"] += 1
                by_age[state["step"]].append(p)
            for t, params in by_age.items():
                self._update(g, t, params)

    def _update(self, g, t, params):
        b1, b2 = g["betas"]
        b3 = g["beta3"]
        r = min(1.0, t / max(1, g["warmup_steps"]))
        if r < 1:
            b3 = math.exp(1 / ((1 - r) / math.log(b1) + r / math.log(b3)))
        fast, slow, var = ([self.state[p][k] for p in params] for k in ("fast", "slow", "variance"))
        grads = [p.grad.float() for p in params]
        torch._foreach_lerp_(fast, grads, 1 - b1)
        torch._foreach_lerp_(slow, grads, 1 - b3)
        torch._foreach_mul_(var, b2)
        torch._foreach_addcmul_(var, grads, grads, value=1 - b2)
        denom = torch._foreach_sqrt(var)
        torch._foreach_div_(denom, math.sqrt(1 - b2**t))
        torch._foreach_add_(denom, g["eps"])
        numerator = torch._foreach_div(fast, 1 - b1**t)
        torch._foreach_add_(numerator, slow, alpha=g["alpha"] * r)
        weights = [p.float() for p in params]
        if g["weight_decay"]:
            torch._foreach_mul_(weights, 1 - g["lr"] * g["weight_decay"])
        torch._foreach_addcdiv_(weights, numerator, denom, value=-g["lr"])
        for p, w in zip(params, weights):
            if w is not p:
                p.copy_(w)

    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict normally rounds all moments to param dtype.
        # Let it validate/map groups but move the original FP32 values ourselves.
        super().load_state_dict({**state_dict, "state": {}})
        for src, dst in zip(state_dict["param_groups"], self.param_groups):
            for idx, p in zip(src["params"], dst["params"]):
                if idx in state_dict["state"]:
                    self.state[p] = {
                        k: v.to(p.device, dtype=torch.float32, copy=True) if torch.is_tensor(v) else v
                        for k, v in state_dict["state"][idx].items()
                    }

    def flop_breakdown(self, steps):
        # Stock AdamW reserve (16) plus 8 reserved for slow momentum and mixing.
        if steps < 0:
            raise ValueError("Expected nonnegative steps")
        return {
            "ademamix_reserve": 24 * steps * sum(p.numel() for g in self.param_groups for p in g["params"])
        }

    def total_flops(self, steps):
        return sum(self.flop_breakdown(steps).values())


class NorMuonPolarExpress(MoMEOptimizer):
    """MoME optimizer with split Q/K/V, batched experts and optional Tail-SWA.

    Defaults isolate the matrix optimizer change. Set use_ademamix for dense
    non-matrix-optimizer groups, mix_memory independently for MoME tables.
    The latter retains the table beta1/beta2, epsilon and decay by default.
    """

    def __init__(
        self,
        model,
        *,
        total_steps=None,
        muon_lr=0.04,
        ns_iters=5,
        beta2=0.95,
        momentum=0.95,
        weight_decay=0.1,
        emb_lr=0.005,
        emb_beta2=0.95,
        router_lr=0.005,
        router_beta2=0.95,
        mome_lr=0.20,
        mome_betas=(0.8, 0.995),
        mome_eps=1e-10,
        mome_wd=0.001,
        use_ademamix=False,
        mix_memory=False,
        alpha=5.0,
        beta3=0.999,
        mix_warmup_frac=0.25,
        warmup_frac=0.02,
        warmdown_frac=0.40,
        min_lr_frac=0.0,
        swa_steps=0,
        swa_memory=False,
    ):
        if not (
            ns_iters in (3, 4, 5)
            and 0 <= beta2 < 1
            and 0 <= momentum < 1
            and weight_decay >= 0
            and 0 <= mix_warmup_frac <= 1
        ):
            raise ValueError("Invalid NorMuon or warmup settings")
        if (total_steps is not None and total_steps < 1) or not 0 <= swa_steps <= (total_steps or 0):
            raise ValueError("Tail-SWA requires 0 <= swa_steps <= total_steps")
        self.schedule = (warmup_frac, warmdown_frac, min_lr_frac)
        wsd_factor(0, total_steps or 1, *self.schedule)
        self.total_steps, self.completed = total_steps, 0
        self.swa_steps, self.swa_memory = swa_steps, swa_memory
        self.swa_count, self.swa = 0, {}
        self.beta2, self.mu, self.wd = beta2, momentum, weight_decay
        self.v_row = {}
        # Reuse the production classifier, split widths, and audit shape groups.
        super().__init__(
            model,
            muon_lr=muon_lr,
            ns_iters=ns_iters,
            adam_lr=router_lr,
            mome_lr=mome_lr,
            mome_betas=mome_betas,
            mome_eps=mome_eps,
            mome_wd=mome_wd,
        )
        adam_groups, mix_groups = [], []
        for g in self.adam.param_groups:
            if g["name"] == "memory":
                target = mix_groups if mix_memory else adam_groups
                target.append(g)
                continue
            target = mix_groups if use_ademamix else adam_groups
            for emb in (True, False):
                params = [p for p in g["params"] if (p is model.emb.weight) == emb]
                if not params:
                    continue
                lr = emb_lr if emb else router_lr
                target.append(
                    {
                        "name": "embedding" if emb else g["name"],
                        "params": params,
                        "peak": lr,
                        "lr": lr,
                        "betas": (0.9, emb_beta2 if emb else router_beta2),
                        "weight_decay": g["weight_decay"],
                    }
                )
        self.adam = torch.optim.AdamW(adam_groups, fused=model.emb.weight.is_cuda) if adam_groups else None
        self.mix = (
            AdEMAMix(
                mix_groups,
                alpha=alpha,
                beta3=beta3,
                warmup_steps=round((total_steps or 0) * mix_warmup_frac),
            )
            if mix_groups
            else None
        )
        self._optimizers = [o for o in (self.adam, self.mix) if o is not None]
        self._swa_params = {n: p for n, p in self.params.items() if swa_memory or not is_memory(n)}
        self._recipe = {
            "matrix": (
                muon_lr,
                ns_iters,
                beta2,
                momentum,
                weight_decay,
                self._q_width,
                self._kv_width,
            ),
            "schedule": (total_steps, *self.schedule, swa_steps, swa_memory),
            "groups": (
                use_ademamix,
                mix_memory,
                emb_lr,
                emb_beta2,
                router_lr,
                router_beta2,
                mome_lr,
                mome_betas,
                mome_eps,
                mome_wd,
                alpha,
                beta3,
                mix_warmup_frac,
            ),
            "params": [(n, tuple(p.shape), str(p.dtype)) for n, p in self.params.items()],
        }

    def _parts(self, name, x):
        if name.endswith(".qkv.weight"):
            return x.split((self._q_width, self._kv_width, self._kv_width))
        return (x,)

    @torch.no_grad()
    def step(self, factor=None):
        if self.total_steps is not None and self.completed >= self.total_steps:
            raise ValueError("Past configured training horizon")
        if factor is None:
            factor = (
                wsd_factor(self.completed, self.total_steps, *self.schedule) if self.total_steps else 1.0
            )
        for opt in self._optimizers:
            for g in opt.param_groups:
                g["lr"] = g["peak"] * factor
            opt.step()

        # Stack equal dense shapes across layers. Each 3D bank is already a
        # batch, so avoid materializing another model-sized stack of experts.
        dense = defaultdict(list)
        for name, p in self.muon.items():
            if p.grad is None:
                continue
            if name not in self.momentum:
                self.momentum[name] = torch.zeros_like(p, dtype=torch.float32)
                self.v_row[name] = p.new_zeros((*p.shape[:-1], 1), dtype=torch.float32)
            grad = p.grad.float()
            buf = self.momentum[name].lerp_(grad, 1 - self.mu)
            update = grad.lerp(buf, self.mu)
            v = self.v_row[name]
            if p.ndim == 3:
                self._apply_matrix(p, update, v, factor)
            else:
                for part in zip(
                    self._parts(name, p),
                    self._parts(name, update),
                    self._parts(name, v),
                ):
                    dense[part[0].shape].append(part)
        for entries in dense.values():
            params, updates, variances = zip(*entries)
            w, v = torch.stack(params), torch.stack(variances)
            self._apply_matrix(w, torch.stack(updates), v, factor)
            torch._foreach_copy_(params, w.unbind())
            torch._foreach_copy_(variances, v.unbind())
        for module in self.moe_modules:
            module.update_router_bias()
        self.completed += 1
        if self.swa_steps and self.completed > self.total_steps - self.swa_steps:
            self.swa_count += 1
            if self.swa_count == 1:
                self.swa = {
                    n: p.detach().to(dtype=torch.float32, copy=True) for n, p in self._swa_params.items()
                }
            else:
                torch._foreach_lerp_(
                    list(self.swa.values()),
                    [p.float() for p in self._swa_params.values()],
                    1 / self.swa_count,
                )

    def _apply_matrix(self, weights, update, v, factor):
        delta = normalize_rows_(polar_express(update, self.ns_iters), v, self.beta2)
        lr = self.muon_lr * factor * math.sqrt(max(1, weights.size(-2) / weights.size(-1)))
        if self.wd:
            delta.addcmul_(weights, (weights * delta > 0).to(weights.dtype), value=self.wd)
        weights.add_(delta, alpha=-lr)

    @contextmanager
    def averaged_weights(self):
        """Swap only parameters for export. Keep the live router bias buffers."""
        live = {}
        try:
            for name, avg in self.swa.items():
                p = self.params[name]
                live[name], p.data = p.data, avg.to(p)
            yield
        finally:
            for name, value in live.items():
                self.params[name].data = value

    def state_dict(self):
        return {
            "recipe": self._recipe,
            "completed": self.completed,
            "adam": self.adam.state_dict() if self.adam else None,
            "mix": self.mix.state_dict() if self.mix else None,
            "momentum": self.momentum,
            "v_row": self.v_row,
            "swa": self.swa,
            "swa_count": self.swa_count,
        }

    def load_state_dict(self, state):
        if state["recipe"] != self._recipe:
            raise ValueError("Incompatible optimizer recipe or model layout")
        self.completed, self.swa_count = state["completed"], state["swa_count"]
        if self.adam:
            self.adam.load_state_dict(state["adam"])
        if self.mix:
            self.mix.load_state_dict(state["mix"])
        for attr in ("momentum", "v_row", "swa"):
            setattr(
                self,
                attr,
                {
                    n: x.to(device=self.params[n].device, dtype=torch.float32, copy=True)
                    for n, x in state[attr].items()
                },
            )

    def flop_breakdown(self, steps):
        """Integer audit for a prefix, assuming dense gradients for all parameters.

        Count GEMMs exactly (2 per MAC). Retain stock elementwise reserves.
        Additional row arithmetic excludes comparisons, casts and copies.
        """
        if steps < 0:
            raise ValueError("Expected nonnegative steps")
        ns = rows = count = 0
        for shape, group in (*self.groups.items(), *self.groups_3d.items()):
            num = len(group) * math.prod(shape[:-2])
            a, b = sorted(shape[-2:])
            ns += num * 2 * a * a * (a + 2 * b) * self.ns_iters
            rows += num * shape[-2]
            count += num
        matrix = sum(p.numel() for p in self.muon.values())
        adam = sum(p.numel() for g in self.adam.param_groups for p in g["params"]) if self.adam else 0
        samples = (
            max(0, min(steps, self.total_steps) - (self.total_steps - self.swa_steps))
            if self.swa_steps
            else 0
        )
        return {
            "newton_schulz": steps * ns,
            "muon_reserve": steps * (16 + 6 * self.ns_iters) * matrix,
            "polar_margin": steps * count,
            # 2N mean-square + N scale. Per row: EMA 3, rsqrt 1,
            # inv² * energy 2, both reductions + ratio + sqrt 2, final scale 1.
            "row_normalization": steps * (3 * matrix + 9 * rows),
            "adamw_reserve": steps * 16 * adam,
            "ademamix_reserve": self.mix.total_flops(steps) if self.mix else 0,
            "tail_swa": 3 * max(0, samples - 1) * sum(p.numel() for p in self._swa_params.values()),
        }


def audit_ultra():
    """Measure one row once and replace only optimizer work at fixed tokens."""
    from ..configuration_mome import MoMEGolfoConfig
    from ..flops_audit import audit_flops
    from ..modeling_mome import MoMEGolfoForCausalLM

    model = MoMEGolfoForCausalLM(MoMEGolfoConfig("mome_ultra"))
    base = audit_flops(model, 3906, 128)
    yield from compare_budgets(model, base)


def compare_budgets(model, base):
    """Reuse a measured full-prefix report for this exact model (no extra passes)."""
    from ..flops_audit import MINIGOLFO_CAP

    model_cost = base["flops_extended_causal"] - base["breakdown"]["optimizer"]
    for batch, iterations in ((128, 5), (64, 3), (64, 4), (64, 5)):
        steps = 500_000 // batch
        if steps * batch * 1000 != base["tokens"]:
            raise ValueError("Expected a 499,968,000-token audit")
        for variant in ("stock", "normuon", "dense_mix", "all_mix"):
            if variant == "stock":
                opt = MoMEOptimizer(model, ns_iters=iterations)
            else:
                opt = NorMuonPolarExpress(
                    model,
                    ns_iters=iterations,
                    total_steps=steps,
                    use_ademamix=variant != "normuon",
                    mix_memory=variant == "all_mix",
                )
            details = opt.flop_breakdown(steps)
            optimizer = sum(details.values())
            total = max(base["flops_6nd_active"], model_cost + optimizer)
            yield {
                "variant": variant,
                "batch": batch,
                "steps": steps,
                "iterations": iterations,
                "details": details,
                "optimizer": optimizer,
                "reported": total,
                "headroom": MINIGOLFO_CAP - total,
                "compute_step_limit": MINIGOLFO_CAP // (total // steps),
            }


if __name__ == "__main__":
    import json

    for result in audit_ultra():
        print(json.dumps(result))
