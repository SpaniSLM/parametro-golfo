"""AdamW and batched Muon with independent Q, K, V polar iterations."""

import math
from collections import defaultdict
from contextlib import contextmanager

import torch


def is_memory(name):
    return name in ("bigram_memory", "second_memory", "trigram_memory") or name.endswith(".mome.memory")


def lr_factor(step, steps, schedule):
    warm = max(1, int(steps * 0.02))
    if step < warm:
        return (step + 1) / warm
    if schedule == "cosine":
        t = (step - warm) / max(1, steps - warm - 1)
        return 0.1 + 0.45 * (1 + math.cos(math.pi * t))
    if schedule != "wsd":
        raise ValueError(f"Unknown schedule {schedule}")
    start = max(warm, int(steps * 0.6))
    t = max(0, step - start) / max(1, steps - start)
    return 1 - math.sqrt(t)


def orthogonalize(update, iterations):
    """Quintic Newton-Schulz on the smaller Gram matrix (Keller Jordan's Muon)."""
    x = update / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
    if x.is_cuda:
        x = x.bfloat16()
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    for _ in range(iterations):
        gram = x @ x.mT
        poly = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        x = torch.baddbmm(x, poly, x, beta=3.4445)
    return (x.mT if transpose else x).float()


class MoMEOptimizer:
    def __init__(
        self,
        model,
        mome_lr=0.02,
        mome_betas=(0.8, 0.995),
        mome_eps=1e-10,
        mome_wd=0.001,
        muon_lr=0.02,
        ns_iters=5,
        adam_lr=None,
        ema_decay=0.0,
        emb_lr=None,
        emb_beta2=0.95,
        muon_wd=0.1,
    ):
        cfg = model.config
        if not 0 <= ema_decay < 1 or ns_iters < 1 or muon_lr <= 0:
            raise ValueError("Invalid EMA or Muon settings")
        self.muon_lr, self.ns_iters = muon_lr, ns_iters
        if muon_wd < 0:
            raise ValueError("Invalid Muon decay")
        self.muon_wd = muon_wd
        self.ema_decay = ema_decay
        self.ema = {}
        self.params = dict(model.named_parameters())
        self.moe_modules = [m for m in model.modules() if hasattr(m, "update_router_bias")]
        self.muon = {}
        self.momentum = {}
        self.groups = defaultdict(list)
        self.groups_3d = defaultdict(list)
        buckets = defaultdict(list)
        uniform = cfg.preset == "baseline_mome_adamw_uniform"
        q_width = cfg.num_attention_heads * cfg.head_dim
        kv_width = cfg.num_key_value_heads * cfg.head_dim
        for name, p in self.params.items():
            if ema_decay and not is_memory(name):
                self.ema[name] = p.detach().clone()
            if p is model.emb.weight and (emb_lr is not None or emb_beta2 != 0.95):
                buckets["embedding"].append(p)
            elif is_memory(name) and not uniform:
                buckets["memory"].append(p)
            elif cfg.modern and name.endswith(
                (
                    ".qkv.weight",
                    ".proj.weight",
                    ".up.weight",
                    ".down.weight",
                    ".ff_gate.weight",
                    ".moe.shared_up.weight",
                    ".moe.shared_down.weight",
                    ".moe.w1",
                    ".moe.w2",
                )
            ):
                self.muon[name] = p
                if p.ndim == 3:
                    self.groups_3d[tuple(p.shape)].append(p)
                else:
                    widths = [q_width, kv_width, kv_width] if name.endswith(".qkv.weight") else [p.size(0)]
                    for part in p.split(widths, dim=0):
                        self.groups[tuple(part.shape)].append(part)
            elif p.ndim < 2 or any(
                k in name
                for k in (
                    "gate.",
                    "router.",
                    "g_proj.",
                    "canon.",
                    "head_mix.",
                    "suf_len_proj.",
                    "dist_slope",
                    "spline.",
                    "rosa.",
                    "order_scores.",
                )
            ):
                buckets["no_decay"].append(p)
            else:
                buckets["decay"].append(p)
        self._q_width, self._kv_width = q_width, kv_width
        adam_groups = []
        for key, params in buckets.items():
            if key == "memory":
                options = {"lr": mome_lr, "betas": mome_betas, "eps": mome_eps, "weight_decay": mome_wd}
            else:
                lr = adam_lr if adam_lr is not None else (0.002 if cfg.modern else 6e-4)
                if key == "embedding":
                    lr = lr if emb_lr is None else emb_lr
                    options = {"lr": lr, "betas": (0.9, emb_beta2), "weight_decay": 0.1}
                else:
                    options = {"lr": lr, "betas": (0.9, 0.95), "weight_decay": 0.1 if key == "decay" else 0.0}
            adam_groups.append(dict(name=key, params=params, peak=options["lr"], **options))
        self.adam = torch.optim.AdamW(adam_groups, fused=model.emb.weight.is_cuda)

    def zero_grad(self):
        for p in self.params.values():
            p.grad = None

    @torch.no_grad()
    def step(self, factor=1.0):
        for g in self.adam.param_groups:
            g["lr"] = g["peak"] * factor
        self.adam.step()
        updates = defaultdict(list)
        updates_3d = defaultdict(list)
        for name, p in self.muon.items():
            if name not in self.momentum:
                self.momentum[name] = torch.zeros_like(p)
            buf = self.momentum[name]
            buf.lerp_(p.grad, 0.05)
            u = p.grad.lerp(buf, 0.95)
            if p.ndim == 3:
                updates_3d[tuple(p.shape)].append(u)
            else:
                if name.endswith(".qkv.weight"):
                    pieces = u.split((self._q_width, self._kv_width, self._kv_width))
                else:
                    pieces = (u,)
                for part in pieces:
                    updates[tuple(part.shape)].append(part)
        lr = self.muon_lr * factor
        for shape, tensors in updates.items():
            delta = orthogonalize(torch.stack(tensors), self.ns_iters)
            scale = math.sqrt(max(1, shape[0] / shape[1]))
            params = self.groups[shape]
            # Apply weight decay only where the gradient update also shrinks |w|.
            w = torch.stack(params)
            delta.addcmul_(w, (w * delta > 0).to(w.dtype), value=self.muon_wd)
            torch._foreach_add_(params, list(delta.unbind()), alpha=-lr * scale)
        for shape, tensors in updates_3d.items():
            e_cnt, out_d, in_d = shape
            stacked = torch.stack(tensors).reshape(-1, out_d, in_d)
            delta = orthogonalize(stacked, self.ns_iters).reshape(len(tensors), e_cnt, out_d, in_d)
            scale = math.sqrt(max(1, out_d / in_d))
            params = self.groups_3d[shape]
            w = torch.stack(params)
            delta.addcmul_(w, (w * delta > 0).to(w.dtype), value=self.muon_wd)
            torch._foreach_add_(params, list(delta.unbind()), alpha=-lr * scale)
        for m in self.moe_modules:
            m.update_router_bias()
        for name, shadow in self.ema.items():
            shadow.lerp_(self.params[name], 1 - self.ema_decay)

    @contextmanager
    def averaged_weights(self):
        """Swap only dense weights for export. Resume always stores live weights."""

        def swap():
            for name, shadow in self.ema.items():
                p = self.params[name]
                p.data, self.ema[name] = shadow, p.data

        swap()
        try:
            yield
        finally:
            swap()

    def state_dict(self):
        return {"adam": self.adam.state_dict(), "momentum": self.momentum, "ema": self.ema}

    def load_state_dict(self, state):
        self.adam.load_state_dict(state["adam"])
        for attr in ("momentum", "ema"):
            setattr(self, attr, {name: x.to(self.params[name]) for name, x in state[attr].items()})

    def flop_breakdown(self, steps):
        # Exact Gram, Gram² and polynomial-times-update GEMMs. Also reserve
        # elementwise work per scalar for AdamW, momentum, norm and decay.
        ns = 0
        for shape, group in self.groups.items():
            a, b = sorted(shape)
            ns += len(group) * self.ns_iters * 2 * a * a * (a + 2 * b)
        for shape, group in self.groups_3d.items():
            e_cnt, out_d, in_d = shape
            a, b = sorted((out_d, in_d))
            ns += len(group) * e_cnt * self.ns_iters * 2 * a * a * (a + 2 * b)
        adam = sum(p.numel() for g in self.adam.param_groups for p in g["params"])
        muon = sum(p.numel() for p in self.muon.values())
        return {
            "newton_schulz": steps * ns,
            "adamw_reserve": steps * 16 * adam,
            "muon_reserve": steps * (16 + 6 * self.ns_iters) * muon,
            "ema": steps * 3 * sum(x.numel() for x in self.ema.values()),
        }

    def total_flops(self, steps):
        return sum(self.flop_breakdown(steps).values())
