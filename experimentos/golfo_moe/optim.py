"""Optimizadores híbridos para GolfoMoEForCausalLM: NorMuon V5 + AdamW (por defecto), Muon clásico y AdamW.

Atribuciones (Apache-2.0):
- NorMuon V5 vectorizado para GQA y matrices apiladas de expertos (momento Nesterov adaptativo,
  normalización de varianza por eje corto con suelo relativo 1e-4, restauración de norma de Frobenius,
  y congelación de peso/varianza en expertos inactivos): adaptado de NorMuon V4/V5
  (@maarcoscuesta18, PR #67 y #108) y KellerJordan/modded-nanogpt.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.distributed as dist
from torch import nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, refine: bool = False) -> torch.Tensor:
    """Newton-Schulz quíntico en lote (2D o 3D). Calcula el Gram sobre el eje corto."""
    assert G.ndim in (2, 3), f"Se esperaba tensor 2D o 3D, recibido {G.shape}"
    tall = G.size(-2) > G.size(-1)
    X = G.transpose(-2, -1) if tall else G
    work_dtype = torch.bfloat16 if (X.is_cuda and torch.cuda.is_bf16_supported(including_emulation=False)) else torch.float32
    X = X.to(dtype=work_dtype)
    X = X / X.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)

    for i in range(steps):
        if refine and i == steps - 1:
            a, b, c = 1.875, -1.25, 0.375
        else:
            a, b, c = 3.4445, -4.7750, 2.0315
        gram = X @ X.transpose(-2, -1)
        if X.ndim == 3:
            poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            X = torch.baddbmm(X, poly, X, beta=a)
        else:
            poly = b * gram + c * (gram @ gram)
            X = a * X + poly @ X

    if tall:
        X = X.transpose(-2, -1)
    return X.to(dtype=G.dtype)


def _ns_flops(m: int, n: int, steps: int) -> int:
    a, b = min(m, n), max(m, n)
    return 2 * steps * (a ** 2) * (2 * b + a)


def _distributed_ns(x: torch.Tensor, steps: int, refine: bool, world: int) -> torch.Tensor:
    if world <= 1 or not dist.is_initialized():
        return zeropower_via_newtonschulz5(x, steps=steps, refine=refine)
    size = (len(x) + world - 1) // world
    start = dist.get_rank() * size
    part = x[start : start + size]
    send = x.new_zeros(size, *x.shape[1:])
    if len(part):
        send[: len(part)] = zeropower_via_newtonschulz5(part, steps=steps, refine=refine)
    result = x.new_empty(world * size, *x.shape[1:])
    dist.all_gather_into_tensor(result, send)
    return result[: len(x)]


def _normuon_scale(
    update: torch.Tensor,
    grad: torch.Tensor,
    var: torch.Tensor,
    *,
    beta2: float,
    strength: float,
    grad_stats: bool,
    columns: bool,
    active: torch.Tensor | None,
) -> None:
    """Normaliza varianza por eje corto (suelo relativo 1e-4) conservando norma de Frobenius."""
    if columns:
        update, grad, var = update.mT, grad.mT, var.mT
    source = grad if grad_stats else update
    rate = 1.0 - beta2
    var.lerp_(source.square().mean(dim=-1, keepdim=True), rate if active is None else active * rate)
    target = torch.linalg.vector_norm(update, dim=(-2, -1), keepdim=True)
    if strength > 0.0:
        floor = var.mean(dim=-2, keepdim=True) * 1e-4
        denom = var.maximum(floor).clamp_min_(1e-30).pow_(0.5 * strength)
        update.div_(denom)
    update.mul_(target / torch.linalg.vector_norm(update, dim=(-2, -1), keepdim=True).clamp_min(1e-30))


class NorMuonV5Hybrid:
    """Optimizador híbrido NorMuon V5 (tronco + expertos 3D) + AdamW auxiliar con contabilidad exacta de FLOPs."""

    def __init__(
        self,
        model: nn.Module,
        *,
        batch: int = 64,
        lr_muon: float = 0.010,
        wd_muon: float = 0.02,
        lr_adamw_scale: float = 1.0,
        ns_trunk: int = 5,
        ns_experts: int = 3,
        strength: float = 0.25,
        adapt: float = 0.05,
        beta2: float | None = None,
        grad_stats: bool = True,
        refine: bool = False,
        qk_group: int | None = None,
        seed: int = 101,
        world: int = 1,
        use_fused: bool | None = None,
    ):
        cfg = model.config
        self.heads = cfg.num_attention_heads
        self.qk_group = math.gcd(self.heads, max(1, self.heads // 2)) if qk_group is None else qk_group
        assert self.qk_group > 0 and self.heads % self.qk_group == 0
        self.lr_muon = float(lr_muon)
        self.wd_muon = float(wd_muon)
        self.ns_trunk = int(ns_trunk)
        self.ns_experts = int(ns_experts)
        self.strength = float(strength)
        self.adapt = float(adapt)
        self.beta2 = (0.95 ** (batch / 64.0)) if beta2 is None else float(beta2)
        self.grad_stats = bool(grad_stats)
        self.refine = bool(refine)
        self.seed = int(seed)
        self.world = int(world)
        self.muon_step = 0
        self.lr_scale = 1.0

        self.groups: dict[tuple[str, tuple[int, int], int], list[nn.Parameter]] = {}
        self.param_partition: dict[str, list[tuple[str, nn.Parameter]]] = {
            "muon": [],
            "adamw_decay": [],
            "adamw_no_decay": [],
        }
        adam_buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
        seen: set[int] = set()

        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))

            if ".mlp.w_up" in name or ".mlp.w_down" in name:
                e, m, n = p.shape
                self.groups.setdefault(("expert", (m, n), e), []).append(p)
                self.param_partition["muon"].append((name, p))
            elif (
                name.startswith("model.layers.")
                and p.ndim == 2
                and ".mlp.gate." not in name
                and ".attn_gate." not in name
                and ".conv_" not in name
            ):
                kind = "q_proj" if name.endswith(".q_proj.weight") else "trunk"
                self.groups.setdefault((kind, tuple(p.shape), 1), []).append(p)
                self.param_partition["muon"].append((name, p))
            else:
                if "embed_tokens" in name:
                    rates = (0.007 * lr_adamw_scale, 0.1)
                elif "bigram_embed" in name:
                    rates = (0.006 * lr_adamw_scale, 0.08)
                elif ".mlp.gate." in name:
                    rates = (0.001 * lr_adamw_scale, 0.01)
                elif (
                    "norm" in name
                    or "conv_" in name
                    or "smear_lag" in name
                    or "q_gain" in name
                    or "v_res_logit" in name
                    or "unet_scales" in name
                    or "x0_lambdas" in name
                    or "pointer_temp" in name
                    or name.endswith(".bias")
                    or p.ndim < 2
                ):
                    rates = (0.008 * lr_adamw_scale, 0.0)
                else:
                    # lm_head, bigram_proj, bigram_gate, pointer_proj, pointer_mix, copy_gate, attn_gate
                    rates = (0.0014 * lr_adamw_scale, 0.1)

                adam_buckets.setdefault(rates, []).append(p)
                bucket_key = "adamw_decay" if rates[1] > 0.0 else "adamw_no_decay"
                self.param_partition[bucket_key].append((name, p))

        if use_fused is None:
            use_fused = next(model.parameters()).is_cuda

        self.adam = torch.optim.AdamW(
            [{"params": ps, "lr": peak, "peak": peak, "weight_decay": wd} for (peak, wd), ps in adam_buckets.items()],
            betas=(0.9, 0.96 ** (batch / 100.0)),
            fused=use_fused,
        )

        self.buffers: list[torch.Tensor] = []
        self.variances: list[torch.Tensor] = []
        for (kind, (m, n), e), ps in self.groups.items():
            total_b = len(ps) * e
            self.buffers.append(ps[0].new_zeros((total_b, m, n)))
            columns = (kind != "q_proj") and (m > n)
            vshape = (total_b, 1, n) if columns else (total_b, m, 1)
            self.variances.append(ps[0].new_zeros(vshape))

    def step_flops(self) -> int:
        """FLOPs exactos por paso de optimizador (Newton-Schulz + escalares + AdamW + EMA)."""
        ns = scalar = 0
        for (kind, (m, n), e), ps in self.groups.items():
            count = len(ps) * e
            steps = self.ns_experts if kind == "expert" else self.ns_trunk
            if kind == "q_proj":
                n_groups = self.heads // self.qk_group
                group_rows = self.qk_group * (n // self.heads)
                ns += count * n_groups * _ns_flops(group_rows, n, steps)
            else:
                ns += count * _ns_flops(m, n, steps)
            scalar += (8 + 6 * steps + 64 * self.world) * count * m * n
        adam_elems = sum(p.numel() for g in self.adam.param_groups for p in g["params"])
        total_elems = adam_elems + sum(p.numel() for ps in self.groups.values() for p in ps)
        # 32 ops/elem AdamW + 8 ops/elem clip + 3 ops/elem EMA
        return ns + scalar + 32 * adam_elems + 11 * total_elems

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam.zero_grad(set_to_none=set_to_none)
        for ps in self.groups.values():
            for p in ps:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    def set_lr_scale(self, scale: float) -> None:
        self.lr_scale = float(scale)
        for g in self.adam.param_groups:
            g["lr"] = g["peak"] * self.lr_scale

    def current_lrs(self) -> dict[str, float]:
        return {
            "lr_muon": self.lr_muon * self.lr_scale,
            "lr_adamw": self.adam.param_groups[0]["lr"] if self.adam.param_groups else 0.0,
        }

    @torch.no_grad()
    def step(self) -> None:
        self.adam.step()
        beta = min(0.95, 0.85 + self.muon_step / 1000.0)
        lr = self.lr_muon * self.lr_scale
        rng = torch.Generator().manual_seed((self.seed + self.muon_step) % (2**64))
        self.muon_step += 1

        for buf, var, ((kind, (m, n), e), ps) in zip(self.buffers, self.variances, self.groups.items(), strict=True):
            if any(p.grad is None for p in ps):
                continue
            count = len(ps)
            grad = torch.cat([p.grad for p in ps], dim=0) if kind == "expert" else torch.stack([p.grad for p in ps], dim=0)

            if self.adapt > 0.0:
                dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
                g_norm = torch.linalg.vector_norm(grad, dim=(-2, -1), keepdim=True)
                b_norm = torch.linalg.vector_norm(buf, dim=(-2, -1), keepdim=True)
                cos = dot / (g_norm * b_norm).clamp_min(1e-30)
                eff = (beta + self.adapt * cos.clamp(-1.0, 0.0)).clamp_min(0.0)
            else:
                eff = beta
            buf.lerp_(grad, 1.0 - eff)
            direction = grad.lerp(buf, eff)

            ns = self.ns_experts if kind == "expert" else self.ns_trunk
            if kind == "q_proj":
                hd = n // self.heads
                n_groups = self.heads // self.qk_group
                orders = torch.stack([torch.randperm(self.heads, generator=rng) for _ in range(count)])
                orders = orders.to(grad.device, non_blocking=True)
                q = direction.view(count, self.heads, hd, n)
                idx = orders[:, :, None, None].expand(count, self.heads, hd, n)
                groups = q.gather(1, idx).reshape(count * n_groups, self.qk_group * hd, n)
                orth = _distributed_ns(groups, ns, self.refine, self.world).view(count, self.heads, hd, n)
                update = torch.empty_like(q).scatter_(1, idx, orth).view(count, m, n)
            else:
                update = _distributed_ns(direction, ns, self.refine, self.world)

            columns = (kind != "q_proj") and (m > n)
            gain = lr * max(1.0, (m / n) ** 0.5)
            active = grad.ne(0).any(dim=(-2, -1), keepdim=True) if kind == "expert" else None
            _normuon_scale(
                update,
                grad,
                var,
                beta2=self.beta2,
                strength=self.strength,
                grad_stats=self.grad_stats,
                columns=columns,
                active=active,
            )

            if kind == "expert":
                update.masked_fill_(~active, 0.0)
                decay = 1.0 - active.view(count, e, 1, 1) * (self.wd_muon * lr)
                torch._foreach_mul_(ps, decay.unbind(0))
                torch._foreach_add_(ps, update.view(count, e, m, n).unbind(0), alpha=-gain)
            else:
                torch._foreach_mul_(ps, 1.0 - self.wd_muon * lr)
                torch._foreach_add_(ps, update.unbind(0), alpha=-gain)

    def state_dict(self) -> dict:
        return {
            "adam": self.adam.state_dict(),
            "buffers": self.buffers,
            "variances": self.variances,
            "muon_step": self.muon_step,
        }

    def load_state_dict(self, state: dict) -> None:
        self.adam.load_state_dict(state["adam"])
        for dst, src in zip(self.buffers, state["buffers"], strict=True):
            dst.copy_(src)
        for dst, src in zip(self.variances, state["variances"], strict=True):
            dst.copy_(src)
        self.muon_step = int(state["muon_step"])


class Muon(torch.optim.Optimizer):
    """Muon clásico (Moonlight scaling), mantenido para ablaciones comparativas."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 2e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.1,
        ns_steps: int = 5,
    ):
        super().__init__(
            params,
            dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay, ns_steps=ns_steps),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, momentum, nesterov, wd, ns_steps = (
                group["lr"],
                group["momentum"],
                group["nesterov"],
                group["weight_decay"],
                group["ns_steps"],
            )
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - momentum)
                update = g.lerp(buf, momentum) if nesterov else buf
                ortho = zeropower_via_newtonschulz5(update, steps=ns_steps)
                scale = 0.2 * math.sqrt(max(p.size(-2), p.size(-1)))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-lr * scale)
        return loss


class HybridOptimizer:
    def __init__(self, optimizers: list[torch.optim.Optimizer], base_lrs: list[list[float]], step_flops_val: int = 0):
        self.optimizers = optimizers
        self.base_lrs = base_lrs
        self._step_flops = step_flops_val

    def step_flops(self) -> int:
        return self._step_flops

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def set_lr_scale(self, scale: float) -> None:
        for opt, group_lrs in zip(self.optimizers, self.base_lrs):
            for g, base_lr in zip(opt.param_groups, group_lrs):
                g["lr"] = base_lr * scale

    def current_lrs(self) -> dict[str, float]:
        out = {}
        for opt in self.optimizers:
            name = "lr_muon" if isinstance(opt, Muon) else "lr_adamw"
            out[name] = opt.param_groups[0]["lr"]
        return out

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def state_dict(self) -> dict:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state: dict) -> None:
        for opt, sd in zip(self.optimizers, state["optimizers"]):
            opt.load_state_dict(sd)


def partition_parameters(model: nn.Module) -> dict[str, list[tuple[str, nn.Parameter]]]:
    """Particionado unificado de parámetros (respetando weight tying y excluyendo Conv1d/routers/puntero de Muon)."""
    muon_params: list[tuple[str, nn.Parameter]] = []
    adamw_decay: list[tuple[str, nn.Parameter]] = []
    adamw_no_decay: list[tuple[str, nn.Parameter]] = []
    seen: set[int] = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))

        if ".mlp.w_up" in name or ".mlp.w_down" in name:
            muon_params.append((name, p))
        elif (
            name.startswith("model.layers.")
            and p.ndim == 2
            and ".mlp.gate." not in name
            and ".attn_gate." not in name
            and ".conv_" not in name
        ):
            muon_params.append((name, p))
        elif (
            "norm" in name
            or "conv_" in name
            or "smear_lag" in name
            or "q_gain" in name
            or "v_res_logit" in name
            or "unet_scales" in name
            or "x0_lambdas" in name
            or "pointer_temp" in name
            or name.endswith(".bias")
            or p.ndim < 2
        ):
            adamw_no_decay.append((name, p))
        else:
            adamw_decay.append((name, p))

    return {"muon": muon_params, "adamw_decay": adamw_decay, "adamw_no_decay": adamw_no_decay}


def build_optimizer(
    model: nn.Module,
    kind: str = "normuon",
    *,
    batch: int = 64,
    lr_muon: float = 0.010,
    lr_adamw: float = 1e-3,
    lr_adamw_scale: float = 1.0,
    betas: tuple[float, float] = (0.9, 0.95),
    weight_decay: float = 0.02,
    muon_momentum: float = 0.95,
    ns_trunk: int = 5,
    ns_experts: int = 3,
    strength: float = 0.25,
    adapt: float = 0.05,
    seed: int = 101,
    world: int = 1,
    use_fused: bool | None = None,
):
    if kind == "normuon":
        return NorMuonV5Hybrid(
            model,
            batch=batch,
            lr_muon=lr_muon,
            wd_muon=weight_decay,
            lr_adamw_scale=lr_adamw_scale,
            ns_trunk=ns_trunk,
            ns_experts=ns_experts,
            strength=strength,
            adapt=adapt,
            seed=seed,
            world=world,
            use_fused=use_fused,
        )

    parts = partition_parameters(model)
    if use_fused is None:
        use_fused = next(model.parameters()).is_cuda

    if kind == "adamw":
        decay = [p for _, p in parts["muon"]] + [p for _, p in parts["adamw_decay"]]
        no_decay = [p for _, p in parts["adamw_no_decay"]]
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=lr_adamw,
            betas=betas,
            fused=use_fused,
        )
        total_elems = sum(p.numel() for p in decay) + sum(p.numel() for p in no_decay)
        return HybridOptimizer([opt], [[lr_adamw, lr_adamw]], step_flops_val=43 * total_elems)

    if kind != "muon":
        raise ValueError(f"Optimizador desconocido: {kind}")

    muon_opt = Muon(
        [p for _, p in parts["muon"]],
        lr=lr_muon,
        momentum=muon_momentum,
        nesterov=True,
        weight_decay=weight_decay,
        ns_steps=ns_trunk,
    )
    adam_groups = []
    if parts["adamw_decay"]:
        adam_groups.append({"params": [p for _, p in parts["adamw_decay"]], "weight_decay": weight_decay})
    if parts["adamw_no_decay"]:
        adam_groups.append({"params": [p for _, p in parts["adamw_no_decay"]], "weight_decay": 0.0})
    adam_opt = torch.optim.AdamW(adam_groups, lr=lr_adamw, betas=betas, fused=use_fused)

    ns = 0
    for _, p in parts["muon"]:
        e = p.shape[0] if p.ndim == 3 else 1
        ns += e * _ns_flops(p.shape[-2], p.shape[-1], ns_trunk)
    total_elems = sum(p.numel() for grp in parts.values() for _, p in grp)
    return HybridOptimizer([muon_opt, adam_opt], [[lr_muon], [lr_adamw] * len(adam_groups)], step_flops_val=ns + 43 * total_elems)
