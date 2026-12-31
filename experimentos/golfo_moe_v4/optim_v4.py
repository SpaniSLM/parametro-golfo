"""Optimizador NorMuon V5 vectorizado para GolfoMoEV4ForCausalLM.

Características:
- NorMuon V5 sobre proyecciones de atención separadas (Q, K, V, O), shared/dense MLP,
  y bancos contiguos 3D de expertos w_up (E, d, h) / w_down (E, h, d) (ns_trunk=5, ns_experts=3).
- Cautious Weight Decay opcional (aplica WD solo donde dirección de actualización y peso coinciden).
- AdamW con wd=0,0 en tablas léxicas/embeddings/PLE/Engram/Spline-KAN7/normas/biases/escalares
  (evita destruir n-gramas raros, clave para memorias de 262k buckets).
- Congela varianza y decaimiento en expertos sin gradiente en el paso.
- Contabilidad exacta de FLOPs por paso (`step_flops()`).

Atribuciones (Apache-2.0): adaptado de NorMuon V4/V5 (@maarcoscuesta18, PR #67 y #108),
KellerJordan/modded-nanogpt y @Iznardo (PR #131).
"""
from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch import nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, refine: bool = False) -> torch.Tensor:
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


class NorMuonV5V4:
    def __init__(
        self,
        model: nn.Module,
        *,
        batch: int = 128,
        lr_muon: float = 0.015,
        wd_muon: float = 0.02,
        cautious_wd: bool = True,
        lr_embed: float = 0.008,
        lr_lex: float = 0.008,
        lr_aux_mat: float = 0.002,
        lr_scalar: float = 0.008,
        lr_spline: float = 0.003,
        lr_router: float = 0.001,
        ns_trunk: int = 5,
        ns_experts: int = 3,
        strength: float = 0.25,
        adapt: float = 0.05,
        beta2: float | None = None,
        grad_stats: bool = True,
        refine: bool = False,
        seed: int = 101,
        world: int = 1,
        use_fused: bool | None = None,
    ):
        self.lr_muon = float(lr_muon)
        self.wd_muon = float(wd_muon)
        self.cautious_wd = bool(cautious_wd)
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
                and ".coeff" not in name
                and ".mlp.gate." not in name
                and ".shared_gate." not in name
                and ".attn_gate." not in name
                and ".ple_gate." not in name
                and ".ple_proj." not in name
                and ".conv_" not in name
            ):
                self.groups.setdefault(("trunk", tuple(p.shape), 1), []).append(p)
                self.param_partition["muon"].append((name, p))
            else:
                if "embed_tokens" in name:
                    rates = (lr_embed, 0.0)
                elif "lex_mem.tables" in name or "ple_embed" in name or (".engrams." in name and (".t_c" in name or ".t_r" in name or ".t_s" in name)):
                    # wd=0 en tablas hash/PLE/Engram para no borrar n-gramas poco frecuentes
                    rates = (lr_lex, 0.0)
                elif ".coeff" in name:
                    rates = (lr_spline, 0.0)
                elif ".mlp.gate." in name:
                    rates = (lr_router, 0.01)
                elif (
                    "norm" in name
                    or "conv_" in name
                    or "dw_weight" in name
                    or "smear_lag" in name
                    or "q_gain" in name
                    or "v_res_logit" in name
                    or "unet_scales" in name
                    or "x0_lambdas" in name
                    or "readout_weights" in name
                    or "ptr_temp" in name
                    or "ptr_dist_bias" in name
                    or "ptr_freq_bias" in name
                    or "ptr_null_logit" in name
                    or "suffix_" in name
                    or "logit_scale" in name
                    or "logit_bias" in name
                    or "rosa0_scale" in name
                    or "rosam_scale" in name
                    or "gate_bias" in name
                    or name.endswith(".bias")
                    or p.ndim < 2
                ):
                    rates = (lr_scalar, 0.0)
                else:
                    # lm_head, lex_proj, ple_proj, engram w_k/w_v, ptr_proj, ptr_mid_proj, branch_router, gates
                    rates = (lr_aux_mat, 0.05)

                adam_buckets.setdefault(rates, []).append(p)
                bkey = "adamw_decay" if rates[1] > 0.0 else "adamw_no_decay"
                self.param_partition[bkey].append((name, p))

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
            columns = m > n
            vshape = (total_b, 1, n) if columns else (total_b, m, 1)
            self.variances.append(ps[0].new_zeros(vshape))

    def step_flops(self) -> int:
        ns = scalar = 0
        for (kind, (m, n), e), ps in self.groups.items():
            count = len(ps) * e
            steps = self.ns_experts if kind == "expert" else self.ns_trunk
            ns += count * _ns_flops(m, n, steps)
            scalar += (8 + 6 * steps + 32 * self.world) * count * m * n
        adam_elems = sum(p.numel() for g in self.adam.param_groups for p in g["params"])
        total_elems = adam_elems + sum(p.numel() for ps in self.groups.values() for p in ps)
        # 24 ops/elem AdamW + 8 clip + 3 EMA
        return ns + scalar + 24 * adam_elems + 11 * total_elems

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
            update = _distributed_ns(direction, ns, self.refine, self.world)

            columns = m > n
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
                if self.cautious_wd and self.wd_muon > 0.0:
                    w_cat = torch.cat(ps, dim=0)
                    mask = ((update * w_cat) >= 0).to(w_cat.dtype) * active.to(w_cat.dtype)
                    decay = 1.0 - mask * (self.wd_muon * lr)
                    torch._foreach_mul_(ps, decay.view(count, e, m, n).unbind(0))
                elif self.wd_muon > 0.0:
                    decay = 1.0 - active.view(count, e, 1, 1) * (self.wd_muon * lr)
                    torch._foreach_mul_(ps, decay.unbind(0))
                torch._foreach_add_(ps, update.view(count, e, m, n).unbind(0), alpha=-gain)
            else:
                if self.cautious_wd and self.wd_muon > 0.0:
                    w_stk = torch.stack(ps, dim=0)
                    mask = ((update * w_stk) >= 0).to(w_stk.dtype)
                    torch._foreach_mul_(ps, (1.0 - mask * (self.wd_muon * lr)).unbind(0))
                elif self.wd_muon > 0.0:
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
