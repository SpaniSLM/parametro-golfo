"""AdamW control and Muon with auxiliary AdamW."""
import math

import torch


def lr_at(step, total, peak=6e-4, schedule="cosine"):
    if not 0 <= step < total or schedule not in ("cosine", "wsd_sqrt"):
        raise ValueError("Invalid LR schedule or step")
    warm = max(int(total * 0.02), 1)
    if step < warm:
        return peak * (step + 1) / warm
    if schedule == "cosine":
        t = (step - warm) / max(total - warm - 1, 1)
        return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(t, 1))))
    start = int(total * 0.8)
    if step < start:
        return peak
    t = (step - start) / (total - 1 - start) if total - 1 > start else 1.0
    return peak * (0.05 + 0.95 * (1 - math.sqrt(t)))


def build_adamw(model, lr=6e-4, weight_decay=0.1, betas=(0.9, 0.95)):
    groups = [{"params": [p for p in model.parameters() if (p.ndim >= 2) == decay],
               "weight_decay": weight_decay if decay else 0.0, "peak": lr}
              for decay in (True, False)]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=next(model.parameters()).is_cuda)


def orthogonalize(gradient):
    """Five quintic Newton-Schulz steps, forming the smaller Gram matrix."""
    x = gradient.to(torch.bfloat16 if gradient.is_cuda else torch.float32)
    transpose = x.shape[-2] > x.shape[-1]
    if transpose:
        x = x.mT
    norm = x.norm() if x.ndim == 2 else x.norm(dim=(-2, -1), keepdim=True)
    x = x / norm.clamp_min(1e-7)
    for _ in range(5):
        a = x @ x.mT
        b = -4.7750 * a + 2.0315 * (a @ a)
        x = 3.4445 * x + b @ x
    return (x.mT if transpose else x).to(gradient.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, matrices, lr, weight_decay, momentum=0.95):
        super().__init__(matrices, dict(lr=lr, peak=lr, weight_decay=weight_decay, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "velocity" not in state:
                    state["velocity"] = torch.zeros_like(p)
                beta = group["momentum"]
                velocity = state["velocity"].lerp_(p.grad, 1 - beta)
                update = orthogonalize(p.grad.lerp(velocity, beta))
                # Match Adam's approximate 0.2 update RMS across rectangular matrices.
                update.mul_(0.2 * math.sqrt(max(p.shape)))
                # Cautious decay only where the update already points toward zero.
                update.add_(p * (p * update > 0), alpha=group["weight_decay"])
                p.add_(update, alpha=-group["lr"])


class MuonAdamW:
    def __init__(self, muon, adamw):
        self.muon, self.adamw = muon, adamw

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adamw.param_groups

    def step(self):
        self.muon.step()
        self.adamw.step()

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state):
        self.muon.load_state_dict(state["muon"])
        self.adamw.load_state_dict(state["adamw"])


def build_muon_adamw(model, lr=0.003, adam_lr=0.001, weight_decay=0.1):
    matrices, gates, aux = [], [], []
    for name, p in model.named_parameters():
        if p.ndim != 2 or name == "emb.weight":
            aux.append(p)
        elif name.endswith(".g_proj.weight"):
            gates.append(p)
        else:
            matrices.append(p)
    adam = torch.optim.AdamW(
        [{"params": gates, "peak": adam_lr, "weight_decay": weight_decay},
         {"params": aux, "peak": adam_lr, "weight_decay": 0.0}],
        lr=adam_lr, betas=(0.9, 0.95), fused=next(model.parameters()).is_cuda)
    return MuonAdamW(Muon(matrices, lr, weight_decay), adam)


class NorMuon(torch.optim.Optimizer):
    """Row-normalized Muon with per-matrix Frobenius preservation and μP scaling."""

    def __init__(self, matrices, lr=0.02, weight_decay=0.01, momentum=0.95, beta2=0.95, eps=1e-8):
        super().__init__(matrices, dict(lr=lr, peak=lr, weight_decay=weight_decay,
                                        momentum=momentum, beta2=beta2, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, beta = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim not in (2, 3):
                    raise ValueError("NorMuon expects a matrix or bank of matrices")
                state = self.state[p]
                if not state:
                    state["velocity"] = torch.zeros_like(p)
                    state["variance"] = torch.zeros_like(p[..., :1], dtype=torch.float32)
                velocity = state["velocity"].lerp_(p.grad, 1 - beta)
                update = orthogonalize(p.grad.lerp(velocity, beta)).float()
                variance = state["variance"].lerp_(update.square().mean(-1, keepdim=True),
                                                   1 - group["beta2"])
                norm = update.norm(dim=(-2, -1), keepdim=True)
                update.mul_((variance + group["eps"]).rsqrt())
                update.mul_(norm / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12))
                update.mul_(math.sqrt(p.shape[-2] / p.shape[-1]))
                if group["weight_decay"]:
                    p.add_(p * (p * update > 0), alpha=-lr * group["weight_decay"])
                p.add_(update, alpha=-lr)


def build_normuon_adamw(model, lr=0.02, adam_lr=0.006, aux_lr=0.003, weight_decay=0.01, adam_wd=0.0):
    matrices, embeddings, aux = [], [], []
    for name, p in model.named_parameters():
        if name == "emb.weight":
            embeddings.append(p)
        elif p.ndim < 2 or name.endswith((".canon.weight", ".router.weight")):
            aux.append(p)
        else:
            matrices.append(p)
    adam = torch.optim.AdamW(
        [{"params": embeddings, "lr": adam_lr, "peak": adam_lr},
         {"params": aux, "lr": aux_lr, "peak": aux_lr}],
        weight_decay=adam_wd, betas=(0.9, 0.95), fused=next(model.parameters()).is_cuda)
    return MuonAdamW(NorMuon(matrices, lr, weight_decay), adam)
