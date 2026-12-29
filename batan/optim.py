# SPDX-License-Identifier: Apache-2.0
"""Muon por grupos de canales y AdamW sobre los embeddings y los vectores.

Polinomio de Newton–Schulz y ajuste RMS de Liu et al., Muon is Scalable
for LLM Training, https://arxiv.org/abs/2502.16982. Implementación en PyTorch.
"""

import math

import torch


def tiling(d):
    # Divisible by head width at every supported stage. Three Mini heads
    # per tile put ALL the successor-value channels in their own block.
    return {32: 16, 64: 32, 128: 32, 768: 192}[d]


@torch.no_grad()
def polar_factor(g, iterations=5):
    """Approximate polar factor of a batch of short-wide matrices.

    Quintic Newton-Schulz polynomial used by Muon. All-zero tiles stay zero.
    Accumulate momentum in fp32, use bf16 only inside the polynomial on Ampere+.
    """
    x = g / (torch.linalg.vector_norm(g, dim=(-2, -1), keepdim=True) + 1.0e-7)
    if x.is_cuda and torch.cuda.is_bf16_supported():
        x = x.bfloat16()
    for _ in range(iterations):
        gram = x @ x.mT
        a = torch.baddbmm(gram, gram, gram, beta=-4.7750, alpha=2.0315)
        x = torch.baddbmm(x, a, x, beta=3.4445)
    return x.float()


class Polar:
    """Same sample order and clipping. AdamW on the shared embedding and vectors.

    Orthogonalize within a group of heads / channels, not across the whole
    matrix. This also reduces the small dimension of the cubic term.
    """

    def __init__(self, net, device):
        self.tile = tiling(net.dim)
        self.matrices = []
        scalars = []
        for name, p in net.named_parameters():
            if name == "emb.weight":
                continue
            if p.ndim == 2:
                self.matrices.append((p, name.endswith(("up.weight", "proj.weight"))))
            else:
                scalars.append(p)
        self.adam = torch.optim.AdamW(
            [{"params": [net.emb.weight], "weight_decay": 0.1}, {"params": scalars, "weight_decay": 0.0}],
            lr=0.001,
            betas=(0.9, 0.95),
            fused=device == "cuda",
        )
        self.vel = [torch.zeros_like(p) for p, _ in self.matrices]
        self.param_groups = [{"lr": 0.0}]
        self.steps = 0

    def zero_grad(self, set_to_none=True):
        self.adam.zero_grad(set_to_none=set_to_none)
        for p, _ in self.matrices:
            p.grad = None

    @torch.no_grad()
    def step(self):
        eta = self.param_groups[0]["lr"]
        # The input rate is the reference schedule. Apply a higher peak only
        # on Mini, where 0.0006 is the original AdamW peak.
        mini = self.tile == 192
        for g in self.adam.param_groups:
            g["lr"] = eta * (1.6 if mini else 1.0)
        self.adam.step()
        lr = eta * (4.0 if mini else 2.0)
        beta = 0.85 + 0.1 * min(1.0, self.steps / (300 if mini else 20))
        for (p, tr), v in zip(self.matrices, self.vel, strict=True):
            grad = p.grad
            v.lerp_(grad, 1.0 - beta)
            upd = torch.lerp(grad, v, beta)
            if tr:
                upd = upd.T.contiguous()
            width = upd.size(1)
            u = polar_factor(upd.view(-1, self.tile, width)).view_as(upd)
            p.mul_(1.0 - 0.1 * lr).add_(u.T if tr else u, alpha=-lr * 0.2 * math.sqrt(width))
        self.steps += 1

    def state_dict(self):
        return {"adam": self.adam.state_dict(), "steps": self.steps, "vel": self.vel}

    def load_state_dict(self, s):
        self.adam.load_state_dict(s["adam"])
        self.steps = s["steps"]
        for dest, val in zip(self.vel, s["vel"], strict=True):
            dest.copy_(val)
