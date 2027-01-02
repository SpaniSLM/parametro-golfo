"""Isolated Ultra ablations. Run `python -m mome.research.backbone_variants`.

The table uses the repository's full 1,000-token FlopCounterMode audit, including
the default optimizer. It counts useful routed GEMMs, not CUDA dispatch padding
or model elementwise work. Use --cuda-peak to check actual training allocations.
These experimental wrappers are for proxies, not HF export.
"""

import argparse
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..configuration_mome import MoMEGolfoConfig
from ..flops_audit import audit_flops
from ..modeling_mome import MoMEGolfoForCausalLM
from ..optim import MoMEOptimizer


class QuadraticSplineKAN(nn.Module):
    """C¹ uniform quadratic B-spline with linear-cost, FP32 evaluation.

    Five breakpoints at -2, -1, 0, 1, 2 give six quadratic pieces, including
    two extrapolated tails. Three neighboring control points define a piece.
    Share the module over the leading expert axis of [E, capacity, channels]
    or call the same instance per expert. The optional flag also ties channels.
    """

    def __init__(self, channels, num_knots=5, shared_across_channels=False):
        super().__init__()
        if channels < 1 or num_knots < 1:
            raise ValueError("Expected positive channels and knot count")
        self.channels = channels
        self.knots = tuple(range(-(num_knots // 2), num_knots - num_knots // 2))
        # Controls i(i-1) reproduce z². Zero the left half for exact ReLU².
        i = torch.arange(self.knots[0] - 1, self.knots[-1] + 3, dtype=torch.float32)
        prior = i.relu() * (i - 1).relu()
        self.controls = nn.Parameter(prior[:, None].repeat(1, 1 if shared_across_channels else channels))

    def forward(self, x):
        if x.size(-1) != self.channels:
            raise ValueError("Expected channels in the last dimension")
        z = x.float()
        # Convert the tiny control polygon to truncated powers. Half the third
        # difference is the jump in the quadratic coefficient at each knot.
        # A static loop fuses under torch.compile without an [..., C, K] grid.
        c = self.controls.float()
        d = c.diff(dim=0)
        q = 0.5 * d.diff(dim=0)
        u = z - (self.knots[0] - 1)
        y = (q[0] * u + d[0]) * u + 0.5 * (c[0] + c[1])
        for knot, jump in zip(self.knots, q.diff(dim=0).unbind()):
            y = torch.addcmul(y, jump, (z - knot).relu().square())
        return y.to(x.dtype)


class _SharedExpertVariant(nn.Module):
    """Preserve stock routing, aux loss, bias updates and Muon parameter suffixes."""

    def __init__(self, moe, activation):
        super().__init__()
        self.moe = moe
        self.up, self.down = moe.shared_up, moe.shared_down
        moe.shared_up = moe.shared_down = None
        self.spline = QuadraticSplineKAN(moe.shared_dim) if activation == "spline" else None
        if activation == "swiglu":
            self.ff_gate = nn.Linear(self.up.in_features, moe.shared_dim, bias=False)
            nn.init.normal_(self.ff_gate.weight, std=0.02)

    def forward(self, h, valid):
        z = self.up(h)
        z = self.spline(z) if self.spline is not None else z * F.silu(self.ff_gate(h))
        shared = self.down(z)
        routed, aux = self.moe(h, valid)
        return shared + routed, aux


@dataclass(frozen=True)
class Candidate:
    name: str
    layers: int = 18
    experts: int = 32
    routed: int = 384
    shared: int = 1216
    activation: str = "relu2"

    def build(self, **overrides):
        cfg = MoMEGolfoConfig(
            "mome_ultra",
            num_hidden_layers=self.layers,
            num_moe_experts=self.experts,
            moe_expert_dim=self.routed,
            moe_shared_dim=self.shared,
            **overrides,
        )
        model = MoMEGolfoForCausalLM(cfg)
        if self.activation not in ("relu2", "spline", "swiglu"):
            raise ValueError("Unknown shared activation")
        if self.activation != "relu2":
            for block in model.blocks:
                block.moe = _SharedExpertVariant(block.moe, self.activation)
        return model


CANDIDATES = (
    Candidate("wide"),
    Candidate("spline", activation="spline"),
    Candidate("swiglu", shared=800, activation="swiglu"),
    Candidate("routed", routed=448, shared=960),
    Candidate("experts", experts=48, routed=320, shared=1408),
    Candidate("depth", layers=20, shared=832),
)


class SmearGate(nn.Module):
    """Apply once to [batch, time, d] before layer 0 using modeling_mome.layout.

    EOS is itself the first, unsmeared embedding of the next document. A token
    following EOS can read that clean prefix. Never blend across padding.
    """

    def __init__(self, d):
        super().__init__()
        self.gate = nn.Linear(d, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -3.0)

    def forward(self, x, positions, valid=None):
        if x.ndim != 3 or positions.shape != x.shape[:2]:
            raise ValueError("Expected x [B,T,D] and positions [B,T]")
        ok = positions[:, 1:].gt(0) & (positions[:, 1:] == positions[:, :-1] + 1)
        if valid is not None:
            ok = ok & valid[:, 1:] & valid[:, :-1]
        prev = F.pad(x[:, :-1], (0, 0, 1, 0))
        g = self.gate(x.to(self.gate.weight.dtype)).float().sigmoid().to(x.dtype)
        return torch.where(F.pad(ok, (1, 0)).unsqueeze(-1), torch.lerp(x, prev, g), x)


class ResidLambdas(nn.Module):
    """Replace Block.x0_mix with one pair of scalar weights per layer."""

    def __init__(self, num_layers=1):
        super().__init__()
        self.resid_lambdas = nn.Parameter(torch.ones(num_layers))
        self.x0_lambdas = nn.Parameter(torch.zeros(num_layers))

    def forward(self, x, x0, layer=0):
        return self.resid_lambdas[layer].to(x.dtype) * x + self.x0_lambdas[layer].to(x.dtype) * x0


class MHC2Residual(nn.Module):
    """Exact two-stream transport on [..., 2, d], one instance per sublayer.

    Pass a function returning the residual *increment* from a single read.
    Nonidentical write gates break symmetry even with duplicated initial
    streams. The write weights sum to two, retaining the usual mean increment.
    """

    def __init__(self, d):
        super().__init__()
        self.gate = nn.Linear(d, 3)
        nn.init.zeros_(self.gate.weight)
        with torch.no_grad():
            self.gate.bias.copy_(self.gate.bias.new_tensor([0.5, -0.5, 2.0]))

    @staticmethod
    def transport(streams, stay):
        """For p=stay in [0,1], apply [[p,1-p],[1-p,p]] without a batched GEMM."""
        left, right = streams.unbind(-2)
        return torch.stack((torch.lerp(right, left, stay), torch.lerp(left, right, stay)), -2)

    def forward(self, streams, branch):
        left, right = streams.unbind(-2)
        pooled = F.rms_norm((left + right) * 0.5, (left.size(-1),), eps=1e-6)
        read, write, stay = (
            self.gate(pooled.to(self.gate.weight.dtype)).float().sigmoid().to(streams.dtype).split(1, -1)
        )
        delta = branch(torch.lerp(right, left, read))
        carry = self.transport(streams, stay)
        weights = 2 * torch.stack((write, 1 - write), -2)
        return carry + weights * delta.unsqueeze(-2)


def apply_xsa(a, v, *, mode="all", has_mome=False, has_bigram=False):
    """Remove the component parallel to the current token's value, per head.

    Call immediately after SDPA with the repeated GQA `values`, before the
    transpose and head gate. Both kinds of MoME count as memory. On Ultra,
    non_mome is consequently a control, while bigram_only selects even layers.
    """
    if mode not in ("all", "off", "non_mome", "bigram_only"):
        raise ValueError("Unknown XSA policy")
    if mode == "off" or (mode == "non_mome" and (has_mome or has_bigram)):
        return a
    if mode == "bigram_only" and (not has_bigram or has_mome):
        return a
    if a.shape != v.shape:
        raise ValueError("Pass matching attention and expanded GQA value tensors")
    af, vf = a.float(), v.float()
    scale = (af * vf).sum(-1, keepdim=True) / vf.square().sum(-1, keepdim=True).clamp_min(1e-12)
    return (af - scale * vf).to(a.dtype)


GIB = 2**30
STEPS, BATCH, LENGTH = 3906, 128, 1000


def memory_plan(model, opt, microbatch=1):
    """Planning estimate in GiB for eager BF16 autocast, no EMA or checkpointing.

    Budget for the larger of training and optimizer temporaries. These are
    explicit allowances, not allocator bounds. Measure on the target device.
    """
    cfg = model.config
    n, d = microbatch * LENGTH, cfg.hidden_size
    muon = sum(p.numel() for p in opt.muon.values())
    adam = sum(p.numel() for g in opt.adam.param_groups for p in g["params"])
    # FP32 weights + gradients + 1 momentum (Muon) or 2 moments (AdamW).
    state = 12 * muon + 16 * adam
    # Momentum blends for every matrix, plus stacked updates, previous and
    # current weights/deltas, normalization/Gram/polynomial and decay scratch.
    largest = max(len(group) * group[0].numel() for group in (*opt.groups.values(), *opt.groups_3d.values()))
    optimizer = 4 * (muon + 7 * largest)
    # FP32-equivalent allowances per token. Math SDPA, residual/norm/QKV/
    # Canon/router intermediates, 4x packed dispatch limit in _moe_bmm_dispatch,
    # and shared FFN (including saved ReLU and squared hinges for the spline).
    spline = any(isinstance(m, QuadraticSplineKAN) for m in model.modules())
    layer = (
        3 * cfg.num_attention_heads * LENGTH
        + 48 * d
        + 4 * cfg.moe_topk * (3 * d + 2 * cfg.moe_expert_dim)
        + (14 if spline else 4) * cfg.moe_shared_dim
    )
    head = 3 * cfg.vocab_size + 4 * (cfg.pointer_heads + 2) * LENGTH
    # BF16 matrix casts, an extra dense hash-bank gradient, and activations.
    training = 2 * muon + 4 * model.bigram_memory.numel() + 4 * n * (cfg.num_hidden_layers * layer + head)
    return {
        "state": state / GIB,
        "optimizer_scratch": optimizer / GIB,
        "training_scratch": training / GIB,
        "plan": (state + max(training, optimizer)) / GIB + 3,  # allocator and workspace margin
    }


def cuda_peak(model, opt, microbatch):
    """Two updates with gradient accumulation, including lazy optimizer state.

    Synthetic rows probe memory only. Allocator peaks depend on routing and
    CUDA kernels. Repeat with real rows before choosing the final microbatch.
    """
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for _ in range(2):
        opt.zero_grad()
        for _ in range(2):
            ids = torch.randint(2, model.config.vocab_size, (microbatch, LENGTH + 1), device="cuda")
            ids[:, ::251] = model.config.eos_token_id
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(ids[:, :-1], targets=ids[:, 1:]) / 2
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step(1.0 / 78)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / GIB, torch.cuda.max_memory_reserved() / GIB


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--cuda-peak", action="store_true")
    parser.add_argument("--candidate", choices=[c.name for c in CANDIDATES])
    args = parser.parse_args()
    if not 1 <= args.microbatch <= BATCH:
        parser.error("Expected microbatch in [1,128]")
    if args.cuda_peak and not torch.cuda.is_available():
        parser.error("--cuda-peak requires CUDA")
    columns = "name L E routed shared activation total active 6ND row_math NS extended state_GiB plan_GiB"
    if args.cuda_peak:
        columns += " allocated_GiB reserved_GiB"
    print(columns, flush=True)
    device = "cuda" if args.cuda_peak else "cpu"
    for c in CANDIDATES:
        if args.candidate and c.name != args.candidate:
            continue
        torch.manual_seed(101)
        model = c.build().to(device)
        opt = MoMEOptimizer(model)
        report = audit_flops(model, STEPS, BATCH, LENGTH, opt=opt, device=device)
        mem = memory_plan(model, opt, args.microbatch)
        breakdown = report["breakdown"]
        extended = report["flops_extended_causal"]
        if not (288 * 10**15 <= extended <= 298 * 10**15 and report["within_minigolfo_cap"]):
            raise RuntimeError(f"{c.name} outside target FLOP budget")
        row = [
            c.name,
            c.layers,
            c.experts,
            c.routed,
            c.shared,
            c.activation,
            report["params"]["total"],
            report["params"]["active_per_token"],
            report["flops_6nd_active"],
            breakdown["row_flops_math"],
            breakdown["optimizer_details"]["newton_schulz"],
            extended,
            f"{mem['state']:.2f}",
            f"{mem['plan']:.2f}",
        ]
        if args.cuda_peak:
            allocated, reserved = cuda_peak(model, opt, args.microbatch)
            row.extend([f"{allocated:.2f}", f"{reserved:.2f}"])
        del opt, model
        print(*row, flush=True)
        if args.cuda_peak and reserved > 28:
            raise RuntimeError(f"{c.name} reserved over 28 GiB")


if __name__ == "__main__":
    main()
