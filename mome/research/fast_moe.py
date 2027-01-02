"""Opt-in training kernels for mome_ultra. No changes to state_dict or HF export.

Before compiling, install_fast_paths(model, grouped=True) enables the experimental
Triton path. The default uses cuBLAS BMM with one scalar capacity read. Both
rebuild cheap intermediates in backward without replaying either expert GEMM.
The original model's CPU/eval dispatch and the FLOP audit stay unpadded.
"""

from functools import partial
from types import MethodType

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
from torch.utils.checkpoint import checkpoint
from torch.utils.flop_counter import FlopCounterMode

from .. import modeling_mome as base

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _rows_mm(
        X,
        W,
        Y,
        Saved,
        Starts,
        TileEnds,
        RELU2: tl.constexpr,
        E: tl.constexpr,
        E_PAD: tl.constexpr,
        IN: tl.constexpr,
        OUT: tl.constexpr,
        SO: tl.constexpr,
        SI: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        # One CTA per output tile. Prefix sums map a static upper-bound grid
        # to exact expert ranges, including empty experts and partial tiles.
        tile = tl.program_id(0)
        experts = tl.arange(0, E_PAD)
        ends = tl.load(TileEnds + experts, mask=experts < E, other=2147483647)
        e = tl.sum((tile >= ends).to(tl.int32), 0)
        if e < E:
            first = tl.load(Starts + e)
            stop = tl.load(Starts + e + 1)
            offset = tl.load(TileEnds + e - 1, mask=e > 0, other=0)
            rows = first + (tile - offset) * BM + tl.arange(0, BM)
            cols = tl.program_id(1) * BN + tl.arange(0, BN)
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for i in range(tl.cdiv(IN, BK)):
                k = i * BK + tl.arange(0, BK)
                x = tl.load(
                    X + rows[:, None] * IN + k[None, :], (rows[:, None] < stop) & (k[None, :] < IN), other=0.0
                )
                w = tl.load(
                    W + e * IN * OUT + k[:, None] * SI + cols[None, :] * SO,
                    (k[:, None] < IN) & (cols[None, :] < OUT),
                    other=0.0,
                )
                acc = tl.dot(x, w, acc, input_precision="ieee")
            pos = rows[:, None] * OUT + cols[None, :]
            mask = (rows[:, None] < stop) & (cols[None, :] < OUT)
            if RELU2:
                # Match bmm -> relu -> square, including the BF16 rounding point.
                relu = tl.where(acc < 0, 0.0, acc).to(Y.dtype.element_ty)
                tl.store(Saved + pos, relu, mask)
                acc = relu.to(tl.float32) * relu.to(tl.float32)
            tl.store(Y + pos, acc, mask)

    @triton.jit
    def _dw_mm(
        X,
        DY,
        DW,
        Starts,
        IN: tl.constexpr,
        OUT: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        # One owner per weight tile. Even unused experts receive zero grads.
        e = tl.program_id(2)
        first = tl.load(Starts + e)
        stop = tl.load(Starts + e + 1)
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for start in range(first, stop, BK):
            k = start + tl.arange(0, BK)
            dy = tl.load(
                DY + k[None, :] * OUT + rows[:, None], (rows[:, None] < OUT) & (k[None, :] < stop), other=0.0
            )
            x = tl.load(
                X + k[:, None] * IN + cols[None, :], (k[:, None] < stop) & (cols[None, :] < IN), other=0.0
            )
            acc = tl.dot(dy, x, acc, input_precision="ieee")
        tl.store(
            DW + e * OUT * IN + rows[:, None] * IN + cols[None, :],
            acc,
            (rows[:, None] < OUT) & (cols[None, :] < IN),
        )


_TILE = 64


def _linear(x, w, starts, ends, *, relu2=False):
    e, out_dim, in_dim = w.shape
    if ends is None:
        y = torch.bmm(x.view(e, -1, in_dim), w.mT).view(-1, out_dim)
        if relu2:
            y.relu_()
            return y, y.square()
        return y
    # sum(ceil(count_i / BM)) <= ceil(routes / BM) + E - 1
    grid = (triton.cdiv(x.size(0), _TILE) + e - 1, triton.cdiv(out_dim, 64))
    y = x.new_empty(x.size(0), out_dim)
    saved = torch.empty_like(y) if relu2 else y
    _rows_mm[grid](
        x,
        w,
        y,
        saved,
        starts,
        ends,
        relu2,
        e,
        triton.next_power_of_2(e),
        in_dim,
        out_dim,
        w.stride(1),
        w.stride(2),
        _TILE,
        64,
        32,
    )
    return (saved, y) if relu2 else y


def _weight_grad(x, dy, starts, grouped):
    e, in_dim, out_dim = starts.numel() - 1, x.size(1), dy.size(1)
    if not grouped:
        return torch.bmm(dy.view(e, -1, out_dim).mT, x.view(e, -1, in_dim))
    dw = x.new_empty(e, out_dim, in_dim)
    grid = (triton.cdiv(out_dim, 64), triton.cdiv(in_dim, 64), e)
    _dw_mm[grid](x, dy, dw, starts, in_dim, out_dim, 64, 64, 32)
    return dw


def _pack(x, order, k, slots, size):
    sorted_x = x.index_select(0, order // k)
    if slots is None:
        return sorted_x
    return x.new_zeros(size, x.size(1)).index_copy_(0, slots, sorted_x)


class _Experts(torch.autograd.Function):
    """Keep the compact input, ReLU and routed results, plus master weight references."""

    @staticmethod
    def forward(ctx, x, gates, w1, w2, order, starts, slots, size, dtype):
        n, k = gates.shape
        ends = None
        if slots is None:
            counts = starts[1:] - starts[:-1]
            ends = ((counts + _TILE - 1) // _TILE).cumsum(0, dtype=torch.int32)
        ctx.input_dtype = x.dtype
        x = x.to(dtype)
        packed = _pack(x, order, k, slots, size)
        relu, hidden = _linear(packed, w1.to(dtype), starts, ends, relu2=True)
        del packed
        out = _linear(hidden, w2.to(dtype), starts, ends)
        del hidden
        # Invert the sort once. Reducing the k slots avoids atomic index_add.
        if slots is None:
            slots_in_order = torch.arange(order.numel(), device=x.device)
        else:
            slots_in_order = slots
        inv = torch.empty_like(order).scatter_(0, order, slots_in_order)
        routed = out.index_select(0, inv).view(n, k, -1)
        ctx.save_for_backward(x, gates, w1, w2, order, starts, slots, ends, inv, relu, routed)
        return (routed * gates.to(dtype).unsqueeze(-1)).sum(1)

    @staticmethod
    def backward(ctx, grad):
        x, gates, w1, w2, order, starts, slots, ends, inv, relu, routed = ctx.saved_tensors
        dtype = relu.dtype
        size = relu.size(0)
        n, k = gates.shape
        dg = (routed.float() * grad.float()[:, None, :]).sum(-1).to(gates.dtype)
        dy = (grad[:, None, :].to(dtype) * gates.to(dtype).unsqueeze(-1)).flatten(0, 1)
        if slots is None:
            dy = dy.index_select(0, order)
        else:
            dy = dy.new_zeros(size, x.size(1)).index_copy_(0, inv, dy)
        dw2 = _weight_grad(relu.square(), dy, starts, ends is not None).to(w2.dtype)
        dh = _linear(dy, w2.to(dtype).mT, starts, ends)
        del dy
        dh = (dh * (2 * relu)).to(dtype)
        packed = _pack(x, order, k, slots, size)
        dw1 = _weight_grad(packed, dh, starts, ends is not None).to(w1.dtype)
        del packed
        dx = _linear(dh, w1.to(dtype).mT, starts, ends)
        dx = dx.index_select(0, inv).view(n, k, -1).sum(1, dtype=ctx.input_dtype)
        return dx, dg, dw1, dw2, None, None, None, None, None


def _counting_flops():
    # Torch versions wrap FlopCounterMode in an internal dispatch mode.
    return any(
        isinstance(getattr(mode, "counter", mode), FlopCounterMode)
        for mode in _get_current_dispatch_mode_stack()
    )


@torch.compiler.disable
def fast_moe_bmm_dispatch(x_flat, topk_idx, topk_w, w1, w2, *, grouped=False, training=True):
    """Drop-in dispatch. grouped=True uses exact-size, sync-free CUDA Triton GEMMs.

    CPU uses BMM to exercise the same dtype and gradient logic. Use training=False
    for direct evaluation calls. SparseMoEReLU2.eval already takes the exact path.
    """
    args = (x_flat, topk_idx, topk_w, w1, w2)
    if not training or (not torch.compiler.is_compiling() and _counting_flops()):
        return base._moe_exact_dispatch(*args)
    m, e = topk_idx.numel(), w1.size(0)
    if not m:
        return x_flat * 0 + (w1.sum() + w2.sum() + topk_w.sum()).to(x_flat.dtype) * 0
    device = x_flat.device
    dtype = x_flat.dtype
    if dtype != torch.float64 and torch.is_autocast_enabled(device.type):
        dtype = torch.get_autocast_dtype(device.type)
    sorted_e, order = topk_idx.reshape(-1).sort(stable=True)
    # Unlike CUDA bincount, searchsorted has a statically known output shape.
    starts = torch.searchsorted(sorted_e, torch.arange(e + 1, device=device, dtype=sorted_e.dtype))
    if grouped and x_flat.is_cuda and dtype in (torch.bfloat16, torch.float16, torch.float32):
        if triton is None:
            raise RuntimeError("grouped CUDA dispatch requires Triton")
        return _Experts.apply(
            x_flat, topk_w, w1.contiguous(), w2.contiguous(), order, starts.int(), None, m, dtype
        )
    cap = int((starts[1:] - starts[:-1]).max().item())
    if cap > 4 * ((m + e - 1) // e):
        return base._moe_exact_dispatch(*args)
    slots = sorted_e.long() * cap + torch.arange(m, device=device) - starts.index_select(0, sorted_e)
    return _Experts.apply(x_flat, topk_w, w1, w2, order, starts, slots, e * cap, dtype)


def _suffix_chunk(ids, allow, same_prev, log_dist, wl, slope, next_ids, targets, start, end):
    # Include the diagonal history needed by the first query of this chunk.
    # Training can omit the entire future tail. Inference returns a full matrix.
    left = max(0, start - wl.size(-1) + 1)
    width = end if targets is not None else ids.size(1)
    q = torch.arange(left, end, device=ids.device)[:, None]
    k = torch.arange(width, device=ids.device)[None, :]
    match = ids[:, left:end, None].eq(ids[:, None, :width])
    match &= allow[:, left:end, :width]
    match &= q > k
    step = same_prev[:, left:end, None] & same_prev[:, None, :width]
    offset = start - left
    one = match[:, offset:]
    has = one.any(-1, keepdim=True)
    scores = wl[:, start:end, :1] * one
    for i in range(1, wl.size(-1)):
        match = match & step & F.pad(match[:, :-1, :-1], (1, 0, 1, 0), value=False)
        scores = scores + wl[:, start:end, i : i + 1] * match[:, offset:]
    scores = scores - slope * log_dist[:, start:end, :width]
    safe = one | (~has & (q[offset:] == k))
    attn = scores.masked_fill(~safe, -torch.inf).softmax(-1) * has
    if targets is not None:
        correct = next_ids[:, None, :width].eq(targets[:, start:end, None])
        attn = (attn * correct).sum(-1, keepdim=True)
    return has, attn


@torch.compiler.disable
def fast_suffix_probs(ids, allow, positions, valid, log_dist, wl, suf_dist_slope, targets, *, chunk_size=128):
    """Causal suffix attention with O(B * chunk_size * T) training scratch.

    Keep eager FP32 scoring out of Inductor. Non-reentrant checkpoints reference
    caller-owned tensors, without keeping any chunk's softmax/masks for backward.
    """
    if chunk_size < 1 or not 1 <= wl.size(-1) <= 6:
        raise ValueError("Expected a positive chunk_size and 1 to 6 suffix weights")
    same_prev = valid & (positions > 0)
    next_ids = F.pad(ids[:, 1:], (0, 1), value=0)
    if wl.dtype in (torch.float16, torch.bfloat16):
        wl = wl.float()
    slope = F.softplus(suf_dist_slope.float())
    chunks = []
    for start in range(0, ids.size(1), chunk_size):
        end = min(start + chunk_size, ids.size(1))
        args = (ids, allow, same_prev, log_dist, wl, slope, next_ids, targets, start, end)
        if torch.is_grad_enabled() and any(x.requires_grad for x in (wl, slope, log_dist)):
            chunk = checkpoint(_suffix_chunk, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            chunk = _suffix_chunk(*args)
        chunks.append(chunk)
    masks, values = zip(*chunks)
    return torch.cat(masks, 1), torch.cat(values, 1), next_ids if targets is None else None


def _moe_forward(self, h, valid, *, grouped):
    if not self.training:
        return base.SparseMoEReLU2.forward(self, h, valid)
    shared = (
        self.shared_down(self.shared_up(h).relu().square())
        if self.shared_up is not None
        else torch.zeros_like(h)
    )
    logits = self.router(h).float()
    scores = logits.sigmoid()
    idx = (scores + self.router_bias).topk(self.topk, dim=-1, sorted=False).indices
    gates = scores.gather(-1, idx)
    gates = gates / (gates.sum(-1, keepdim=True) + 1e-10)
    routed = fast_moe_bmm_dispatch(
        h.flatten(0, 1), idx.flatten(0, 1), gates.flatten(0, 1), self.w1, self.w2, grouped=grouped
    )
    # No boolean indexing, dynamic bincount or data-dependent Python branch.
    # An all-padding batch contributes a differentiable zero auxiliary loss.
    counts = logits.new_zeros(self.num_experts)
    counts.scatter_add_(0, idx.reshape(-1), valid[..., None].expand_as(idx).reshape(-1).float())
    self._load_accum.add_(counts)
    frac = counts / counts.sum().clamp_min(1.0)
    probs = (logits.softmax(-1) * valid[..., None]).sum((0, 1)) / valid.sum().clamp_min(1)
    aux = self.num_experts * (frac * probs).sum()
    return shared + routed.view_as(h), aux


def _mix(bank, index, weights, gamma):
    selected = F.embedding(index, bank.flatten(0, 1))
    return (weights[..., None] * selected).sum(-2) * gamma[..., None]


def _memory_forward(self, h, ids, bank=None):
    if not self.training:
        return base.MoMEValueBlock.forward(self, h, ids, bank)
    scores = self.router(h).float().unflatten(-1, (self.heads, self.slots)).sigmoid()
    weights, chosen = scores.topk(self.topk, dim=-1, sorted=False)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-10)
    index = ids[..., None, None] * self.slots + chosen
    gamma = 2 * self.value_gate(h[..., : self.value_gate.in_features]).float().sigmoid()
    return checkpoint(
        _mix,
        self.memory if bank is None else bank,
        index,
        weights,
        gamma,
        use_reentrant=False,
        preserve_rng_state=False,
    )


def _canon_forward(self, h, positions, valid):
    if not self.training:
        return base.CanonConv.forward(self, h, positions, valid)
    return checkpoint(
        base.CanonConv.forward, self, h, positions, valid, use_reentrant=False, preserve_rng_state=False
    )


def install_fast_paths(model, *, grouped=False, checkpoint_memory=True, checkpoint_canon=True):
    """Install once before torch.compile. Suffix replacement is process-wide.

    Training only. Export still copies the stock self-contained HF implementation.
    For run provenance include this file's hash and these flags in the recipe.
    """
    if grouped and triton is None and next(model.parameters()).is_cuda:
        raise RuntimeError("grouped CUDA dispatch requires Triton")
    base._compute_suffix_probs = fast_suffix_probs
    for module in model.modules():
        # Leave research subclasses with their own forward signatures intact.
        forward = type(module).forward
        if forward is base.SparseMoEReLU2.forward:
            module.forward = partial(MethodType(_moe_forward, module), grouped=grouped)
        elif checkpoint_memory and forward is base.MoMEValueBlock.forward:
            module.forward = MethodType(_memory_forward, module)
        elif checkpoint_canon and forward is base.CanonConv.forward:
            module.forward = MethodType(_canon_forward, module)
    return model
