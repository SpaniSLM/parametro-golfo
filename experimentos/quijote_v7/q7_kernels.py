"""Top-4 expert permutation and its adjoint for Quijote V7 on Ampere.

The permutation maps every slot to one token and one routed expert.
Inverse gather avoids atomics even if several routes have the same weight.
"""
import torch
import triton
import triton.language as tl

from q5_hopper import canon, relu2


@triton.jit
def _sum4(X, SLOTS, W, OUT, D: tl.constexpr, WEIGHTED: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, D)
    acc = tl.full((D,), 0., tl.float32)
    for k in tl.static_range(4):
        i = 4*row + k
        slot = tl.load(SLOTS + i)
        value = tl.load(X + slot*D + col).to(tl.float32)
        if WEIGHTED:
            value = value * tl.load(W + i)
        acc = acc + value
    tl.store(OUT + row*D + col, acc)


@triton.jit
def _adjoint4(X, SLOTS, W, DY, DX, DW, D: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, D)
    delta = tl.load(DY + row*D + col).to(tl.float32)
    for k in tl.static_range(4):
        i = 4*row + k
        slot = tl.load(SLOTS + i)
        x = tl.load(X + slot*D + col).to(tl.float32)
        tl.store(DX + slot*D + col, delta*tl.load(W + i))
        tl.store(DW + i, tl.sum(delta*x, 0))


class _Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, order, slots):
        ctx.save_for_backward(slots)
        return x.index_select(0, order.int() >> 2)

    @staticmethod
    def backward(ctx, dy):
        slots, = ctx.saved_tensors
        n, d = dy.size(0)//4, dy.size(1)
        out = dy.new_empty(n, d)
        _sum4[(n,)](dy.contiguous(), slots, slots, out, d, False, num_warps=4)
        return out, None, None


def dispatch(x, order):
    assert x.ndim == 2 and x.size(1) == 512 and order.numel() == 4*x.size(0)
    ids = torch.arange(order.numel(), device=x.device, dtype=torch.int32)
    slots = torch.empty_like(ids).scatter_(0, order, ids)
    return _Dispatch.apply(x, order, slots), slots


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, slots, weights):
        x, weights = x.contiguous(), weights.contiguous()
        n, d = weights.size(0), x.size(1)
        assert x.shape == (4*n, 512) and weights.shape == (n, 4)
        out = x.new_empty(n, d)
        _sum4[(n,)](x, slots, weights, out, d, True, num_warps=4)
        ctx.save_for_backward(x, slots, weights)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, slots, weights = ctx.saved_tensors
        dx, dw = torch.empty_like(x), torch.empty_like(weights)
        _adjoint4[(len(dy),)](x, slots, weights, dy.contiguous(), dx, dw, dy.size(1), num_warps=4)
        return dx, None, dw


combine = _Combine.apply


def check():
    """Include a ragged permutation and nonuniform gradients in both directions."""
    torch.manual_seed(101)
    x = torch.randn(509,512,device="cuda",requires_grad=True)
    w = torch.randn(509,4,device="cuda",requires_grad=True)
    order = torch.randperm(w.numel(),device="cuda")
    values, slots = dispatch(x,order)
    signal = torch.randn_like(values)
    dy = torch.randn_like(x)
    computed = combine(values*signal,slots,w)
    reference = (x[:,None,:]*signal[order.argsort()].view(-1,4,512)*w[:,:,None]).sum(1)
    torch.testing.assert_close(computed, reference, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(torch.autograd.grad(computed,(x,w),dy),
                               torch.autograd.grad(reference,(x,w),dy),rtol=3e-5,atol=3e-5)
    print("Top-4 permutation, weighted gather, input and router gradients OK")
