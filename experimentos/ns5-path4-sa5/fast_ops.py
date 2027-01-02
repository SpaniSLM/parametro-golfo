"""Kernels de entrenamiento. La evaluación HF conserva las operaciones originales."""
import torch
import triton
import triton.language as tl


@triton.jit
def _spline(X, W, Out, G, Partial, N, D: tl.constexpr, BACK: tl.constexpr,
            R: tl.constexpr, C: tl.constexpr):
    tile = tl.program_id(0)
    row = tile * R + tl.arange(0, R)
    col = tl.program_id(1) * C + tl.arange(0, C)
    ix = row[:, None] * D + col[None, :]
    valid = row[:, None] < N
    x = tl.load(X + ix, valid, 0.).to(tl.float32)
    a = tl.load(W + col)
    if BACK:
        g = tl.load(G + ix, valid, 0.).to(tl.float32)
        tl.store(Partial + tile * 9 * D + col, tl.sum(g * x, axis=0))
        v = a[None, :] + tl.full((R, C), 0., tl.float32)
    else:
        v = x * a[None, :]
    for i in tl.static_range(1, 9):
        coef = tl.load(W + i * D + col)
        if i == 2 or i >= 6:
            z = -x
        else:
            z = x
        if i == 3 or i == 6:
            z = z - 0.75
        elif i == 4 or i == 7:
            z = z - 1.75
        elif i == 5 or i == 8:
            z = z - 3.0
        t = tl.maximum(z, 0., propagate_nan=tl.PropagateNan.ALL)
        if BACK:
            v = v + 2. * t * coef[None, :]
            u = g * (t * t)
            if i == 2 or i >= 6:
                u = -u
            tl.store(Partial + (tile * 9 + i) * D + col, tl.sum(u, axis=0))
        else:
            term = coef[None, :] * (t * t)
            if i == 2 or i >= 6:
                v = v - term
            else:
                v = v + term

    tl.store(Out + ix, v, valid)


class Spline(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        d = x.size(-1)
        assert d % 32 == 0 and w.shape == (9, d) and w.dtype == torch.float32
        x = x.contiguous()
        ctx.save_for_backward(x, w)
        n = x.numel() // d
        out = torch.empty_like(x, dtype=torch.float32)
        _spline[(triton.cdiv(n, 32), d // 32)](x, w, out, None, None, n, d, False, 32, 32, enable_fp_fusion=False)
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        d = x.size(-1)
        n = x.numel() // d
        dx = torch.empty_like(x, dtype=torch.float32)
        nr = triton.cdiv(n, 64)
        dw = w.new_empty(nr, 9, d)
        _spline[(nr, d // 32)](x, w, dx, grad.contiguous(), dw, n, d, True, 64, 32, enable_fp_fusion=False)
        return (dx * grad.float()).to(x.dtype), dw.sum(0)


@triton.jit
def _canon(X, Doc, W, Out, G, Partial, N, T, D: tl.constexpr, K: tl.constexpr, BACK: tl.constexpr,
           R: tl.constexpr, C: tl.constexpr):
    tile = tl.program_id(0)
    row = tile * R + tl.arange(0, R)
    col = tl.program_id(1) * C + tl.arange(0, C)
    ix = row[:, None] * D + col[None, :]
    valid = row < N
    doc = tl.load(Doc + row, valid, -1)
    v = tl.full((R, C), 0., tl.float32)
    if BACK:
        x = tl.load(X + ix, valid[:, None], 0.).to(tl.float32)
    for i in tl.static_range(0, K):
        w = tl.load(W + i * D + col)
        if BACK:
            # x[row] contributes to y[row+i] when both belong to the same document.
            other = row + i
            ok = valid & (row % T + i < T)
        else:
            other = row - i
            ok = valid & (row % T >= i)
        allowed = ok & (doc == tl.load(Doc + other, ok, -2))
        if BACK:
            z = tl.load(G + ix + i * D, allowed[:, None], 0.).to(tl.float32)
            tl.store(Partial + (tile * K + i) * D + col, tl.sum(x * z, axis=0))
        else:
            z = tl.load(X + ix - i * D, allowed[:, None], 0.).to(tl.float32)
        v = v + z * w[None, :]
    tl.store(Out + ix, v, valid[:, None])


class Canon(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, doc, w):
        x, doc = x.contiguous(), doc.contiguous()
        ctx.save_for_backward(x, doc, w)
        b, t, d = x.shape
        y = torch.empty_like(x)
        _canon[(triton.cdiv(b*t, 32), d//64)](x, doc, w, y, None, None, b*t, t, d, w.size(0),
                                              False, 32, 64, enable_fp_fusion=False)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, doc, w = ctx.saved_tensors
        b, t, d = x.shape
        k = w.size(0)
        nr = triton.cdiv(b*t, 32)
        dx = torch.empty_like(x)
        dw = w.new_empty(nr, k, d)
        _canon[(nr, d//64)](x, doc, w, dx, grad.contiguous(), dw, b*t, t, d, k, True, 32, 64,
                             enable_fp_fusion=False)
        return dx, None, dw.sum(0)


def install():
    import modeling_w7
    from compact import CompactSpline
    base = modeling_w7.CausalCanonConv.forward
    def conv(self, x, doc_id):
        if self.training and x.is_cuda and x.dtype == torch.float32 and x.shape[-1] % 64 == 0:
            return Canon.apply(x, doc_id, self.weight)
        return base(self, x, doc_id)
    def spline(x, w):
        if x.is_cuda and x.shape[-1] % 32 == 0 and torch.is_grad_enabled():
            return Spline.apply(x, w)
        return CompactSpline.apply(x, w)
    modeling_w7.CausalCanonConv.forward = conv
    modeling_w7.apply_spline_kan7 = spline
