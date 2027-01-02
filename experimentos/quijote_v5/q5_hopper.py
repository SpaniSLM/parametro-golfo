"""Training-only Triton kernels with FP32 reductions.

The HF evaluation path does not require Triton. See check_quijote5.py for
comparisons against autograd and full probability distributions.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _inv_rms(X, R, N, D: tl.constexpr, PAD: tl.constexpr, M: tl.constexpr):
    row = tl.program_id(0)*M + tl.arange(0, M)
    col = tl.arange(0, PAD)
    valid = (row[:, None] < N) & (col[None, :] < D)
    x = tl.load(X + row[:, None]*D + col[None, :], valid, 0.).to(tl.float32)
    tl.store(R + row, tl.rsqrt(tl.sum(x*x, 1)/D + 1.e-6), row < N)


@triton.jit
def _canon(X, R, W, START, Y, N, T: tl.constexpr, D: tl.constexpr, PAD: tl.constexpr,
           M: tl.constexpr):
    row = tl.program_id(0)*M + tl.arange(0, M)
    col = tl.arange(0, PAD)
    lag = row % T - tl.load(START + row, row < N, T)
    y = tl.full((M, PAD), 0., tl.float32)
    for k in tl.static_range(4):
        scale = tl.load(R + row-k, lag >= k, 0.)
        w = tl.load(W + k*D + col, col < D, 0.)
        x = tl.load(X + (row[:, None]-k)*D + col[None, :],
                    (lag[:, None] >= k) & (col[None, :] < D), 0.)
        y += (x*scale[:, None])*w[None, :]
    tl.store(Y + row[:, None]*D + col[None, :], y, (row[:, None] < N) & (col[None, :] < D))


@triton.jit
def _dcanon(X, R, W, START, DY, DX, DW, N, T: tl.constexpr, D: tl.constexpr,
            PAD: tl.constexpr, M: tl.constexpr):
    # Input j only contributes to outputs j..j+3 within the same document.
    # A second reduction finishes the channel sums without atomics.
    block = tl.program_id(0)
    row = block*M + tl.arange(0, M)
    col = tl.arange(0, PAD)
    offset = row[:, None]*D + col[None, :]
    valid = (row[:, None] < N) & (col[None, :] < D)
    scale = tl.load(R + row, row < N, 0.)
    z = tl.load(X + offset, valid, 0.) * scale[:, None]
    dz = tl.full((M, PAD), 0., tl.float32)
    for k in tl.static_range(4):
        start = tl.load(START + row+k, row+k < N, T)
        in_doc = (row+k) % T >= start+k
        dy = tl.load(DY + offset+k*D, valid & in_doc[:, None], 0.).to(tl.float32)
        dz += dy * tl.load(W + k*D + col, col < D, 0.)[None, :]
        tl.store(DW + (block*4+k)*D + col, tl.sum(dy*z, 0), col < D)
    proj = tl.sum(dz*z, 1)/D
    tl.store(DX + offset, (dz - z*proj[:, None])*scale[:, None], valid)


class _Canon(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, starts):
        x, starts = x.contiguous(), starts.contiguous()
        n, t, d = starts.numel(), starts.size(1), x.size(-1)
        m, pad = 8, triton.next_power_of_2(d)
        r = x.new_empty(n, dtype=torch.float32)
        y = torch.empty_like(x)
        grid = (triton.cdiv(n, m),)
        _inv_rms[grid](x, r, n, d, pad, m)
        _canon[grid](x, r, weight, starts, y, n, t, d, pad, m)
        ctx.save_for_backward(x, r, weight, starts)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, r, weight, starts = ctx.saved_tensors
        n, t, d = starts.numel(), starts.size(1), x.size(-1)
        m, pad = 8, triton.next_power_of_2(d)
        grid = (triton.cdiv(n, m),)
        dx = torch.empty_like(x)
        dw = x.new_empty((grid[0], 4, d), dtype=torch.float32)
        _dcanon[grid](x, r, weight, starts, dy.contiguous(), dx, dw, n, t, d, pad, m)
        return dx, dw.sum(0), None


canon = _Canon.apply


@triton.jit
def _gather2(X, SLOTS, W, OUT, D: tl.constexpr, PAD: tl.constexpr, WEIGHTED: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, PAD)
    a = tl.load(SLOTS + 2*row)
    b = tl.load(SLOTS + 2*row+1)
    x = tl.load(X + a*D + col, col < D, 0.).to(tl.float32)
    y = tl.load(X + b*D + col, col < D, 0.).to(tl.float32)
    if WEIGHTED:
        x *= tl.load(W + 2*row)
        y *= tl.load(W + 2*row+1)
    tl.store(OUT + row*D + col, x+y, col < D)


@triton.jit
def _dcombine(X, SLOTS, W, DY, DX, DW, D: tl.constexpr, PAD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, PAD)
    dy = tl.load(DY + row*D + col, col < D, 0.).to(tl.float32)
    for k in tl.static_range(2):
        i = 2*row+k
        slot = tl.load(SLOTS + i)
        w = tl.load(W + i)
        x = tl.load(X + slot*D + col, col < D, 0.).to(tl.float32)
        tl.store(DX + slot*D + col, dy*w, col < D)
        tl.store(DW + i, tl.sum(dy*x, 0))


class _Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, order, slots):
        ctx.save_for_backward(slots)
        return x.index_select(0, order.int() >> 1)

    @staticmethod
    def backward(ctx, dy):
        # The inverse permutation identifies both contributions to each token.
        slots, = ctx.saved_tensors
        n, d = dy.size(0)//2, dy.size(1)
        dx = dy.new_empty(n, d)
        _gather2[(n,)](dy.contiguous(), slots, slots, dx, d, triton.next_power_of_2(d),
                       False, num_warps=2)
        return dx, None, None


def dispatch(x, order):
    ids = torch.arange(order.numel(), device=x.device, dtype=torch.int32)
    slots = torch.empty_like(ids).scatter_(0, order, ids)
    return _Dispatch.apply(x, order, slots), slots


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, slots, weights):
        # Results stay in expert order until the final sum.
        x, weights = x.contiguous(), weights.contiguous()
        n, d = weights.size(0), x.size(1)
        out = x.new_empty(n, d)
        _gather2[(n,)](x, slots, weights, out, d, triton.next_power_of_2(d), True, num_warps=2)
        ctx.save_for_backward(x, slots, weights)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, slots, weights = ctx.saved_tensors
        n, d = dy.shape
        dx, dw = torch.empty_like(x), torch.empty_like(weights)
        _dcombine[(n,)](x, slots, weights, dy.contiguous(), dx, dw, d,
                        triton.next_power_of_2(d), num_warps=2)
        return dx, None, dw


combine = _Combine.apply


@triton.jit
def _relu2(X, DY, OUT, N, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    positive = tl.maximum(tl.load(X + i, i < N, 0.).to(tl.float32), 0.)
    if BACKWARD:
        result = 2.*positive*tl.load(DY + i, i < N, 0.).to(tl.float32)
    else:
        result = positive*positive
    tl.store(OUT + i, result, i < N)


class _Relu2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        _relu2[(triton.cdiv(x.numel(), 1024),)](x, x, y, x.numel(), False, 1024)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        dx = torch.empty_like(x)
        _relu2[(triton.cdiv(x.numel(), 1024),)](x, dy.contiguous(), dx, x.numel(), True, 1024)
        return dx


relu2 = _Relu2.apply


@triton.jit
def _ce(X, Y, CE, Z, V: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, V)
    a = tl.load(X + row*V + col).to(tl.float32)
    m = tl.max(a, 0)
    lse = m + tl.log(tl.sum(tl.exp(a-m), 0))
    y = tl.load(Y + row)
    tl.store(CE + row, lse - tl.load(X + row*V + y).to(tl.float32))
    tl.store(Z + row, lse)


@triton.jit
def _dce(X, Y, Z, DC, DZ, DX, V: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, V)
    a = tl.load(X + row*V + col).to(tl.float32)
    dc = tl.load(DC + row)
    dz = tl.load(DZ + row)
    p = tl.exp(a - tl.load(Z + row))
    dx = (dc + dz)*p - tl.where(col == tl.load(Y + row), dc, 0.)
    tl.store(DX + row*V + col, dx)


class _CrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        size = logits.size(-1)
        if size != triton.next_power_of_2(size):
            raise ValueError("The vocabulary kernel requires a power-of-two vocabulary size")
        x, y = logits.contiguous(), targets.contiguous()
        ce = torch.empty_like(y, dtype=torch.float32)
        z = torch.empty_like(ce)
        _ce[(y.numel(),)](x, y, ce, z, size, num_warps=8)
        ctx.save_for_backward(x, y, z)
        return ce, z

    @staticmethod
    def backward(ctx, dc, dz):
        x, y, z = ctx.saved_tensors
        dx = torch.empty_like(x)
        _dce[(y.numel(),)](x, y, z, dc.contiguous(), dz.contiguous(), dx,
                           x.size(-1), num_warps=8)
        return dx, None


cross_entropy = _CrossEntropy.apply


@triton.jit
def _copy(X, IDS, Y, START, HIT, NULL, LSE, SCALE: tl.constexpr, T: tl.constexpr,
          PAD: tl.constexpr):
    row = tl.program_id(0)
    i = row % T
    j = tl.arange(0, PAD)
    valid = (j >= tl.load(START + row)) & (j <= i)
    scores = tl.load(X + row*T + j, valid, -float("inf")).to(tl.float32)*SCALE
    # The null key has logit zero. Its probability goes back to the generator.
    peak = tl.maximum(tl.max(scores, 0), 0.)
    p = tl.exp(scores-peak)
    abstain = tl.exp(-peak)
    denom = tl.sum(p, 0) + abstain
    same = tl.load(IDS + row-i+j, valid, -1) == tl.load(Y + row)
    tl.store(HIT + row, tl.sum(tl.where(same, p, 0.), 0)/denom)
    tl.store(NULL + row, abstain/denom)
    tl.store(LSE + row, peak + tl.log(denom))


@triton.jit
def _dcopy(X, IDS, Y, START, HIT, NULL, LSE, DH, DN, DX, SCALE: tl.constexpr,
           T: tl.constexpr, PAD: tl.constexpr):
    row = tl.program_id(0)
    i = row % T
    j = tl.arange(0, PAD)
    valid = (j >= tl.load(START + row)) & (j <= i)
    scores = tl.load(X + row*T + j, valid, -float("inf")).to(tl.float32)*SCALE
    p = tl.exp(scores - tl.load(LSE + row))
    same = tl.load(IDS + row-i+j, valid, -1) == tl.load(Y + row)
    dh = tl.load(DH + row)
    center = dh*tl.load(HIT + row) + tl.load(DN + row)*tl.load(NULL + row)
    tl.store(DX + row*T + j, SCALE*p*(tl.where(same, dh, 0.)-center), j < T)


class _CopyMass(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, ids, y, starts, scale):
        t = ids.size(1)
        x, ids, y, starts = (v.contiguous() for v in (scores, ids, y, starts))
        hit = torch.empty_like(ids, dtype=torch.float32)
        null, lse = torch.empty_like(hit), torch.empty_like(hit)
        _copy[(ids.numel(),)](x, ids, y, starts, hit, null, lse, scale,
                              t, triton.next_power_of_2(t))
        ctx.save_for_backward(x, ids, y, starts, hit, null, lse)
        ctx.scale = scale
        return hit, null

    @staticmethod
    def backward(ctx, dh, dn):
        x, ids, y, starts, hit, null, lse = ctx.saved_tensors
        dx = torch.empty_like(x)
        t = ids.size(1)
        _dcopy[(ids.numel(),)](x, ids, y, starts, hit, null, lse, dh.contiguous(),
                               dn.contiguous(), dx, ctx.scale, t, triton.next_power_of_2(t))
        return dx, None, None, None, None


copy_mass = _CopyMass.apply


@triton.jit
def _suffix(IDS, Y, START, MASS, CLUES, T: tl.constexpr, PAD: tl.constexpr):
    row = tl.program_id(0)
    i = row % T
    base = row - i
    j = tl.arange(0, PAD)
    first = tl.load(START + row)
    alive = (j >= first) & (j < i)
    length = tl.full((PAD,), 0, tl.int32)
    # Read only surviving positions. No B×T×T table or hash collisions.
    for k in tl.static_range(16):
        last = tl.load(IDS + row-k, i-k >= first, -1)
        alive = alive & (j-k >= first)
        token = tl.load(IDS + base+j-k, alive, -2)
        alive = alive & (last == token)
        length += alive.to(tl.int32)
    longest = tl.max(length, 0)
    match = length > 0
    w = tl.exp2(2. * length) / tl.sqrt(1. + tl.maximum(i-j, 0)*.125)
    w = tl.where(match, w, 0.)
    denom = tl.maximum(tl.sum(w, 0), 1.e-20)
    # Compare squared weights in integer space so rsqrt rounding cannot break ties.
    gap = longest - length
    cost = tl.where(gap == 0, 8+i-j, 16*(8+i-j))
    best = tl.argmin(tl.where(match & (gap <= 1), cost, 1073741824), 0)
    nxt = tl.load(IDS + base+j+1, match, -1)
    top = tl.load(IDS + base+best+1, longest > 0, -2)
    agree = tl.sum(tl.where(nxt == top, w, 0.), 0) / denom
    freq = tl.sum(((length == longest) & match).to(tl.int32), 0)
    tl.store(CLUES + row*5, tl.log(1. + longest))
    tl.store(CLUES + row*5+1, tl.log(1. + freq))
    tl.store(CLUES + row*5+2, tl.max(w, 0)/denom)
    tl.store(CLUES + row*5+3, agree)
    tl.store(CLUES + row*5+4, tl.where(longest > 0, tl.log(1. + i-best)/7., 0.))
    # Only the loss uses the target. All mixture features are causal.
    tl.store(MASS + row, tl.sum(tl.where(nxt == tl.load(Y + row), w, 0.), 0)/denom)


def suffix(ids, targets, starts):
    mass = torch.empty(ids.shape, device=ids.device, dtype=torch.float32)
    clues = torch.empty((*ids.shape, 5), device=ids.device, dtype=torch.float32)
    t = ids.size(1)
    _suffix[(ids.numel(),)](ids.contiguous(), targets.contiguous(), starts.contiguous(),
                            mass, clues, t, triton.next_power_of_2(t))
    return mass, clues
