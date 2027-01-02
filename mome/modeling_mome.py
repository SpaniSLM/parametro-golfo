"""Minigolfo GPT with routed value memories. No KV cache or external kernels."""

import hashlib
import math
import shutil
from pathlib import Path
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel, PreTrainedTokenizerFast
from transformers.modeling_outputs import CausalLMOutput

from .configuration_mome import MoMEGolfoConfig

TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"


def layout(ids, attention_mask, eos, need_mask):
    """EOS is the prefix of the next document, including at a window boundary."""
    index = torch.arange(ids.size(1), device=ids.device)
    if attention_mask is not None and attention_mask.shape != ids.shape:
        raise ValueError("Expected attention_mask with the same shape as input_ids")
    valid = torch.ones_like(ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
    starts = valid & ids.eq(eos) if eos is not None else torch.zeros_like(valid)
    positions = (valid.long().cumsum(-1) - 1).clamp_min(0)
    positions = positions - (positions * starts).cummax(-1).values
    allow = None
    if need_mask or attention_mask is not None or eos is not None:
        docs = starts.long().cumsum(-1)
        allow = (index[:, None] >= index[None, :]) & valid[:, None, :]
        allow = allow & (docs[:, :, None] == docs[:, None, :])
        # A harmless self edge keeps padded query rows finite in softmax.
        allow = allow | (~valid[:, :, None] & (index[:, None] == index[None, :]))
    return positions, valid, allow


def bigram_hash(ids, valid, buckets, eos):
    """nanochat's two-prime hash, reserving the last row for missing history."""
    prev = F.pad(ids[:, :-1], (1, 0), value=eos)
    boundary = ~valid | ~F.pad(valid[:, :-1], (1, 0)) | ids.eq(eos) | prev.eq(eos)
    keys = ((36313 * ids) ^ (27191 * prev)) % (buckets - 1)
    return keys.masked_fill(boundary, buckets - 1)


def dual_primes(buckets, vocab):
    """Split the bigram row budget around two nearby coprime moduli."""

    def prime(n):
        return n >= 2 and all(n % i for i in range(2, math.isqrt(n) + 1))

    p = max(3, vocab, buckets // 2)
    while not prime(p):
        p -= 1
    q = max(p + 1, (vocab**2 + p - 1) // p)
    while not prime(q):
        q += 1
    return p, q


def dual_hash(ids, valid, eos, vocab, primes):
    """Two distinct prime residues of a base-V bigram, plus a sentinel each.

    Equality at both addresses implies equality modulo p*q >= V**2 by CRT.
    Individual rows are still shared. No claim of unique sums or unique trigrams.
    """
    prev = F.pad(ids[:, :-1], (1, 0), value=eos)
    ok = valid & F.pad(valid[:, :-1], (1, 0)) & ids.ne(eos) & prev.ne(eos)
    code = prev.long() * vocab + ids
    p, q = primes
    return (code % p).masked_fill(~ok, p), (code % q).masked_fill(~ok, q)


def trigram_hash(ids, valid, eos, buckets):
    """Reserve the last row for any incomplete window, including EOS itself."""
    x = ids.long()
    y = F.pad(x, (1, 0), value=eos)[:, :-1]
    z = F.pad(x, (2, 0), value=eos)[:, :-2]
    lexical = valid & ids.ne(eos)
    ok = lexical & F.pad(lexical, (1, 0))[:, :-1] & F.pad(lexical, (2, 0))[:, :-2]
    key = ((36313 * x) ^ (27191 * y) ^ (65537 * z)) % (buckets - 1)
    return key.masked_fill(~ok, buckets - 1)


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def memory_bank(cfg, rows, slots):
    bank = nn.Parameter(torch.empty(rows, slots, cfg.head_dim))
    bound = cfg.memory_init or (3 / cfg.hidden_size) ** 0.5
    nn.init.uniform_(bank, -bound, bound)
    return bank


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


class MoMEValueBlock(nn.Module):
    """One shared slot bank across KV heads, independently routed per head."""

    def __init__(self, cfg, *, bigram=False, trigram=False):
        super().__init__()
        self.heads = cfg.num_key_value_heads
        self.slots = cfg.bigram_slots if bigram else cfg.mome_slots
        self.topk = cfg.bigram_topk if bigram else cfg.mome_topk
        if trigram:
            self.slots = cfg.trigram_slots
            self.topk = min(self.slots, cfg.bigram_topk)
        self.shared_slot = cfg.use_mome_shared_slot
        self.router = nn.Linear(cfg.hidden_size, self.heads * self.slots)
        self.value_gate = nn.Linear(min(32, cfg.hidden_size), self.heads, bias=False)
        for p in (self.router.weight, self.router.bias, self.value_gate.weight):
            nn.init.zeros_(p)
        self.memory = None if bigram else memory_bank(cfg, cfg.vocab_size, self.slots + self.shared_slot)

    def forward(self, h, ids, bank=None):
        bank = self.memory if bank is None else bank
        scores = self.router(h).float().unflatten(-1, (self.heads, self.slots)).sigmoid()
        weights, chosen = scores.topk(self.topk, dim=-1, sorted=False)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-10)
        if self.shared_slot:
            # The last slot is outside top-k and always has weight one.
            chosen = torch.cat((chosen, torch.full_like(chosen[..., :1], self.slots)), -1)
            weights = torch.cat((weights, torch.ones_like(weights[..., :1])), -1)
        index = ids[..., None, None] * bank.size(1) + chosen
        gamma = 2 * self.value_gate(h[..., : self.value_gate.in_features]).float().sigmoid()
        return self.mix(bank, index, weights, gamma)

    @staticmethod
    def mix(bank, index, weights, gamma):
        selected = F.embedding(index, bank.flatten(0, 1))
        return (weights[..., None] * selected).sum(-2) * gamma[..., None]


class SharedSlotReader(MoMEValueBlock):
    """Keep the wider stride when a training installer replaces routed-only readers."""

    def forward(self, h, ids, bank=None):
        return super().forward(h, ids, bank)


class BigramMoMEBlock(MoMEValueBlock):
    """The parent model owns a single network-wide bank for all bigram layers."""

    def __init__(self, cfg):
        super().__init__(cfg, bigram=True)


class CanonConv(nn.Module):
    """Residual depthwise causal convolution with a per-token mask on each tap."""

    def __init__(self, width, kernel):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(kernel, width))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, h, positions, valid):
        out = h + self.weight[0] * h
        for lag in range(1, len(self.weight)):
            past = F.pad(h, (0, 0, lag, 0))[:, : h.size(1)]
            ok = valid & (positions >= lag) & F.pad(valid, (lag, 0))[:, : h.size(1)]
            out = out + past * self.weight[lag] * ok.unsqueeze(-1)
        return out


def _row_linear(x, weight):
    # A variable number of tokens can select an expert. Use identical dot
    # products per row so the CPU GEMM reduction order cannot depend on the
    # routes of future tokens. expand creates a view of the expert weights.
    return torch.bmm(x.unsqueeze(1), weight.mT.expand(x.size(0), -1, -1)).squeeze(1)


def _moe_exact_dispatch(x_flat, topk_idx, topk_w, w1, w2, *, rowwise=False):
    """Exact unpadded sparse expert execution (CPU, eval, and exact FlopCounterMode)."""
    n, d = x_flat.shape
    e_cnt = w1.size(0)
    k = topk_idx.size(1)
    linear = _row_linear if rowwise else F.linear
    out = x_flat.new_zeros((n, d))
    flat_e = topk_idx.reshape(-1)
    flat_w = topk_w.reshape(-1).to(x_flat.dtype)
    src_tok = torch.arange(n, device=x_flat.device).repeat_interleave(k)
    for e in range(e_cnt):
        sel = (flat_e == e).nonzero(as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        tok_e = src_tok.index_select(0, sel)
        xe = x_flat.index_select(0, tok_e)
        he = F.relu(linear(xe, w1[e].to(xe.dtype))).square()
        ye = linear(he, w2[e].to(xe.dtype)) * flat_w.index_select(0, sel).unsqueeze(-1)
        out = out.index_add(0, tok_e, ye.to(out.dtype))
    return out


@torch.compiler.disable
def _moe_bmm_dispatch(x_flat, topk_idx, topk_w, w1, w2):
    """Zero-drop cuBLAS batched GEMM expert dispatch for fast CUDA training."""
    n, d = x_flat.shape
    e_cnt = w1.size(0)
    k = topk_idx.size(1)
    m = n * k
    flat_e = topk_idx.reshape(-1)
    order = flat_e.argsort(stable=True)
    sorted_e = flat_e.index_select(0, order)
    counts = torch.bincount(sorted_e, minlength=e_cnt)
    cap = int(counts.max().item())
    if cap == 0:
        return x_flat.new_zeros((n, d))
    if cap > 4 * max(1, (m + e_cnt - 1) // e_cnt):
        return _moe_exact_dispatch(x_flat, topk_idx, topk_w, w1, w2)
    offsets = counts.cumsum(0) - counts
    pos_in_e = torch.arange(m, device=x_flat.device) - offsets.index_select(0, sorted_e)
    slot = sorted_e * cap + pos_in_e
    src_tok = order // k
    packed = x_flat.new_zeros((e_cnt * cap, d)).index_copy(0, slot, x_flat.index_select(0, src_tok))
    packed = packed.view(e_cnt, cap, d)
    h = F.relu(torch.bmm(packed, w1.to(packed.dtype).mT)).square()
    out_packed = torch.bmm(h, w2.to(h.dtype).mT).view(e_cnt * cap, d)
    gathered = out_packed.index_select(0, slot)
    weighted = gathered * topk_w.reshape(-1).index_select(0, order).unsqueeze(-1).to(gathered.dtype)
    return weighted.new_zeros((n, d)).index_add(0, src_tok, weighted)


class SparseMoEReLU2(nn.Module):
    """Fine-grained ReLU^2 MoE with shared expert and aux-loss-free bias balancing."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.hidden_size
        self.num_experts = e = cfg.num_moe_experts
        self.rowwise_eval = cfg.preset == "mome_ultra_v2"
        self.topk = cfg.moe_topk
        self.expert_dim = cfg.moe_expert_dim
        self.shared_dim = cfg.moe_shared_dim
        self.bias_lr = cfg.moe_bias_lr
        self.router = nn.Linear(d, e, bias=False)
        self.w1 = nn.Parameter(torch.empty(e, self.expert_dim, d))
        self.w2 = nn.Parameter(torch.empty(e, d, self.expert_dim))
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w2, std=0.02 / (2 * cfg.num_hidden_layers) ** 0.5)
        self.shared_up = nn.Linear(d, self.shared_dim, bias=False) if self.shared_dim > 0 else None
        self.shared_down = nn.Linear(self.shared_dim, d, bias=False) if self.shared_dim > 0 else None
        self.register_buffer("router_bias", torch.zeros(e))
        self.register_buffer("_load_accum", torch.zeros(e), persistent=False)

    @torch.no_grad()
    def update_router_bias(self):
        if self.bias_lr <= 0 or self._load_accum.sum() <= 0:
            self._load_accum.zero_()
            return
        mean = self._load_accum.mean()
        self.router_bias.add_(torch.sign(mean - self._load_accum), alpha=self.bias_lr)
        self.router_bias.sub_(self.router_bias.mean()).clamp_(-5.0, 5.0)
        self._load_accum.zero_()

    def forward(self, h, valid):
        out = (
            self.shared_down(F.relu(self.shared_up(h)).square())
            if self.shared_up is not None
            else torch.zeros_like(h)
        )
        logits = self.router(h).float()
        scores = logits.sigmoid()
        select = scores + self.router_bias
        _, topk_idx = select.topk(self.topk, dim=-1, sorted=False)
        topk_w = scores.gather(-1, topk_idx)
        topk_w = topk_w / (topk_w.sum(-1, keepdim=True) + 1e-10)
        x_flat = h.reshape(-1, h.size(-1))
        idx_flat = topk_idx.reshape(-1, self.topk)
        w_flat = topk_w.reshape(-1, self.topk)
        if self.training and h.is_cuda:
            routed = _moe_bmm_dispatch(x_flat, idx_flat, w_flat, self.w1, self.w2)
        else:
            routed = _moe_exact_dispatch(
                x_flat,
                idx_flat,
                w_flat,
                self.w1,
                self.w2,
                rowwise=self.rowwise_eval and not self.training and h.device.type == "cpu",
            )
        aux = None
        if self.training:
            vmask = valid.reshape(-1)
            if vmask.any():
                v_idx = idx_flat[vmask].reshape(-1)
                counts = torch.bincount(v_idx, minlength=self.num_experts).float()
                with torch.no_grad():
                    self._load_accum.add_(counts)
                frac = counts / counts.sum().clamp_min(1.0)
                probs = logits.softmax(-1).reshape(-1, self.num_experts)[vmask].mean(dim=0)
                aux = self.num_experts * (frac * probs).sum()
        return out + routed.view_as(h), aux


@torch.compiler.disable
def _compute_suffix_probs(ids, allow, positions, valid, log_dist, wl, suf_dist_slope, targets):
    t = ids.size(1)
    index = torch.arange(t, device=ids.device)
    strict_allow = allow & (index[:, None] > index[None, :])
    same_prev = valid & (positions > 0)
    step_ok = same_prev[:, :, None] & same_prev[:, None, :]
    m1 = (ids[:, :, None] == ids[:, None, :]) & strict_allow
    m2 = m1 & step_ok & F.pad(m1[:, :-1, :-1], (1, 0, 1, 0), value=False)
    m3 = m2 & step_ok & F.pad(m2[:, :-1, :-1], (1, 0, 1, 0), value=False)
    m4 = m3 & step_ok & F.pad(m3[:, :-1, :-1], (1, 0, 1, 0), value=False)
    has_match = m1.any(dim=-1, keepdim=True)
    suf_scores = (
        wl[..., 0:1] * m1.float()
        + wl[..., 1:2] * m2.float()
        + wl[..., 2:3] * m3.float()
        + wl[..., 3:4] * m4.float()
        - F.softplus(suf_dist_slope.float()) * log_dist
    )
    safe_mask = m1 | (~has_match & (index[:, None] == index[None, :]))
    suf_attn = suf_scores.masked_fill(~safe_mask, -torch.inf).softmax(-1) * has_match.float()
    next_ids = F.pad(ids[:, 1:], (0, 1), value=0)
    if targets is None:
        return has_match, suf_attn, next_ids
    prob_suf = (suf_attn * (next_ids[:, None, :] == targets[..., None])).sum(-1, keepdim=True)
    return has_match, prob_suf, None


class CausalCopyPointerHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.pointer_heads
        self.head_dim = cfg.pointer_dim
        self.use_suffix = cfg.use_suffix_copy
        self.enhanced = self.heads > 1 or self.use_suffix
        total_dim = self.heads * self.head_dim
        self.query = nn.Linear(cfg.hidden_size, total_dim, bias=False)
        self.key = nn.Linear(cfg.hidden_size, total_dim, bias=False)
        if self.enhanced:
            self.head_mix = nn.Linear(cfg.hidden_size, self.heads)
            nn.init.zeros_(self.head_mix.weight)
            nn.init.zeros_(self.head_mix.bias)
            self.dist_slope = nn.Parameter(torch.linspace(-1.0, 0.5, self.heads))
            if self.use_suffix:
                self.suf_len_proj = nn.Linear(cfg.hidden_size, 4)
                nn.init.zeros_(self.suf_len_proj.weight)
                with torch.no_grad():
                    self.suf_len_proj.bias.copy_(torch.tensor([0.0, 1.5, 2.5, 3.5]))
                self.suf_dist_slope = nn.Parameter(torch.tensor(0.0))
                self.gate = nn.Linear(cfg.hidden_size, 3)
                nn.init.zeros_(self.gate.weight)
                with torch.no_grad():
                    self.gate.bias.copy_(torch.tensor([0.0, -3.0, -3.0]))
            else:
                self.gate = nn.Linear(cfg.hidden_size, 1)
                nn.init.zeros_(self.gate.weight)
                nn.init.constant_(self.gate.bias, -3.0)
        else:
            self.gate = nn.Linear(cfg.hidden_size, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -3.0)

    def forward(self, h, logits, ids, allow, positions=None, valid=None, targets=None):
        if not self.enhanced:
            # The current input is visible when predicting the next token.
            scores = self.query(h) @ self.key(h).transpose(1, 2)
            scores = scores.float() * self.query.out_features**-0.5
            copy = scores.masked_fill(~allow, -torch.inf).softmax(-1)
            gate = self.gate(h).float()
            lm = logits.float().log_softmax(-1)
            if targets is None:
                prob = torch.zeros_like(lm).scatter_add_(-1, ids[:, None, :].expand_as(copy), copy)
            else:
                # Training needs only p(y), avoiding a second [B,T,V] allocation.
                lm = lm.gather(-1, targets.unsqueeze(-1))
                prob = (copy * (ids[:, None, :] == targets[..., None])).sum(-1, keepdim=True)
            log_copy = prob.clamp_min(1e-38).log().masked_fill(prob == 0, -torch.inf)
            return torch.logaddexp(lm + F.logsigmoid(-gate), log_copy + F.logsigmoid(gate))

        b, t, _ = h.shape
        dist = (positions[:, :, None] - positions[:, None, :]).clamp_min(0).float()
        log_dist = torch.log1p(dist)
        q = self.query(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)).float() * (self.head_dim**-0.5)
        scores = scores - F.softplus(self.dist_slope)[None, :, None, None] * log_dist[:, None]
        attn = scores.masked_fill(~allow[:, None], -torch.inf).softmax(-1)
        hw = self.head_mix(h).float().softmax(-1).transpose(1, 2).unsqueeze(-1)
        copy = (attn * hw).sum(dim=1)

        lm = logits.float().log_softmax(-1)
        if not self.use_suffix:
            gate = self.gate(h).float()
            if targets is None:
                prob = torch.zeros_like(lm).scatter_add_(-1, ids[:, None, :].expand_as(copy), copy)
            else:
                lm = lm.gather(-1, targets.unsqueeze(-1))
                prob = (copy * (ids[:, None, :] == targets[..., None])).sum(-1, keepdim=True)
            log_copy = prob.clamp_min(1e-38).log().masked_fill(prob == 0, -torch.inf)
            return torch.logaddexp(lm + F.logsigmoid(-gate), log_copy + F.logsigmoid(gate))

        wl = self.suf_len_proj(h).float()
        suffix_probs = getattr(self, "suffix_probs", _compute_suffix_probs)
        has_match, suf_out, next_ids = suffix_probs(
            ids, allow, positions, valid, log_dist, wl, self.suf_dist_slope, targets
        )
        if targets is None:
            prob_ptr = torch.zeros_like(lm).scatter_add_(-1, ids[:, None, :].expand_as(copy), copy)
            prob_suf = torch.zeros_like(lm).scatter_add_(-1, next_ids[:, None, :].expand_as(suf_out), suf_out)
        else:
            lm = lm.gather(-1, targets.unsqueeze(-1))
            prob_ptr = (copy * (ids[:, None, :] == targets[..., None])).sum(-1, keepdim=True)
            prob_suf = suf_out
        log_ptr = prob_ptr.clamp_min(1e-38).log().masked_fill(prob_ptr == 0, -torch.inf)
        log_suf = prob_suf.clamp_min(1e-38).log().masked_fill(prob_suf == 0, -torch.inf)
        gate_logits = self.gate(h).float()
        g2 = gate_logits[..., 2:3].masked_fill(~has_match, -torch.inf)
        log_g = torch.cat((gate_logits[..., :2], g2), dim=-1).log_softmax(-1)
        mix = torch.logaddexp(lm + log_g[..., 0:1], log_ptr + log_g[..., 1:2])
        suf_term = torch.where(has_match, log_suf + log_g[..., 2:3], torch.full_like(log_suf, -torch.inf))
        return torch.logaddexp(mix, suf_term)


@torch.compiler.disable
def suffix_lengths(ids, allow, valid, max_order=8):
    """Exact capped suffix lengths for query t and earlier end s, zero elsewhere.

    Double the known span on each diagonal. Only a full match of the current
    span can extend into the previous span. The EOS prefix is unique within
    each document, so a strict equal pair can never straddle its boundary.
    """
    if not 1 <= max_order <= 255:
        raise ValueError("max_order must fit in a positive byte")
    match = ids[:, :, None].eq(ids[:, None, :])
    match &= allow.tril(-1)
    match &= valid[:, :, None]
    lengths = match.to(torch.uint8)
    span = 1
    while span < min(max_order, ids.size(1)):
        current = lengths[:, span:, span:]
        previous = lengths[:, :-span, :-span]
        # Cap before adding, including the final 128 + 128 byte overflow.
        if 2 * span > max_order:
            previous = previous.clamp_max(max_order - span)
        current.copy_(torch.where(current == span, current + previous, current))
        span *= 2
    return lengths


class CausalROSAReader(nn.Module):
    """Read the most recent continuation of the longest matching suffix."""

    def __init__(self, d, max_order=8):
        super().__init__()
        if not 1 <= max_order <= 255:
            raise ValueError("Expected max_order in [1, 255]")
        self.max_order = max_order
        self.length_gate = nn.Parameter(torch.zeros(max_order + 1, d))
        self.recency_gate = nn.Parameter(torch.zeros(d))

    def forward(self, x, ids, emb_weight, allow, positions, valid, *, lengths=None):
        """Shared lengths must be capped at exactly this reader's max_order."""
        if lengths is None:
            lengths = suffix_lengths(ids, allow, valid, self.max_order)
        # max returns the first tie, so search from the right. With no match
        # gather the query itself and set its residual to exactly zero.
        order, reverse_index = lengths.flip(-1).max(-1)
        query = torch.arange(ids.size(1), device=ids.device)
        source = torch.where(order > 0, ids.size(1) - reverse_index, query)
        token = ids.gather(1, source)
        distance = positions - positions.gather(1, source) + 1
        gate = F.embedding(order.long(), self.length_gate)
        gate = gate + distance.float().log1p().unsqueeze(-1) * self.recency_gate
        gate = gate.tanh() * (order > 0).unsqueeze(-1)
        return x + (gate * F.embedding(token, emb_weight)).to(x.dtype)


def _log_frequency(ids, allow, valid):
    """[b,t,s] = log(1 + count of ids[s] in its document through t).

    Count along the contiguous time axis before transposing. Symmetrizing
    the document mask includes occurrences *before* s, even for s == t.
    """
    same = ids[:, :, None].eq(ids[:, None, :])
    same &= allow | allow.mT
    same &= valid[:, None, :]
    return same.cumsum(-1, dtype=torch.float32).log1p_().mT


class _TargetLogProb(torch.autograd.Function):
    """Row-tiled LM log-softmax + gather, recomputing probabilities in backward.

    Saving the supplied logits by reference avoids retaining a second [B,T,V]
    log-softmax. Only the required logits gradient has that shape in backward.
    """

    @staticmethod
    def forward(ctx, logits, targets):
        ctx.save_for_backward(logits, targets)
        ctx.rows = min(1024, (targets.numel() + 1) // 2)
        chunks = logits.flatten(0, 1).split(ctx.rows)
        labels = targets.reshape(-1, 1).split(ctx.rows)
        values = [z.float().log_softmax(-1).gather(1, y) for z, y in zip(chunks, labels)]
        return torch.cat(values).view(*targets.shape, 1)

    @staticmethod
    def backward(ctx, grad):
        logits, targets = ctx.saved_tensors
        result = torch.empty_like(logits, memory_format=torch.contiguous_format)
        rows = ctx.rows
        for z, y, g, out in zip(
            logits.flatten(0, 1).split(rows),
            targets.reshape(-1, 1).split(rows),
            grad.reshape(-1, 1).split(rows),
            result.flatten(0, 1).split(rows),
        ):
            delta = z.float().softmax(-1).neg_()
            delta.scatter_add_(1, y, torch.ones_like(g))
            out.copy_(delta.mul_(g))
        return result, None


@torch.compiler.disable
def _target_log_prob(logits, targets):
    return _TargetLogProb.apply(logits, targets)


def _attention(scores, mask):
    # A finite sentinel gives uniform rows when the entire branch is absent.
    # Their gate is exactly zero, including in the backward pass.
    return scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1)


class AdaptiveMultiBranchHead(nn.Module):
    """LM, four unigram heads, two neural induction heads, and exact 1..6-grams."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.hidden_size
        self.head_dim = cfg.pointer_dim
        self.qk = nn.Linear(d, 2 * 6 * self.head_dim, bias=False)
        self.head_mix = nn.Linear(d, 6)
        self.gate = nn.Linear(d, 4)
        self.order_scores = nn.Linear(d, 6)
        self.dist_slope = nn.Parameter(torch.tensor([-1.5, -0.5, 0.0, 0.5, -1.0, 0.5]))
        self.freq_slope = nn.Parameter(torch.tensor([-0.5, 0.0, 0.25, 0.5]))
        self.suffix_slope = nn.Parameter(torch.tensor(0.0))
        for layer in (self.head_mix, self.gate, self.order_scores):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.head_mix.bias)
        with torch.no_grad():
            self.gate.bias.copy_(torch.tensor([0.0, -3.0, -3.0, -3.0]))
            self.order_scores.bias.copy_(torch.tensor([0.0, 1.5, 3.0, 4.5, 6.0, 7.5]))

    def _pointer(self, q, k, mask, weights, slope, log_dist, frequency=None):
        scores = (q @ k.mT).float() * self.head_dim**-0.5
        scores = torch.addcmul(scores, -F.softplus(slope.float())[None, :, None, None], log_dist)
        if frequency is not None:
            scores = torch.addcmul(scores, self.freq_slope.float()[None, :, None, None], frequency[:, None])
        attn = _attention(scores, mask[:, None])
        mix = weights.softmax(-1).transpose(1, 2).unsqueeze(-1)
        return (attn * mix).sum(1)

    def forward(self, h, lm_logits, ids, allow, positions, valid, targets=None, *, lengths=None):
        """Return [B,T,V] or [B,T,1] log probabilities, as in the MoME pointer.

        Use right/left padded sequences. Shared suffix lengths require cap >= 6.
        """
        if lengths is None:
            lengths = suffix_lengths(ids, allow, valid, 6)
        exact = lengths > 0
        has_match = exact.any(-1)
        can_induce = valid & (positions > 0)
        strict = allow.tril(-1) & can_induce[:, :, None]
        available = torch.stack((torch.ones_like(valid), valid, can_induce, has_match), -1)
        log_gate = self.gate(h).float().masked_fill(~available, -torch.inf).log_softmax(-1)
        _, unigram, induction, suffix = log_gate.exp().split(1, -1)

        # Distance is independent of the batch for contiguous left/right padding.
        t = torch.arange(ids.size(1), device=ids.device, dtype=torch.float32)
        log_dist = (t[:, None] - t).clamp_min_(0).log1p_()
        q, k = self.qk(h).unflatten(-1, (2, 6, self.head_dim)).unbind(2)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        weights = self.head_mix(h).float()
        copy = self._pointer(
            q[:, :4],
            k[:, :4],
            allow,
            weights[..., :4],
            self.dist_slope[:4],
            log_dist,
            _log_frequency(ids, allow, valid),
        )
        fuzzy = self._pointer(q[:, 4:], k[:, 4:], strict, weights[..., 4:], self.dist_slope[4:], log_dist)

        # Order n scores all continuations whose longest matching suffix is n.
        # This is equivalent to cumulative per-order bonuses, with one gather.
        order_scores = F.pad(self.order_scores(h).float(), (1, 0))
        scores = order_scores.gather(-1, lengths.clamp_max(6).long())
        scores = scores - F.softplus(self.suffix_slope.float()) * log_dist
        continuation = fuzzy * induction + _attention(scores, exact) * suffix

        # Shift probabilities, not token ids. All three branches now point at
        # ids[s], requiring only one scatter (or a row reduction in training).
        mass = copy * unigram + F.pad(continuation[:, :, :-1], (1, 0))
        if targets is None:
            lm = lm_logits.float().log_softmax(-1)
            prob = torch.zeros_like(lm).scatter_add_(-1, ids[:, None, :].expand_as(mass), mass)
        else:
            lm = _target_log_prob(lm_logits, targets)
            prob = (mass * ids[:, None, :].eq(targets[:, :, None])).sum(-1, keepdim=True)
        log_copy = prob.clamp_min(torch.finfo(prob.dtype).tiny).log().masked_fill(prob == 0, -torch.inf)
        return torch.logaddexp(lm + log_gate[..., :1], log_copy)


class SplineSharedMoE(nn.Module):
    """Keep the shared activation independent of the routed dispatch kernel."""

    def __init__(self, moe):
        super().__init__()
        self.moe = moe
        self.up, self.down = moe.shared_up, moe.shared_down
        moe.shared_up = moe.shared_down = None
        self.spline = QuadraticSplineKAN(moe.shared_dim)

    def forward(self, h, valid):
        shared = self.down(self.spline(self.up(h)))
        routed, aux = self.moe(h, valid)
        return shared + routed, aux


class Block(nn.Module):
    def __init__(self, cfg, i):
        super().__init__()
        d, mid = cfg.hidden_size, cfg.intermediate_size
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_width = self.heads * self.head_dim
        self.kv_width = self.kv_heads * self.head_dim
        self.modern = cfg.modern
        norm = nn.RMSNorm if self.modern else nn.LayerNorm
        self.ln1, self.ln2 = norm(d, eps=1e-5), norm(d, eps=1e-5)
        self.qkv = nn.Linear(d, self.q_width + 2 * self.kv_width, bias=not self.modern)
        self.proj = nn.Linear(self.q_width, d, bias=not self.modern)
        if cfg.num_moe_experts > 0:
            self.moe = SparseMoEReLU2(cfg)
            if cfg.use_shared_spline and cfg.moe_shared_dim:
                self.moe = SplineSharedMoE(self.moe)
            self.up = self.down = self.ff_gate = None
        else:
            self.moe = None
            self.up = nn.Linear(d, mid, bias=not self.modern)
            self.down = nn.Linear(mid, d, bias=not self.modern)
            if self.modern:
                self.ff_gate = nn.Linear(d, mid, bias=False)
        self.qk_norm = cfg.use_qk_norm
        self.gated_per_head = cfg.gated_attention_per_head
        if cfg.use_gated_attention:
            g_out = self.heads if self.gated_per_head else self.q_width
            self.g_proj = nn.Linear(d, g_out, bias=False)
        else:
            self.g_proj = None
        self.canon = CanonConv(d, cfg.canon_kernel) if cfg.use_canon else None
        self.x0_mix = (
            nn.Parameter(torch.zeros(())) if i and cfg.use_x0 and not cfg.use_resid_lambdas else None
        )
        has_memory = i in cfg.mome_layers or i in cfg.bigram_layers
        self.key_mix = nn.Parameter(torch.zeros(self.kv_heads)) if cfg.use_mome_kv and has_memory else None
        self.xsa = cfg.xsa_mode == "all" or (
            cfg.xsa_mode == "bigram_only" and i in cfg.bigram_layers and i not in cfg.mome_layers
        )
        self.v0_mix = nn.Parameter(torch.zeros(())) if i and cfg.use_v0 else None
        self.skip = (
            nn.Parameter(torch.tensor(0.1))
            if cfg.use_unet and i >= (cfg.num_hidden_layers + 1) // 2
            else None
        )
        self.mome = self.bigram = self.second = self.trigram = None

    def forward(self, x, x0, v0, ids, tables, positions, valid, mask, cos, sin):
        b, t, _ = x.shape
        if self.x0_mix is not None:
            x = x + self.x0_mix * x0
        h = self.ln1(x)
        if self.canon is not None:
            h = self.canon(h, positions, valid)
        q, k, v = (
            z.view(b, t, -1, self.head_dim)
            for z in self.qkv(h).split((self.q_width, self.kv_width, self.kv_width), dim=-1)
        )
        if self.v0_mix is not None:
            v = v + self.v0_mix.to(v.dtype) * v0
        if self.mome is not None:
            memory = self.mome(h, ids).to(v.dtype)
            v = v + memory
            if self.key_mix is not None:
                k = k + self.key_mix.tanh().to(k.dtype)[:, None] * memory
        if self.bigram is not None:
            memory = self.bigram(h, *tables[0])
            count = 1
            if self.second is not None:
                memory = memory + self.second(h, *tables[1])
                count += 1
            if self.trigram is not None:
                memory = memory + self.trigram(h, *tables[-1])
                count += 1
            if count > 1:
                memory = memory / math.sqrt(count)
            memory = memory.to(v.dtype)
            v = v + memory
            if self.key_mix is not None:
                k = k + self.key_mix.tanh().to(k.dtype)[:, None] * memory
        if self.qk_norm:
            q, k = (F.rms_norm(z, (self.head_dim,), eps=1e-6) for z in (q, k))
        q, k = (rotate(z.transpose(1, 2), cos, sin).to(v.dtype) for z in (q, k))
        values = v.transpose(1, 2)
        if self.kv_heads != self.heads:
            repeat = self.heads // self.kv_heads
            k, values = (z.repeat_interleave(repeat, dim=1) for z in (k, values))
        a = F.scaled_dot_product_attention(q, k, values, attn_mask=mask, is_causal=mask is None)
        if self.xsa:
            # Remove the current token's value component before gating each head.
            af, vf = a.float(), values.float()
            scale = (af * vf).sum(-1, keepdim=True) / vf.square().sum(-1, keepdim=True).clamp_min(1e-12)
            a = (af - scale * vf).to(a.dtype)
        a = a.transpose(1, 2)
        if self.g_proj is not None:
            if self.gated_per_head:
                a = a * self.g_proj(h).sigmoid().unsqueeze(-1)
                a = a.reshape(b, t, self.q_width)
            else:
                a = a.reshape(b, t, self.q_width) * self.g_proj(h).sigmoid()
        else:
            a = a.reshape(b, t, self.q_width)
        x = x + self.proj(a)
        h = self.ln2(x)
        aux = None
        if self.moe is not None:
            ff, aux = self.moe(h, valid)
            return x + ff, v, aux
        z = F.silu(self.ff_gate(h)) * self.up(h) if self.modern else F.gelu(self.up(h))
        return x + self.down(z), v, aux


class MoMEGolfoForCausalLM(PreTrainedModel):
    config_class = MoMEGolfoConfig
    _no_split_modules: ClassVar = ["Block"]

    def __init__(self, config):
        super().__init__(config)
        cfg = config
        self.emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.num_hidden_layers))
        self.ln = (nn.RMSNorm if cfg.modern else nn.LayerNorm)(cfg.hidden_size, eps=1e-5)
        self.post_init()
        for name, p in self.named_parameters():
            if name.endswith((".proj.weight", ".down.weight", ".moe.shared_down.weight")):
                nn.init.normal_(p, std=0.02 / (2 * cfg.num_hidden_layers) ** 0.5)
        # Construct extras last to preserve the same seeded backbone across ablations.
        # Training constructs on CPU. Keep the memory draws identical with and without a pointer.
        with torch.random.fork_rng(devices=[]):
            head = AdaptiveMultiBranchHead if cfg.use_adaptive_head else CausalCopyPointerHead
            self.pointer = head(cfg) if cfg.use_pointer_head else None
            self.smear = SmearGate(cfg.hidden_size) if cfg.use_smear_gate else None
            self.rosa = CausalROSAReader(cfg.hidden_size) if cfg.use_rosa else None
        self.resid_lambdas = self.x0_lambdas = None
        if cfg.use_resid_lambdas:
            self.resid_lambdas = nn.Parameter(torch.ones(cfg.num_hidden_layers))
            self.x0_lambdas = nn.Parameter(torch.zeros(cfg.num_hidden_layers))
        reader = SharedSlotReader if cfg.use_mome_shared_slot else MoMEValueBlock
        for i in cfg.mome_layers:
            self.blocks[i].mome = reader(cfg)
        self.primes = None
        self.bigram_memory = self.second_memory = self.trigram_memory = None
        if cfg.bigram_layers:
            slots = cfg.bigram_slots + cfg.use_mome_shared_slot
            if cfg.use_dual_bigram:
                self.primes = dual_primes(cfg.bigram_buckets, cfg.vocab_size)
                self.bigram_memory = memory_bank(cfg, self.primes[0] + 1, slots)
                self.second_memory = memory_bank(cfg, self.primes[1] + 1, slots)
            else:
                self.bigram_memory = memory_bank(cfg, cfg.bigram_buckets, slots)
            if cfg.trigram_layers:
                self.trigram_memory = memory_bank(
                    cfg, cfg.trigram_buckets, cfg.trigram_slots + cfg.use_mome_shared_slot
                )
        for i in cfg.bigram_layers:
            block = self.blocks[i]
            block.bigram = reader(cfg, bigram=True) if cfg.use_mome_shared_slot else BigramMoMEBlock(cfg)
            if self.primes:
                block.second = reader(cfg, bigram=True)
            if i in cfg.trigram_layers:
                block.trigram = reader(cfg, bigram=True, trigram=True)

    def _memory_tables(self, ids, valid):
        """Compute each index once, sharing banks and keys across layers."""
        cfg = self.config
        if self.bigram_memory is None:
            return []
        if self.primes:
            first, second = dual_hash(ids, valid, cfg.eos_token_id, cfg.vocab_size, self.primes)
            tables = [(first, self.bigram_memory), (second, self.second_memory)]
        else:
            keys = bigram_hash(ids, valid, cfg.bigram_buckets, cfg.eos_token_id)
            tables = [(keys, self.bigram_memory)]
        if self.trigram_memory is not None:
            keys = trigram_hash(ids, valid, cfg.eos_token_id, cfg.trigram_buckets)
            tables.append((keys, self.trigram_memory))
        return tables

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def get_input_embeddings(self):
        return self.emb

    def set_input_embeddings(self, value):
        self.emb = value

    def forward(self, input_ids, attention_mask=None, labels=None, return_dict=None, targets=None, **kwargs):
        """Pass shifted targets for loss-only training, unshifted labels for HF."""
        cfg = self.config
        if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= cfg.max_position_embeddings:
            raise ValueError("Expected [batch, length] within configured context")
        if targets is not None and (labels is not None or targets.shape != input_ids.shape):
            raise ValueError("Expected only shifted targets matching input_ids")
        positions, valid, allow = layout(
            input_ids,
            attention_mask,
            cfg.eos_token_id if cfg.use_doc_mask else None,
            cfg.use_pointer_head or cfg.use_rosa,
        )
        mask = None if allow is None else allow[:, None]
        tables = self._memory_tables(input_ids, valid)
        lengths = suffix_lengths(input_ids, allow, valid) if cfg.use_rosa or cfg.use_adaptive_head else None
        dim = cfg.head_dim
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, device=input_ids.device).float() / dim))
        angles = positions[:, None, :, None].float() * inv
        angles = torch.cat((angles, angles), -1)
        cos, sin = angles.cos(), angles.sin()
        x = self.emb(input_ids)
        if self.smear is not None:
            x = self.smear(x, positions, valid)
        if self.rosa is not None:
            x = self.rosa(x, input_ids, self.emb.weight, allow, positions, valid, lengths=lengths)
        x0 = x
        v0 = None
        skips = []
        aux_total = None
        aux_count = 0
        for i, block in enumerate(self.blocks):
            if block.skip is not None:
                x = x + block.skip * skips.pop()
            if self.resid_lambdas is not None:
                x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
            x, v, aux = block(x, x0, v0, input_ids, tables, positions, valid, mask, cos, sin)
            if aux is not None:
                aux_total = aux if aux_total is None else aux_total + aux
                aux_count += 1
            if i == 0:
                v0 = v
            if cfg.use_unet and i < len(self.blocks) // 2:
                skips.append(x)
        h = self.ln(x)
        logits = F.linear(h, self.emb.weight)
        if self.pointer is not None:
            extra = {"lengths": lengths} if cfg.use_adaptive_head else {}
            logits = self.pointer(h, logits, input_ids, allow, positions, valid, targets, **extra)
            if targets is not None:
                loss = -logits.mean()
                if aux_total is not None and cfg.moe_aux_loss_coef > 0:
                    loss = loss + cfg.moe_aux_loss_coef * (aux_total / aux_count)
                return loss
        if targets is not None:
            loss = F.cross_entropy(logits.float().flatten(0, 1), targets.reshape(-1))
            if aux_total is not None and cfg.moe_aux_loss_coef > 0:
                loss = loss + cfg.moe_aux_loss_coef * (aux_total / aux_count)
            return loss
        loss = None
        if labels is not None:
            y = labels[:, 1:].masked_fill(~(valid[:, :-1] & valid[:, 1:]), -100)
            loss = F.cross_entropy(
                logits[:, :-1].float().flatten(0, 1), y.reshape(-1), reduction="sum"
            ) / y.ne(-100).sum().clamp_min(1)
        output = CausalLMOutput(loss=loss, logits=logits)
        return output.to_tuple() if return_dict is False else output


def export_hf_checkpoint(model, tokenizer_json_path, out_dir):
    src, out = Path(tokenizer_json_path), Path(out_dir)
    if hashlib.sha256(src.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Unexpected Minigolfo tokenizer digest")
    model.save_pretrained(out, safe_serialization=True)
    for name in ("configuration_mome.py", "modeling_mome.py"):
        shutil.copyfile(Path(__file__).with_name(name), out / name)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(src),
        bos_token="<bos>",
        eos_token="<eos>",
        model_max_length=1000,
        clean_up_tokenization_spaces=False,
    )
    tok.save_pretrained(out)
    shutil.copyfile(src, out / "tokenizer.json")
