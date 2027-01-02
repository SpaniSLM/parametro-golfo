"""Quijote V5: standalone Hugging Face model with optional training kernels.

Adapted from Pícaro (ArthurOstapenko, b42cb26, Apache-2.0) via Quijote V4.
Changes include routed experts, lexical keys and exact suffix retrieval.
See README.md for references and attribution.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class Quijote5Config(PretrainedConfig):
    model_type = "quijote5"

    def __init__(self, vocab_size=16384, hidden_size=320, num_hidden_layers=13,
                 head_dim=64, num_attention_heads=4, num_key_value_heads=2,
                 experts=48, expert_dim=448, topk=2, lex_dim=96, rank=32, pointer=64,
                 buckets=(262139, 262133, 262127, 262121, 262111, 262109, 262103, 262079),
                 max_position_embeddings=1000, eos_token_id=1, bos_token_id=0,
                 tie_word_embeddings=False, **kwargs):
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id,
                         tie_word_embeddings=tie_word_embeddings, **kwargs)
        if (eos_token_id != 1 or bos_token_id != 0 or tie_word_embeddings or len(buckets) != 8
                or head_dim % 2 or num_attention_heads % num_key_value_heads
                or not 1 <= max_position_embeddings <= 1000 or not 1 <= vocab_size <= 16384
                or not 1 <= topk <= experts or num_hidden_layers < 2):
            raise ValueError("Invalid Quijote V5 configuration")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.head_dim = head_dim
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.experts, self.expert_dim, self.topk = experts, expert_dim, topk
        self.lex_dim, self.rank, self.pointer = lex_dim, rank, pointer
        self.buckets = list(buckets)
        self.max_position_embeddings = max_position_embeddings
        self.use_cache = False


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x, cos, sin):
    a, b = norm(x).chunk(2, -1)
    return torch.cat((a*cos - b*sin, b*cos + a*sin), -1).to(x.dtype)


def past(x, offset, valid):
    # This also handles a single input token. The mask removes wrapped values.
    return x.roll(offset, dims=1) * valid.unsqueeze(-1)


def canon(x, kernel, valid):
    y = x * kernel[0]
    for k in range(1, 4):
        y = y + past(x, k, valid[k-1]) * kernel[k]
    return y


class Block(nn.Module):
    def __init__(self, c, first):
        super().__init__()
        d, w = c.hidden_size, c.expert_dim
        self.h, self.kv, self.dim = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.qdim, self.kdim = self.h*self.dim, self.kv*self.dim
        self.experts, self.topk = c.experts, c.topk
        self.qkv = nn.Linear(d, self.qdim + 2*self.kdim, bias=False)
        self.proj = nn.Linear(self.qdim, d, bias=False)
        self.gain = nn.Parameter(torch.full((self.h, 1), 1.5))
        self.gate = nn.Parameter(torch.zeros(self.h, self.h))
        self.value_mix = None if first else nn.Parameter(torch.full((self.kv, 1), .15))
        self.mix = nn.Parameter(torch.zeros(d))
        self.ple = nn.Linear(c.rank, d, bias=False)
        self.ple_gate = nn.Parameter(torch.full((d,), -2.))
        self.canon = nn.Parameter(torch.zeros(2, 4, d))
        self.router = nn.Linear(d, c.experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(c.experts))
        # One contiguous parameter per projection, avoiding a stack on every forward.
        self.expand = nn.Parameter(torch.empty(c.experts, w, d))
        self.reduce = nn.Parameter(torch.empty(c.experts, d, w))
        self.up = nn.Linear(d, w, bias=False)
        self.down = nn.Linear(w, d, bias=False)
        self.flash = None
        self.grouped = None
        self.fused = None

    def route(self, z, factor, grouped=False):
        flat = z.flatten(0, 1)
        scores = self.router(flat).float()
        selected = (scores.detach() + self.router_bias).topk(self.topk, sorted=False).indices
        weights = self.topk * scores.gather(1, selected).softmax(1)
        idx = selected.flatten()
        # Static shapes avoid the CUDA synchronization of bincount and split(load.tolist()).
        # Fixed groups of 16 consecutive rows keep the auxiliary loss independent
        # of the training microbatch size.
        groups = z.size(0)//16 if z.size(0) % 16 == 0 else 1
        hist = idx.new_zeros((groups, self.experts), dtype=torch.int32)
        assignments = idx.view(groups, -1)
        hist.scatter_add_(1, assignments, torch.ones_like(assignments, dtype=torch.int32))
        counts = hist.sum(0, dtype=torch.int32)
        load = counts
        if factor is not None:
            mass = factor[:, None].expand(-1, z.size(1)*self.topk).reshape(-1)
            load = torch.zeros_like(counts).scatter_add_(0, idx, mass)
        order = idx.int().argsort()
        if grouped:
            # rms_norm can return FP32 even under autocast.
            if self.fused is not None:
                x, slots = self.fused.dispatch(flat.bfloat16(), order)
            else:
                x = flat.bfloat16().index_select(0, order // self.topk)
            ends = counts.cumsum(0, dtype=torch.int32)
            mid = self.grouped(x, self.expand.bfloat16().mT, offs=ends)
            act = self.fused.relu2(mid) if self.fused is not None else F.relu(mid).square().bfloat16()
            values = self.grouped(act, self.reduce.bfloat16().mT, offs=ends)
        else:
            x = flat.index_select(0, order // self.topk)
            parts = x.split(counts.tolist())
            values = torch.cat([F.linear(F.relu(F.linear(p, u)).square(), v)
                                for p, u, v in zip(parts, self.expand, self.reduce)])
        if grouped and self.fused is not None:
            extra = self.fused.combine(values, slots, weights).view_as(z)
        else:
            original = torch.empty_like(values).index_copy_(0, order, values).view(*selected.shape, -1)
            extra = (original.float() * weights.unsqueeze(-1)).sum(1).to(values.dtype).view_as(z)
        means = scores.softmax(1).view(groups, -1, self.experts).mean(1)
        aux = (means * hist).sum() * (self.experts / idx.numel())
        return extra, aux, load

    def normalized(self, x, branch, history, packed):
        if packed and self.fused is not None:
            return self.fused.canon(x, self.canon[branch], history)
        return canon(norm(x), self.canon[branch], history)

    def forward(self, x, start, lex, history, cos, sin, v0, mask, cu, factor):
        b, t, _ = x.shape
        x = x + self.mix * start + self.ple_gate.sigmoid() * self.ple(lex)
        z = self.normalized(x, 0, history, cu is not None)
        q, k, v = self.qkv(z).split((self.qdim, self.kdim, self.kdim), dim=-1)
        q = q.view(b, t, self.h, self.dim)
        k = k.view(b, t, self.kv, self.dim)
        v = v.view_as(k)
        q = rotate(q, cos, sin) * self.gain.to(q.dtype)
        k = rotate(k, cos, sin)
        if self.value_mix is None:
            v0 = v
        else:
            v = torch.lerp(v, v0, self.value_mix.to(v.dtype))
        repeat = self.h // self.kv
        if cu is not None:
            a = self.flash(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1),
                           cu, cu, t, t, is_causal=True).view_as(q)
        else:
            keys, vals = (u.transpose(1, 2).repeat_interleave(repeat, dim=1) for u in (k, v))
            a = F.scaled_dot_product_attention(q.transpose(1, 2), keys, vals,
                                               attn_mask=mask[:, None]).transpose(1, 2)
        # XSA: share V across heads in a group without materializing copies.
        u = F.normalize(v.float(), dim=-1, eps=1e-6).to(a.dtype).unsqueeze(-2)
        a = a.reshape(b, t, self.kv, repeat, self.dim)
        a = (a - (a*u).sum(-1, keepdim=True)*u).reshape_as(q)
        gate = 2 * F.linear(z[..., :self.h], self.gate).sigmoid()
        x = x + self.proj((a * gate.unsqueeze(-1)).flatten(2))
        z = self.normalized(x, 1, history, cu is not None)
        extra, aux, load = self.route(z, factor, cu is not None)
        shared = self.up(z)
        act = self.fused.relu2(shared) if cu is not None and self.fused is not None else F.relu(shared).square()
        return x + self.down(act) + extra, v0, aux, load


def exact(ids, allowed):
    """Reference retrieval: match up to 16 tokens at strictly earlier positions."""
    t = ids.size(1)
    pos = torch.arange(t, device=ids.device)
    delta = pos[:, None] - pos[None, :]
    lengths = (allowed & (delta > 0) & (ids[:, :, None] == ids[:, None, :])).int()
    for span in (1, 2, 4, 8):
        if span >= t:
            break
        prev = F.pad(lengths[:, :-span, :-span], (span, 0, span, 0))
        lengths = torch.where(lengths == span, lengths + prev, lengths)
    w = torch.exp2(2*lengths.float()) * torch.rsqrt(1 + delta.clamp_min(0)/8.)
    w.masked_fill_(lengths == 0, 0.)
    w /= w.sum(-1, keepdim=True).clamp_min(1e-20)
    nxt = F.pad(ids[:, 1:], (0, 1))
    longest = lengths.amax(-1)
    # Maximizing w² minimizes (8+distance)*16^(L-l). For T <= 1000 only
    # L and L-1 can win. The earliest position wins ties.
    gap = longest.unsqueeze(-1) - lengths
    cost = torch.where(gap == 0, 8+delta, 16*(8+delta))
    best = cost.masked_fill((gap > 1) | (lengths == 0), 2**30).argmin(-1)
    peak = w.amax(-1)
    agree = (w * (nxt[:, None] == nxt.gather(1, best).unsqueeze(-1))).sum(-1)
    freq = (lengths == longest.unsqueeze(-1)).sum(-1)
    features = torch.stack((longest.float().log1p(), freq.float().log1p(), peak, agree,
                            (pos - best).float().log1p()/7.), -1)
    return w, nxt, features * (peak > 0).unsqueeze(-1)


class Quijote5(PreTrainedModel):
    config_class = Quijote5Config

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(2, d))
        self.lexicon = nn.Embedding(sum(c.buckets), c.lex_dim)
        # Synthetic tests start with identity keys. Training and HF load all three tables.
        self.register_buffer("keys", torch.arange(c.vocab_size, dtype=torch.int32)[:, None].repeat(1, 3))
        self.register_buffer("buckets", torch.tensor(c.buckets, dtype=torch.int32))
        self.register_buffer("offsets", self.buckets.cumsum(0, dtype=torch.int32) - self.buckets)
        self.lex_gate = nn.Linear(d, 8, bias=False)
        self.lex_proj = nn.Linear(8*c.lex_dim, d+c.rank, bias=False)
        self.layers = nn.ModuleList(Block(c, i == 0) for i in range(c.num_hidden_layers))
        self.skip = nn.Parameter(torch.zeros(c.num_hidden_layers//2, d))
        self.head = nn.Linear(d, c.vocab_size, bias=False)
        self.pointer = nn.Linear(d, 3*c.pointer, bias=False)
        self.mix = nn.Linear(d+5, 3)
        phase = torch.outer(torch.arange(c.max_position_embeddings).float(),
                            10000. ** (-torch.arange(c.head_dim//2).float() / (c.head_dim//2)))
        self.register_buffer("cos", phase.cos()[:, None])
        self.register_buffer("sin", phase.sin()[:, None])
        self.kernels = None
        self.fast_block = None
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        depth = len(self.layers)
        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                nn.init.normal_(module.weight, std=.02)
        for layer in self.layers:
            layer.canon[:, 0].fill_(1.)
            nn.init.normal_(layer.expand, std=.02)
            for weight in (layer.reduce, layer.down.weight, layer.proj.weight):
                nn.init.normal_(weight, std=.02/math.sqrt(2*depth))
        nn.init.normal_(self.head.weight, std=.007)
        self.lex_gate.weight.zero_()
        self.mix.weight.zero_()
        self.mix.bias.fill_(-2.)
        self.mix.bias[0] = 0.

    def lex_indices(self, ids, valid):
        # All three keys come from the official vocabulary alone.
        # 16,383 × 131,071 < 2³¹. Both the XOR mixes and the remainders fit in int32.
        raw = ids.int()
        decoded = self.keys.index_select(0, raw.reshape(-1)).view(*ids.shape, 3)
        canonical, suffix, prefix = decoded.unbind(-1)
        def prev(x, k):
            return x.roll(k, 1).masked_fill(~valid[k-1], 1)
        r1, r2 = prev(raw, 1), prev(raw, 2)
        c1, c2, c3 = (prev(canonical, k) for k in (1, 2, 3))
        raw2 = raw*92821 ^ r1*64513
        canon2 = canonical*92821 ^ c1*64513
        canon3 = canon2 ^ c2*104729
        code = torch.stack((raw2, raw2 ^ r2*104729, canon2, canon3, canon3 ^ c3*131071,
                            canonical*65599 ^ c2, c1*92821 ^ suffix, prefix*64513 ^ suffix), -1)
        return code.remainder(self.buckets) + self.offsets

    def encode(self, ids, cu, factor):
        t = ids.size(1)
        if t < 1 or t > self.config.max_position_embeddings:
            raise ValueError("Context length out of range")
        if cu is not None and self.fast_block is None:
            raise ValueError("Packed attention has not been configured")
        pos = torch.arange(t, device=ids.device, dtype=torch.int32)
        starts = torch.where(ids == 1, pos, 0).cummax(1).values
        valid = tuple(pos - starts >= i for i in (1, 2, 3))
        mask = None if cu is not None else ((pos[None, :] <= pos[:, None]) &
                                            (pos[None, :] >= starts.unsqueeze(-1)))
        x = norm(self.tokens(ids))
        x = x + self.lag[0]*past(x, 1, valid[0]) + self.lag[1]*past(x, 2, valid[1])
        lex = norm(self.lexicon(self.lex_indices(ids, valid)))
        lex = lex * (self.lex_gate(x) - 1.5).sigmoid().unsqueeze(-1)
        initial, hints = self.lex_proj(lex.flatten(2)).split((x.size(-1), self.config.rank), -1)
        start = x = x + initial
        skips, loads, losses = [], [], []
        v0 = None
        depth = len(self.layers)
        run = Block.forward if cu is None else self.fast_block
        history = starts if cu is not None and self.layers[0].fused is not None else valid
        for i, block in enumerate(self.layers):
            j = depth-1-i
            if j < depth//2:
                x = x + self.skip[j]*skips[j]
            x, v0, aux, load = run(block, x, start, hints, history, self.cos[:t], self.sin[:t],
                                   v0, mask, cu, factor)
            if i < depth//2:
                skips.append(x)
            losses.append(aux)
            loads.append(load)
        return norm(x), mask, starts, torch.stack(losses).mean(), torch.stack(loads)

    def branches(self, ids, targets=None, cu=None, factor=None):
        h, mask, starts, aux, loads = self.encode(ids, cu, factor)
        q, prev, cur = self.pointer(h).chunk(3, -1)
        # A row can start mid-document. Position zero never has a predecessor.
        key = cur + F.pad(prev[:, :-1], (0, 0, 1, 0)) * (ids != 1).unsqueeze(-1)
        scores = norm(q) @ norm(key).mT
        scale = 1.65 / math.sqrt(self.config.pointer)
        if self.kernels is not None and targets is not None:
            hit, null = self.kernels.copy_mass(scores, ids, targets, starts, scale)
            continuation, clues = self.kernels.suffix(ids, targets, starts)
            ce, log_z = self.kernels.cross_entropy(self.head(h), targets)
        else:
            if mask is None:
                raise ValueError("The reference path requires an attention mask")
            probs = F.pad((scores.float()*scale).masked_fill(~mask, -torch.inf), (0, 1)).softmax(-1)
            hit, null = probs[..., :-1], probs[..., -1]
            cont, nxt, clues = exact(ids, mask)
            logits = self.head(h).float()
            if targets is not None:
                hit = (hit * (ids[:, None] == targets.unsqueeze(-1))).sum(-1)
                continuation = (cont * (nxt[:, None] == targets.unsqueeze(-1))).sum(-1)
                log_z = logits.logsumexp(-1)
                ce = log_z - logits.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
        mix = self.mix(torch.cat((h, clues), -1)).float()
        g, p, s = mix.unbind(-1)
        gen, copy, suffix = torch.stack((g, p, s.masked_fill(clues[..., 0] == 0, -torch.inf)),
                                        -1).softmax(-1).unbind(-1)
        gen = gen + copy * null
        if targets is None:
            out = logits.softmax(-1) * gen.unsqueeze(-1)
            out.scatter_add_(-1, ids.long()[:, None].expand_as(hit), copy.unsqueeze(-1)*hit)
            out.scatter_add_(-1, nxt.long()[:, None].expand_as(cont), suffix.unsqueeze(-1)*cont)
            return out.clamp_min(1e-30).log()
        retrieved = copy * hit + suffix * continuation
        nll = -torch.logaddexp(gen.clamp_min(1e-30).log()-ce, retrieved.clamp_min(1e-30).log())
        return nll, log_z, aux, loads

    def objective(self, rows, row_weights, cu=None, factor=None, z_loss=1e-4):
        ids, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
        nll, log_z, aux, loads = self.branches(ids, y, cu, factor)
        loss = (nll.mean(1) * row_weights).mean() + .005*aux + z_loss*log_z.square().mean()
        return loss, nll.detach(), loads

    def forward(self, input_ids, labels=None, **kwargs):
        logp = self.branches(input_ids)
        loss = None if labels is None else F.nll_loss(
            logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutput(logits=logp, loss=loss)
