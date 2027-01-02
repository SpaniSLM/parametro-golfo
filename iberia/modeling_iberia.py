# SPDX-License-Identifier: Apache-2.0
"""Iberia-MoE. Standalone Transformers 4.57 module, also shipped with each checkpoint.

Adapted from MorfMoRE (FranciscoAndreo), Golfo MoE, Pícaro (ArthurOstapenko),
Cauce Léxico (EduardGilM), Brétema (rubenfb23), Machado (Iznardo) and
Engram-MoE (hsilvosa), Apache-2.0.
"""

import base64
import math
import sys
import zlib
from array import array

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

MODS = (262139, 262133, 262127, 262121, 262111, 262109, 262103, 262079)
MODS_V2 = (*MODS, 262069, 262051, 262049)
# hash_keys order: raw pair, canonical pair, canonical triple, canonical
# quartet, skip pair, canonical+suffix, raw triple, canonical+prefix+suffix.
COMPACT_MODS = (16381, 16369, 4091, 4073, 4093, 8191, 4079, 8179)
TABLE_DROP = (.01, .02, .12, .20, .08, .04, .15, .04)
DEPTHS = (0, 4, 9, 14)
LOG_CONTEXT = math.log(1001)


class IberiaConfig(PretrainedConfig):
    model_type = "iberia"

    def __init__(
        self, vocab_size=16384, hidden_size=320, num_hidden_layers=14, head_dim=64,
        num_attention_heads=4, num_key_value_heads=2, moe_experts=48, moe_topk=3,
        moe_expert_ffn=192, moe_shared_ffn=384, attn_block_size=128,
        global_layers=(3, 7, 10, 13), max_position_embeddings=1000, rope_theta=10000.,
        mods=MODS, table_dim=None, engram_dim=64, ple_dim=16, morph_dim=32,
        morph_count=28286, morph_csr_b64=None, lexical_b64=None, pointer=32,
        use_lang_state=False, spline_ckpt=False, seed=101, vocab_chunk=1024,
        use_deep_affinity=True, router_aux_weight=0., lang_weighted_balance=False,
        canon_k=4, pointer_canon_k=0, discount_floor=.05, lang_ramp_power=1.,
        clamp_router_select=None, lexical_mode="legacy", use_copy_calib=None, tied_expert_pairs=False,
        bos_token_id=0, eos_token_id=1, tie_word_embeddings=False,
        moe_expert_ffns: tuple[int, ...] | list[int] | None = None,
        moe_shared_ffns: tuple[int, ...] | list[int] | None = None, **kwargs,
    ):
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id,
                         tie_word_embeddings=tie_word_embeddings, **kwargs)
        if (num_hidden_layers, moe_experts, moe_topk) != (14, 48, 3):
            raise ValueError("Iberia requires 14 layers and 3 of 48 experts")
        if (bos_token_id, eos_token_id) != (0, 1) or tie_word_embeddings:
            raise ValueError("Iberia requires the official special IDs and untied embeddings")
        if (num_attention_heads, num_key_value_heads) != (4, 2) or head_dim % 2:
            raise ValueError("Expected 4/2 GQA with even head dimension")
        if lexical_mode == "compact_asym":
            mods = COMPACT_MODS
        elif lexical_mode != "legacy":
            raise ValueError("Invalid lexical mode")
        if table_dim is None:
            table_dim = 32 if lexical_mode == "compact_asym" else 96
        for name, widths in (("moe_expert_ffns", moe_expert_ffns), ("moe_shared_ffns", moe_shared_ffns)):
            if widths is not None and (len(widths) != num_hidden_layers
                                       or any(type(h) is not int or h <= 0 for h in widths)):
                raise ValueError(f"{name} requires one positive integer per layer")
        if tied_expert_pairs and moe_expert_ffns is not None and any(
                moe_expert_ffns[i] != moe_expert_ffns[i+1] for i in range(0, num_hidden_layers, 2)):
            raise ValueError("Tied expert pairs must have equal routed widths within each pair")
        if (len(mods) not in (8, 11) or table_dim < 4 or table_dim % 4 or min(mods) < 1 or attn_block_size < 1
                or not 1 <= max_position_embeddings <= 1000 or vocab_chunk < 1):
            raise ValueError("Invalid memory, attention or vocabulary geometry")
        if canon_k < 1 or pointer_canon_k < 0 or not 0 <= discount_floor < .95 or router_aux_weight < 0:
            raise ValueError("Invalid convolution, discount or router settings")
        if use_lang_state and use_deep_affinity and (lang_weighted_balance or router_aux_weight):
            raise ValueError("Uniform balancing requires use_deep_affinity=False")
        self.auto_map = {"AutoConfig": "modeling_iberia.IberiaConfig",
                         "AutoModelForCausalLM": "modeling_iberia.IberiaForCausalLM"}
        self.use_cache = False
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.moe_expert_ffn = moe_expert_ffn
        self.moe_shared_ffn = moe_shared_ffn
        self.moe_expert_ffns = None if moe_expert_ffns is None else list(moe_expert_ffns)
        self.moe_shared_ffns = None if moe_shared_ffns is None else list(moe_shared_ffns)
        self.attn_block_size = attn_block_size
        self.global_layers = list(global_layers)
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.mods = list(mods)
        self.lexical_mode = lexical_mode
        self.use_copy_calib = lexical_mode == "compact_asym" if use_copy_calib is None else use_copy_calib
        self.tied_expert_pairs = tied_expert_pairs
        self.table_dim = table_dim
        self.engram_dim = engram_dim
        self.ple_dim = ple_dim
        self.morph_dim = morph_dim
        self.morph_count = morph_count
        self.morph_csr_b64 = morph_csr_b64
        self.lexical_b64 = lexical_b64
        self.pointer = pointer
        self.use_lang_state = use_lang_state
        self.use_deep_affinity = use_deep_affinity
        self.router_aux_weight = router_aux_weight
        self.lang_weighted_balance = lang_weighted_balance
        self.canon_k = canon_k
        self.pointer_canon_k = pointer_canon_k
        self.discount_floor = discount_floor
        self.lang_ramp_power = lang_ramp_power
        self.clamp_router_select = use_deep_affinity if clamp_router_select is None else clamp_router_select
        self.spline_ckpt = spline_ckpt
        self.seed = seed
        self.vocab_chunk = vocab_chunk

    def ffn_widths(self, layer):
        expert = self.moe_expert_ffn if self.moe_expert_ffns is None else self.moe_expert_ffns[layer]
        shared = self.moe_shared_ffn if self.moe_shared_ffns is None else self.moe_shared_ffns[layer]
        return expert, shared


def unpack_table(data, code):
    values = array(code)
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    return torch.tensor(values, dtype=torch.long)


def decode_tables(c):
    if not c.morph_csr_b64 or not c.lexical_b64:
        raise ValueError("Missing compressed tokenizer tables")
    raw = zlib.decompress(base64.b64decode(c.morph_csr_b64))
    cut = 4 * (c.vocab_size + 1)
    offsets = unpack_table(raw[:cut], "i")
    grams = unpack_table(raw[cut:], "H")
    lexical = unpack_table(zlib.decompress(base64.b64decode(c.lexical_b64)), "H")
    return grams, offsets, *lexical.view(4 if len(c.mods) == 11 else 3, c.vocab_size).unbind()


def precise(x):
    return x if x.dtype == torch.float64 else x.float()


def rms(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)


def rotate(x, cos, sin):
    a, b = rms(x).chunk(2, -1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def boundaries(ids):
    doc = (ids == 1).cumsum(-1)
    allowed = (doc[:, :, None] == doc[:, None, :]).tril()
    return doc, allowed, allowed.tril(-1)


def content_positions(ids):
    pos = torch.arange(1, ids.size(1) + 1, device=ids.device)
    return pos - (pos * (ids == 1)).cummax(1).values


def lagged(x, doc, offset=1, fill=0):
    if offset >= x.size(1):
        return torch.full_like(x, fill)
    same = doc[:, offset:] == doc[:, :-offset]
    if x.ndim == 3:
        same = same[..., None]
    tail = torch.where(same, x[:, :-offset], fill)
    return torch.cat((torch.full_like(x[:, :offset], fill), tail), 1)


class CanonConv(nn.Module):
    def __init__(self, d, k=4, identity=True):
        super().__init__()
        w = torch.zeros(k, d)
        if identity:
            w[0] = 1
        self.weight = nn.Parameter(w)

    def forward(self, x, doc):
        w = self.weight.to(x.dtype)
        y = x * w[0]
        for i in range(1, min(w.size(0), x.size(1))):
            y = torch.addcmul(y, lagged(x, doc, i), w[i])
        return y


KNOTS = (0., .75, 1.75, 3.)


def spline_reference(x, coeff):
    a, w = precise(x), precise(coeff)
    y = a * w[0]
    for i, knot in enumerate(KNOTS):
        y = y + w[2*i+1] * F.relu(a - knot).square() - w[2*i+2] * F.relu(-a - knot).square()
    return y.to(x.dtype)


class SplineKAN7(torch.autograd.Function):
    """Nine channels of coefficients. Keep no expanded bases across the backbone."""

    @staticmethod
    def forward(ctx, x, coeff):
        ctx.save_for_backward(x, coeff)
        return spline_reference(x, coeff)

    @staticmethod
    def backward(ctx, grad):
        x, coeff = ctx.saved_tensors
        a, w, g = precise(x), precise(coeff), precise(grad)
        axes = tuple(range(g.ndim - 1))
        dw = [(g * a).sum(axes)]
        dx = g * w[0]
        for i, knot in enumerate(KNOTS):
            pos, neg = F.relu(a - knot), F.relu(-a - knot)
            dw.extend(((g * pos.square()).sum(axes), -(g * neg.square()).sum(axes)))
            dx = dx + (2 * pos) * (w[2*i+1] * g) + (2 * neg) * (w[2*i+2] * g)
        return dx.to(x.dtype), torch.stack(dw).to(coeff.dtype)


class Spline(nn.Module):
    def __init__(self, width, recompute):
        super().__init__()
        coeff = torch.zeros(9, width)
        coeff[1] = 1
        self.coeff = nn.Parameter(coeff)
        self.recompute = recompute

    def forward(self, x):
        if self.recompute and self.training:
            return checkpoint(spline_reference, x, self.coeff, use_reentrant=False, preserve_rng_state=False)
        return SplineKAN7.apply(x, self.coeff)


def causal_sdpa(q, k, v, allowed, bs, global_layer):
    parts = []
    for a in range(0, q.size(2), bs):
        b = min(a + bs, q.size(2))
        left = 0 if global_layer else max(0, a - bs)
        parts.append(F.scaled_dot_product_attention(
            q[:, :, a:b], k[:, :, left:b], v[:, :, left:b], attn_mask=allowed[:, None, a:b, left:b]
        ))
    return torch.cat(parts, dim=2)


def affinity_matrix():
    sizes = (28, 8, 6, 2, 2, 2)
    masses = ((.62, .28, 0, .10, 0, 0), (.50, .25, 0, 0, .25, 0),
              (.50, .25, 0, 0, 0, .25), (.40, 0, .60, 0, 0, 0))
    return torch.tensor([[1/48] * 48] + [
        [.20/48 + .80 * mass/n for mass, n in zip(row, sizes) for _ in range(n)]
        for row in masses
    ], dtype=torch.float32)


class CausalLangState(nn.Module):
    """Only token-derived signals can reach the LM. Targets live in objective()."""

    def __init__(self, c):
        super().__init__()
        self.state_proj = nn.Linear(c.hidden_size, 32, bias=False)
        self.pred = nn.Linear(64, 21, bias=False)
        t = torch.arange(c.max_position_embeddings)
        dist = (t[:, None] - t).clamp_min(0)
        decay = torch.exp(-dist[None].float() / torch.tensor([8., 64.])[:, None, None])
        self.register_buffer("decay", decay, persistent=False)
        self.register_buffer("P", affinity_matrix() if c.use_deep_affinity else None, persistent=False)
        self.router = nn.Parameter(torch.zeros(14, 48, 21))
        self.shared_gate = nn.Parameter(torch.zeros(14, 1, 64))
        self.ple_gate = nn.Parameter(torch.zeros(14, c.ple_dim, 64))
        self.engram = nn.Parameter(torch.zeros(4, c.engram_dim, 64))
        self.prior = nn.Parameter(torch.zeros(5, c.vocab_size))
        self.film = nn.Parameter(torch.zeros(2 * c.morph_dim, 64))
        self.copy_gate = nn.Parameter(torch.zeros(32, 64))

    def accumulate(self, x, allowed):
        b, t = x.shape[:2]
        weights = precise(self.decay[:, :t, :t])[None] * allowed[:, None]
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1.)
        y = weights.to(x.dtype) @ x[:, None]
        return y.transpose(1, 2).reshape(b, t, 64)

    def forward(self, x, allowed, rho):
        s = rms(self.accumulate(self.state_proj(x), allowed))
        logits = precise(self.pred(s))
        q = logits[..., :4].softmax(-1)
        reg = logits[..., 4:5].sigmoid()
        c = (1 + (q * q.clamp_min(1e-30).log()).sum(-1, keepdim=True) / math.log(4)).clamp(0, 1).detach()
        phi = c * torch.cat((q, reg, logits[..., 5:].tanh()), -1)
        prior = c * torch.cat((q, reg - .5), -1)
        controller = None
        if self.P is not None:
            with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
                a = torch.cat((1 - rho*c, rho*c*q), -1).flatten(0, 1).float()
                p = a @ self.P.float()
                controller = (a, .25 * (48*p).log(), 3 * (a.T @ p))
        return (c * s).to(x.dtype), phi, prior, logits, controller


def hash_keys(ids, doc, canon, prefix, suffix, suffix4=None, mods=MODS_V2):
    x, c = ids.long(), canon.long()
    x1, x2 = (lagged(x, doc, i, 1) for i in (1, 2))
    c1, c2, c3 = (lagged(c, doc, i, 1) for i in (1, 2, 3))
    tri = 68917*c2 + 31337*c1 + c
    keys = (40503*x1 + x, 32771*c + c1, tri, 131071*c3 + tri,
            92821*c2 + c, 65599*c1 + suffix, 104729*x2 + 40503*x1 + x,
            92821*c1 + 31337*prefix + suffix)
    if suffix4 is None:
        return keys
    # Reduce before each multiplication, even for the largest vocabulary IDs.
    five = lagged(c, doc, 4, 1)
    for factor, token in ((131071, c3), (68917, c2), (31337, c1), (40503, c)):
        five = (five * factor + token) % mods[8]
    return (*keys, five, 92821*c3 + c, 65599*c1 + suffix4)


class Engram(nn.Module):
    def __init__(self, c):
        super().__init__()
        r, d = c.engram_dim, c.hidden_size
        width = len(c.mods) * c.table_dim // len(DEPTHS)
        self.k = nn.Linear(width, r, bias=False)
        self.v = nn.Linear(width, r, bias=False)
        self.q = nn.Linear(d, r, bias=False)
        self.write = nn.Linear(r, d, bias=False)
        self.conv = CanonConv(r, identity=False)

    def forward(self, h, mem, doc, s, cond):
        q = self.q(rms(h))
        if s is not None:
            q = q + F.linear(s, cond)
        score = (rms(q) * rms(self.k(mem))).sum(-1, keepdim=True) / math.sqrt(q.size(-1))
        z = score.sigmoid() * self.v(mem)
        return h + self.write(z + F.silu(self.conv(z, doc)))



def switch_loss(scores, row_weights, ratio):
    # The trainer scales by micro/batch. Normalize by tokens so missing languages
    # in a microbatch do not change the weight of the other microbatches.
    expected = (precise(scores).softmax(-1) * ratio.detach()).sum(-1)
    return (expected.view(len(row_weights), -1) * row_weights[:, None]).mean()


class ExpertBank(nn.Module):
    """Only the routed matrices are shared. Splines and routers remain per layer."""

    def __init__(self, c, layer):
        super().__init__()
        e, h, d = c.moe_experts, c.ffn_widths(layer)[0], c.hidden_size
        self.expert_up = nn.Parameter(torch.empty(e, h, d))
        self.expert_down = nn.Parameter(torch.empty(e, d, h))


def keep_mask(shape, drop):
    drop = drop.clamp(0., 1. - 1e-6)
    return (torch.rand(shape, device=drop.device) >= drop).float() / (1. - drop)


class MoE(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        e, d = c.moe_experts, c.hidden_size
        h, shared = c.ffn_widths(layer)
        self.router = nn.Linear(d, e, bias=False)
        self.shared_gate = nn.Linear(d, 1, bias=False)
        self.shared_up = nn.Linear(d, shared, bias=False)
        self.shared_down = nn.Linear(shared, d, bias=False)
        self.shared_act = Spline(shared, c.spline_ckpt)
        if not c.tied_expert_pairs:
            self.expert_up = nn.Parameter(torch.empty(e, h, d))
            self.expert_down = nn.Parameter(torch.empty(e, d, h))
        self.unpadded = c.lexical_mode == "compact_asym"
        self.act = Spline(h, c.spline_ckpt)
        self.layer = layer
        self.deep = c.use_lang_state and c.use_deep_affinity and layer >= 10
        self.clamp_scores = c.clamp_router_select
        self.lang_alpha = (layer / 13) ** c.lang_ramp_power if c.lang_ramp_power != 1. else (.25 + .75 * layer / 13)
        self.use_aux = c.router_aux_weight > 0
        self.row_balance = c.lang_weighted_balance or self.use_aux
        shape = (5, e) if self.deep else (e,)
        self.register_buffer("router_bias", torch.zeros(shape))
        for name in ("counts", "targets"):
            self.register_buffer(name, torch.zeros(shape), persistent=False)
        self.register_buffer("loads", torch.zeros(e, dtype=torch.long), persistent=False)
        self.register_buffer("padding", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("zero_previous_step", torch.zeros(e, dtype=torch.bool), persistent=False)
        self.register_buffer("offset", torch.zeros((), dtype=torch.long), persistent=False)

    def eval_tiles(self, x, order, load, up, down):
        # On CUDA, grouped_mm can change its reduction order with expert load.
        # Fixed-size evaluation tiles keep an unrelated row (or future token)
        # from changing the last bits. Training always uses the unpadded path.
        tile = 64
        n = len(order)
        capacity = (n + tile - 1) // tile + len(load) - 1
        ends = ((load + tile - 1) // tile).cumsum(0)
        owner = torch.searchsorted(ends, torch.arange(capacity, device=x.device), right=True)
        owner = owner.clamp_max(len(load) - 1)
        pos = torch.arange(n, device=x.device)
        counts = load.cumsum(0)
        group = torch.searchsorted(counts, pos, right=True)
        start = F.pad(ends[:-1] * tile - counts[:-1], (1, 0))
        slot = pos + start[group]
        rows = x.new_zeros(capacity*tile, x.size(1)).index_copy_(0, slot, x.index_select(0, order // 3))
        mid = self.act(torch.bmm(rows.view(capacity, tile, -1), up[owner].mT))
        out = torch.bmm(mid, down[owner].mT).flatten(0, 1).index_select(0, slot)
        return torch.empty_like(out).index_copy_(0, order, out), capacity*tile - n

    def dispatch(self, x, idx, load, bank=None):
        bank = self if bank is None else bank
        up, down = bank.expert_up, bank.expert_down
        e, _, d = up.shape
        flat = idx.flatten()
        order = flat.argsort(stable=True)
        if x.is_cuda and self.unpadded and not self.training:
            return self.eval_tiles(x, order, load, up, down)
        bf16 = x.is_cuda and (x.dtype == torch.bfloat16 or
                              (torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16))
        if bf16 or (self.unpadded and x.dtype != torch.float64):
            ends = load.cumsum(0, dtype=torch.int32)
            dtype = torch.bfloat16 if bf16 else x.dtype
            rows = x.index_select(0, order // 3).to(dtype)
            h = F.grouped_mm(rows, up.to(dtype).mT, offs=ends)
            mid = self.act(h).to(dtype)
            out = F.grouped_mm(mid, down.to(dtype).mT, offs=ends)
            return torch.empty_like(out).index_copy_(0, order, out), 0

        # Eager reference only. The production trainer requires BF16 grouped_mm.
        m = int(load.max().item())
        rank = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=x.device))
        slot = flat * m + rank - (load.cumsum(0) - load)[flat]
        rows = x.new_zeros(e * m, d).index_copy_(0, slot, x.repeat_interleave(3, dim=0))
        mid = self.act(torch.bmm(rows.view(e, m, d), up.mT))
        out = torch.bmm(mid, down.mT).view(-1, d)
        return out.index_select(0, slot), e * m - flat.numel()

    @torch.no_grad()
    def select(self, scores, controller):
        if self.deep:
            a, prior, target = controller
            z = 4 * ((scores + prior) / 4).tanh() + a @ self.router_bias.float()
        else:
            z = (4 * (scores / 4).tanh() if self.clamp_scores else scores) + self.router_bias.float()
        if self.training:
            # One distinct row per expert in the first microbatch of the next step.
            positions = (torch.arange(48, device=z.device) + self.offset + 17*self.layer) % len(z)
            bonus = (self.zero_previous_step & (self.loads.sum() == 0)).to(z.dtype) * 12
            z.scatter_add_(0, positions[None], bonus[None])
        idx = z.topk(3, -1).indices
        flat = idx.flatten()
        load = torch.zeros_like(self.loads).scatter_add_(0, flat, torch.ones_like(flat))
        if self.training:
            self.loads.add_(load)
            if self.deep:
                y = torch.zeros_like(scores).scatter_(1, idx, 1.)
                self.counts.add_(a.T @ y)
                self.targets.add_(target)
            elif not self.row_balance:
                self.counts.add_(load)
                self.targets.add_(flat.numel() / 48)
        return idx, load

    @torch.no_grad()
    def balance(self, idx, row_weights):
        # Integer row histograms avoid summing tens of thousands of FP32 4/7s
        # via atomics. Only the small [micro, experts] reduction is weighted.
        rows = idx.view(len(row_weights), -1)
        hist = idx.new_zeros(len(row_weights), self.loads.numel(), dtype=torch.int32)
        hist.scatter_add_(1, rows, torch.ones_like(rows, dtype=hist.dtype))
        counts = (hist * row_weights[:, None]).sum(0)
        target = row_weights.sum() * (rows.size(1) / self.loads.numel())
        self.counts.add_(counts)
        self.targets.add_(target)
        return counts / target.clamp_min(1.)

    @torch.no_grad()
    def finish_step(self, eta, done):
        if eta > 0:
            delta = ((self.targets - self.counts) / self.targets.clamp_min(1)).clamp(-1, 1)
            u = .9999 * self.router_bias + eta * delta
            proposed = (u - u.mean(-1, keepdim=True)).clamp(-1, 1)
            self.router_bias.copy_(torch.where(self.targets.sum(-1, keepdim=True) > 0, proposed, self.router_bias))
        self.zero_previous_step.copy_(self.loads == 0)
        self.offset.fill_(done * 53)
        self.loads.zero_()
        self.padding.zero_()
        self.counts.zero_()
        self.targets.zero_()

    def forward(self, z, s, phi, conditioning, controller, balance, bank=None, expert_drop_prob=None):
        gate = self.shared_gate(z)
        if s is not None:
            gate = gate + F.linear(s, conditioning[1])
        shared = self.shared_down(self.shared_act(self.shared_up(z))) * (2 * gate.sigmoid())
        x = z.flatten(0, 1)
        with torch.autocast(x.device.type, enabled=False):
            scores = F.linear(x.float(), self.router.weight.float())
            if phi is not None:
                scores = scores + self.lang_alpha * F.linear(
                    phi.flatten(0, 1).float(), conditioning[0].float())
            idx, load = self.select(scores, controller)
            aux = None
            if self.training and balance is not None:
                ratio = self.balance(idx, balance)
                if self.use_aux:
                    aux = switch_loss(scores, balance, ratio)
            weights = scores.gather(1, idx).softmax(-1)
        out, pad = self.dispatch(x, idx, load, bank)
        if self.training:
            self.padding.add_(pad)
            if expert_drop_prob is not None:
                weights = weights * keep_mask(weights.shape, expert_drop_prob)
        mixed = (out.view(len(x), 3, -1) * weights.to(out.dtype).unsqueeze(-1)).sum(1)
        return shared + mixed.view_as(z), idx, aux


class Block(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        d, q, kv = c.hidden_size, 4*c.head_dim, 2*c.head_dim
        self.global_layer = i in c.global_layers
        self.bs = c.attn_block_size
        self.hd = c.head_dim
        self.split = (q, kv, kv)
        self.ple_gate = nn.Linear(d, c.ple_dim, bias=False)
        self.ple_out = nn.Linear(c.ple_dim, d, bias=False)
        self.x0_mix = nn.Parameter(torch.zeros(d))
        self.canon_a = CanonConv(d, c.canon_k)
        self.canon_f = CanonConv(d, c.canon_k)
        self.qkv = nn.Linear(d, q + 2*kv, bias=False)
        self.out_proj = nn.Linear(q, d, bias=False)
        self.head_gate = nn.Linear(4, 4, bias=False)
        self.q_gain = nn.Parameter(torch.full((4,), 1.5))
        self.v_lambda = nn.Parameter(torch.full((2,), .15)) if i else None
        self.ffn = MoE(c, i)

    def forward(self, h, x0, v0, doc, allowed, cos, sin, ple, s, phi, conditioning, controller, balance,
                bank=None, expert_drop_prob=None):
        pg = self.ple_gate(rms(h))
        if s is not None:
            pg = pg + F.linear(s, conditioning[2])
        h = h + self.ple_out(ple * F.silu(pg)) + self.x0_mix.to(h.dtype) * x0
        z = self.canon_a(rms(h), doc)
        b, t = h.shape[:2]
        q, k, v = (p.view(b, t, -1, self.hd).transpose(1, 2) for p in self.qkv(z).split(self.split, -1))
        if v0 is None:
            v0 = v
        else:
            v = torch.lerp(v, v0, self.v_lambda.to(v.dtype)[None, :, None, None])
        q = rotate(q, cos, sin) * self.q_gain.to(q.dtype)[None, :, None, None]
        k = rotate(k, cos, sin).repeat_interleave(2, 1)
        v = v.repeat_interleave(2, 1)
        a = causal_sdpa(q, k, v, allowed, self.bs, self.global_layer)
        unit = F.normalize(precise(v), dim=-1, eps=1e-6).to(a.dtype)
        a = (a - (a * unit).sum(-1, keepdim=True) * unit).transpose(1, 2)
        gates = 2 * self.head_gate(z[..., :4]).sigmoid()
        h = h + self.out_proj((a * gates.unsqueeze(-1)).reshape(b, t, -1))
        out, idx, aux = self.ffn(self.canon_f(rms(h), doc), s, phi, conditioning, controller, balance,
                                 bank, expert_drop_prob)
        return h + out, v0, idx, aux



def suffix_lengths(ids, strict):
    """At (t,j) store the longest match ending there, capped at six."""
    one = (ids[:, :, None] == ids[:, None, :]) & strict
    match = one
    lengths = one.to(torch.int32)
    for _ in range(5):
        match = one & F.pad(match[:, :-1, :-1], (1, 0, 1, 0))
        lengths = lengths + match
    return lengths


def rosa_lookup(lengths):
    t = lengths.size(-1)
    pos = torch.arange(t, dtype=torch.int32, device=lengths.device)
    best = (lengths * t + pos).amax(-1)
    k, j = best // t, best % t
    # In a row without matches the tie-break picks the last column.
    # Use the current position even for a masked-out lookup.
    j = torch.where(k >= 2, j, pos - 1)
    distance = (pos - j).float().log1p() / LOG_CONTEXT
    return (j + 1).long(), torch.stack((k / 6, distance), -1), k >= 2


class Rosa(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d + 2))
        self.bias = nn.Parameter(torch.tensor(-3.))

    def forward(self, h, source, lookup):
        idx, features, valid = lookup
        values = source.gather(1, idx[..., None].expand_as(h))
        inputs = torch.cat((rms(h), features.to(h.dtype)), -1)
        gate = (inputs * self.weight.to(h.dtype)).sum(-1) + self.bias.to(h.dtype)
        return values * (gate.sigmoid() * valid)[..., None]


def token_bins(ids, allowed):
    # First occurrence in *this* document. The bin and its position are causal
    # even when future tokens or a preceding document are changed.
    same = (ids[:, :, None] == ids[:, None, :]) & allowed
    return same.int().argmax(-1)


def bin_counts(values, bins):
    return torch.zeros_like(values).scatter_add_(-1, bins[:, None, :].expand_as(values), values)


def discount(counts, back, discount_value):
    total = counts.sum(-1, keepdim=True)
    unique = (counts > 0).sum(-1, keepdim=True)
    denom = total.clamp_min(1)
    mass = torch.where(total > 0, discount_value * unique / denom, 1.)
    return (counts - discount_value).relu() / denom + mass * back, mass.squeeze(-1)


def suffix_branches(exact, canonical, allowed, cont_bins, p0, delta, discount_floor=.05):
    """Six compact distributions and the empirical statistics of their selected orders."""
    discounts = discount_floor + (.95 - discount_floor) * precise(delta).sigmoid()
    one = exact > 0
    skip = one & F.pad(one[:, :-2, :-2], (2, 0, 2, 0))[:, :one.size(1), :one.size(2)]
    # A skip matches the endpoints of a trigram. Guard the skipped boundary
    # independently, including the case of two adjacent short documents.
    skip = skip & F.pad(allowed[:, :, :-2], (2, 0))[:, :, :one.size(2)]
    masks = [exact >= k for k in range(1, 5)]
    six, five = exact >= 6, exact >= 5
    has6, has5 = six.any(-1, keepdim=True), five.any(-1, keepdim=True)
    long_mask = torch.where(has6, six, torch.where(has5, five, skip))
    long_d = torch.where(has6, discounts[5], torch.where(has5, discounts[4], discounts[6]))
    branches = []
    back = p0
    for i, mask in enumerate(masks):
        counts = bin_counts(mask.to(p0.dtype), cont_bins)
        back, mass = discount(counts, back, discounts[i])
        branches.append((back, counts, mask, mass))
    counts = bin_counts(long_mask.to(p0.dtype), cont_bins)
    long_back = torch.where(has5, back, branches[0][0])
    prob, mass = discount(counts, long_back, long_d)
    branches.append((prob, counts, long_mask, mass))
    back = p0
    selected = torch.zeros_like(one)
    selected_mass = torch.ones_like(p0[..., 0])
    for i in range(3):
        mask = canonical > i
        counts = bin_counts(mask.to(p0.dtype), cont_bins)
        back, mass = discount(counts, back, discounts[i + 7])
        present = mask.any(-1)
        selected = torch.where(present[..., None], mask, selected)
        selected_mass = torch.where(present, mass, selected_mass)
    branches.append((back, bin_counts(selected.to(p0.dtype), cont_bins), selected, selected_mass))
    return branches


class Pointer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.q = nn.Linear(c.hidden_size, c.pointer, bias=False)
        self.k = nn.Linear(c.hidden_size, c.pointer, bias=False)
        self.k_conv = CanonConv(c.pointer, c.pointer_canon_k) if c.pointer_canon_k > 1 else None
        self.null_key = nn.Parameter(torch.zeros(c.pointer))
        self.temperature = nn.Parameter(torch.tensor(math.log(math.expm1(1.))))
        self.distance_bias = nn.Parameter(torch.zeros(32))
        self.frequency_bias = nn.Parameter(torch.zeros(()))
        self.bonus = nn.Parameter(torch.zeros(3))
        self.stable_bins = c.use_copy_calib or c.lexical_mode == "compact_asym"

    def forward(self, query, key, valid, bins, freq, bucket, matches, doc=None):
        k = self.k(key)
        if self.k_conv is not None:
            k = self.k_conv(k, doc)
        q, k = rms(self.q(query)), rms(k)
        scale = F.softplus(precise(self.temperature)) / math.sqrt(q.size(-1))
        z = precise(q @ k.mT) * scale
        null = (precise(q) * precise(self.null_key)).sum(-1, keepdim=True) * scale
        z = z + self.distance_bias[bucket] + self.frequency_bias * freq
        for n in range(3):
            z = z + self.bonus[n] * (matches > n)
        p = torch.cat((z.masked_fill(~valid, -torch.inf), null), -1).softmax(-1)
        if self.stable_bins and p.is_cuda and not self.training:
            # CUDA scatter_add uses unordered floating-point atomics. Sum each
            # token's occurrences in a fixed order for bit-exact evaluation.
            order = bins.argsort(stable=True)
            lengths = torch.zeros_like(bins).scatter_add_(1, bins, torch.ones_like(bins))
            sorted_p = p.gather(-1, order[:, None].expand_as(z))
            mass = torch.segment_reduce(sorted_p, "sum", lengths=lengths[:, None].expand_as(z),
                                        axis=2, unsafe=True)
            return mass, p[..., -1]
        return bin_counts(p[..., :-1], bins), p[..., -1]


def branch_features(ids, bins, values, valid, other_mass, dist, pointer):
    # For suffixes values are empirical counts. Pointer entropy is conditional
    # on a non-null draw, but its modal mass remains unconditional.
    c = valid.sum(-1).to(values.dtype)
    u = (values > 0).sum(-1).to(values.dtype)
    prob = values / values.sum(-1, keepdim=True).clamp_min(1e-30)
    entropy = -(prob * prob.clamp_min(1e-30).log()).sum(-1) / u.clamp_min(2).log()
    mode, slot = (values if pointer else prob).max(-1)
    has_vote = u > 0
    slot = torch.where(has_vote, slot, torch.arange(ids.size(1), device=ids.device))
    candidate = ids.gather(1, slot)
    agree = valid & (bins[:, None, :] == slot[..., None]) & has_vote[..., None]
    recent = dist.expand_as(valid).masked_fill(~agree, 1000).amin(-1).to(values.dtype)
    features = (mode, c.log1p(), u/c.clamp_min(1), entropy, recent.log1p()/LOG_CONTEXT, other_mass)
    return candidate, c > 0, torch.stack(features, -1)


def log_mass(p):
    empty = p == 0
    return p.masked_fill(empty, 1).log().masked_fill(empty, -torch.inf)


def seg_cumsum(values, reset):
    """Inclusive within-document sums. Reset rows contain no observations.

    Quantize detached probabilities to 48 fractional bits before the scan. With
    <=1000 increments in [0,1] int64 cannot overflow, and subtracting a previous
    document's prefix is exact even when its probability mass changes.
    """
    scale = 1 << 48
    total = (values.double() * scale).round().long().cumsum(1)
    positions = torch.arange(values.size(1), device=values.device)
    start = (positions * reset).cummax(1).values
    base = total.gather(1, start[..., None].expand_as(total))
    return (total - base).to(values.dtype) / float(scale)


@torch.no_grad()
def copy_calibration(ids, bins, probs, null, candidates, avail):
    """Score only predictions from t-1, using the now visible x[t]."""
    t = ids.size(1)
    pos = torch.arange(t, device=ids.device)
    reset = (pos == 0) | (ids == 1) | F.pad(ids[:, :-1] == 1, (1, 0), value=True)
    # Pointer distributions are already summed into first-occurrence bins.
    # An unseen token has bin == t. Never gather a future column, even then.
    prev = bins[:, 1:]
    seen = prev < pos[1:]
    col = torch.where(seen, prev, 0)[..., None]
    mass = torch.cat([p[:, :-1].gather(-1, col) for p in probs[:4]], -1)
    suffix = avail[:, :-1, 4:]
    hits = suffix & (candidates[:, :-1, 4:] == ids[:, 1:, None])
    hit = torch.cat((mass * seen[..., None], hits), -1)
    opp = torch.cat((1. - null[:, :-1], suffix), -1)
    steps = F.pad(torch.cat((hit, opp), -1), (0, 0, 1, 0)).masked_fill(reset[..., None], 0.)
    cum_hit, cum_opp = seg_cumsum(steps, reset).chunk(2, -1)
    return (1. + cum_hit) / (3. + cum_opp), .25 * cum_opp.log1p()


def mix_copy(gen, log_w, null, copy, ids, y):
    """A single scatter to V for inference. Training stays entirely in token bins."""
    weights = log_w.exp()
    returned = (weights[..., 1:5] * null).sum(-1, keepdim=True)
    gen_weight = torch.logaddexp(log_w[..., :1], log_mass(returned))
    votes = sum(w * p for w, p in zip(weights[..., 1:].split(1, -1), copy))
    if y is None:
        mass = torch.zeros_like(gen).scatter_add_(-1, ids[:, None, :].expand_as(votes), votes)
    else:
        mass = (votes * (ids[:, None, :] == y[..., None])).sum(-1, keepdim=True)
    return torch.logaddexp(gen_weight + gen, log_mass(mass))



class IberiaForCausalLM(PreTrainedModel):
    config_class = IberiaConfig
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.hidden_size
        names = ("flat_ids", "offsets", "canon_map", "prefix_map", "suffix_map", "suffix4_map")
        for name, value in zip(names, decode_tables(c)):
            self.register_buffer(name, value, persistent=False)
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.head = nn.Linear(d, c.vocab_size, bias=False)
        self.morph_emb = nn.Embedding(c.morph_count, c.morph_dim)
        self.morph_x = nn.Parameter(torch.empty(c.morph_dim, d))
        self.morph_y = nn.Parameter(torch.empty(c.morph_dim, d))
        self.mos_base = nn.Embedding(c.vocab_size, c.morph_dim)
        self.mos_proj = nn.Linear(d, c.morph_dim, bias=False)
        self.mos_gate = nn.Linear(d, 2)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d))
        self.skips = nn.Parameter(torch.zeros(7, d))
        self.tables = nn.ModuleList(nn.Embedding(mod, c.table_dim) for mod in c.mods)
        self.engram = nn.ModuleList(Engram(c) for _ in DEPTHS)
        self.ple = nn.Linear(len(c.mods)*c.table_dim, c.ple_dim, bias=False)
        self.layers = nn.ModuleList(Block(c, i) for i in range(14))
        self.expert_banks = (nn.ModuleList(ExpertBank(c, i) for i in range(0, c.num_hidden_layers, 2))
                             if c.tied_expert_pairs else None)
        self.rosa = nn.ModuleList(Rosa(d) for _ in range(4))
        self.pointers = nn.ModuleList(Pointer(c) for _ in range(4))
        self.delta = nn.Parameter(torch.zeros(10))
        self.copy_gate = nn.Linear(d + 82 + (20 if c.use_copy_calib else 0), 32)
        self.copy_out = nn.Linear(32, 11)
        pos = torch.arange(c.max_position_embeddings)
        dist = (pos[:, None] - pos).clamp_min(0)
        self.register_buffer("distance", dist, persistent=False)
        self.register_buffer("bucket", (32 * dist.float().log1p() / LOG_CONTEXT).long().clamp_max(31),
                             persistent=False)
        half = c.head_dim // 2
        phase = pos[:, None] * c.rope_theta ** (-torch.arange(half).float() / half)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)
        self.register_buffer("rho", torch.tensor(1.), persistent=False)
        self._init_common()
        self.lang = None
        if c.use_lang_state:
            # Keep even nn.Linear's default initialization off the common RNG stream.
            device = self.tokens.weight.device
            devices = [device.index] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                self.lang = CausalLangState(c)
                if device.type != "meta":
                    g = torch.Generator(device=device).manual_seed(c.seed + 10007)
                    for m in (self.lang.state_proj, self.lang.pred):
                        m.weight.normal_(std=.02, generator=g)

    def get_input_embeddings(self):
        return self.tokens

    def get_output_embeddings(self):
        return self.head

    @torch.no_grad()
    def _init_common(self):
        std = .02 / math.sqrt(28)
        for m in self.modules():
            if isinstance(m, (nn.Embedding, nn.Linear)):
                m.weight.normal_(std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    m.bias.zero_()
        for m in (self.tokens, self.head, self.mos_base):
            m.weight.normal_(std=.007)
        for p in (self.morph_x, self.morph_y):
            p.normal_(std=.007 / math.sqrt(self.config.morph_dim))
        self.mos_gate.weight.zero_()
        self.mos_gate.bias[1] = -2
        self.copy_out.bias[1:] = -3
        if self.config.use_copy_calib:
            self.copy_gate.weight[:, -20:].zero_()
        for m in self.engram:
            m.write.weight.normal_(std=std)
        for i, layer in enumerate(self.layers):
            layer.head_gate.weight.zero_()
            layer.ffn.shared_gate.weight.zero_()
            if self.expert_banks is None or i % 2 == 0:
                bank = layer.ffn if self.expert_banks is None else self.expert_banks[i // 2]
                bank.expert_up.normal_(std=.02)
                bank.expert_down.normal_(std=std)
            for m in (layer.out_proj, layer.ffn.shared_down, layer.ple_out):
                m.weight.normal_(std=std)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        loaded = super().from_pretrained(*args, **kwargs)
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        # Align CPU mmap slices to keep BLAS reductions identical after export.
        with torch.no_grad():
            for p in model.parameters():
                if p.device.type == "cpu" and p.ndim >= 2 and p.data_ptr() % 64:
                    p.set_(p.clone())
        return loaded

    @torch.no_grad()
    def update_router_biases(self, eta, done):
        routers = [layer.ffn for layer in self.layers]
        loads = torch.stack([f.loads for f in routers])
        padding = torch.stack([f.padding for f in routers]).sum()
        rescued = torch.stack([f.zero_previous_step for f in routers]).sum()
        ratios = loads.amax(-1) / loads.float().mean(-1).clamp_min(1)
        extra = {}
        if self.config.lang_weighted_balance:
            counts = torch.stack([f.counts for f in routers])
            targets = torch.stack([f.targets for f in routers])
            extra["weighted_ratios"] = (counts / targets.clamp_min(1)).amax(-1)
        elif routers[-1].deep:
            for name in ("counts", "targets"):
                extra[name] = torch.stack([getattr(f, name) for f in routers[10:]])
        for f in routers:
            f.finish_step(eta, done)
        return loads, padding, rescued, ratios, extra

    def compose(self):
        m = F.embedding_bag(self.flat_ids, self.morph_emb.weight, self.offsets,
                            mode="mean", include_last_offset=True)
        return self.tokens.weight + m @ self.morph_x, self.head.weight + m @ self.morph_y, self.mos_base.weight + m

    def hidden(self, ids, embeddings, balance=None, expert_drop_prob=None, table_drop_probs=None):
        t = ids.size(1)
        if not 0 < t <= self.config.max_position_embeddings:
            raise ValueError("Invalid context length")
        doc, allowed, strict = boundaries(ids)
        x = rms(F.embedding(ids, embeddings))
        if x.is_cuda and torch.is_autocast_enabled():
            x = x.to(torch.get_autocast_dtype("cuda"))
        s = phi = prior = logits = controller = None
        if self.lang is not None:
            s, phi, prior, logits, controller = self.lang(x, allowed, self.rho if self.training else 1.)
        canon = self.canon_map[ids]
        suffix4 = self.suffix4_map[ids] if len(self.tables) == 11 else None
        keys = hash_keys(ids, doc, canon, self.prefix_map[ids], self.suffix_map[ids], suffix4, self.config.mods)
        reads = [rms(tab(key % tab.num_embeddings)).to(x.dtype) for tab, key in zip(self.tables, keys)]
        memory = torch.cat(reads, -1)
        if self.training and table_drop_probs is not None:
            keep = keep_mask((*ids.shape, len(reads)), table_drop_probs)
            # Mask the whole vector before PLE or any depth-specific split.
            memory = (memory.view(*keep.shape, -1) * keep[..., None].to(memory.dtype)).flatten(-2)
        ple = rms(self.ple(memory))
        slices = memory.view(*ids.shape, len(self.tables), len(DEPTHS), -1).transpose(-3, -2).flatten(-2).unbind(2)
        exact, canonical = suffix_lengths(ids, strict), suffix_lengths(canon, strict)
        er, cr = rosa_lookup(exact), rosa_lookup(canonical)
        x0 = x + self.lag.to(x.dtype) * lagged(x, doc) + self.lag2.to(x.dtype) * lagged(x, doc, 2)
        h, v0, mid = x0, None, None
        history, routes, auxiliary = [], [], []
        for i, layer in enumerate(self.layers):
            if i >= 7:
                h = h + self.skips[13-i].to(h.dtype) * history[13-i]
            if i in (0, 7):
                source, k = (x, 0) if i == 0 else (mid, 2)
                h = h + self.rosa[k](h, source, er) + self.rosa[k+1](h, source, cr)
            if i in DEPTHS:
                j = DEPTHS.index(i)
                cond = self.lang.engram[j] if s is not None else None
                h = self.engram[j](h, slices[j], doc, s, cond)
            conditioning = None
            if s is not None:
                conditioning = (self.lang.router[i], self.lang.shared_gate[i], self.lang.ple_gate[i])
            bank = self.expert_banks[i // 2] if self.expert_banks is not None else None
            h, v0, idx, aux = layer(h, x0, v0, doc, allowed, self.cos[:t], self.sin[:t], ple,
                                   s, phi, conditioning, controller, balance, bank, expert_drop_prob)
            if aux is not None:
                auxiliary.append(aux)
            routes.append(idx)
            if i < 7:
                history.append(h)
            if i == 6:
                mid = h
        h = self.engram[3](h, slices[3], doc, s, self.lang.engram[3] if s is not None else None)
        router_aux = torch.stack(auxiliary).mean() if auxiliary else h.new_zeros(())
        return rms(h), rms(mid), (allowed, strict, exact, canonical, doc), s, prior, logits, routes, router_aux

    def copy_branches(self, ids, final, mid, context, bins=None):
        allowed, strict, exact, canonical, doc = context
        t = ids.size(1)
        dist, bucket = self.distance[:t, :t], self.bucket[:t, :t]
        if bins is None:
            bins = token_bins(ids, allowed)
        cont_bins = F.pad(bins[:, 1:], (0, 1))
        counts = bin_counts(allowed.to(precise(final).dtype), bins)
        p0 = counts / counts.sum(-1, keepdim=True)
        freq = counts.gather(-1, bins[:, None, :].expand_as(counts)).log1p()
        cont_freq = F.pad(freq[:, :, 1:], (0, 1))
        probs, nulls, info = [], [], []
        for i, ptr in enumerate(self.pointers):
            query, key = (mid if i == 2 else final), (mid if i >= 2 else final)
            valid, index, f = (strict, cont_bins, cont_freq) if i else (allowed, bins, freq)
            p, null = ptr(query, key, valid, index, f, bucket, exact, doc)
            probs.append(p)
            nulls.append(null)
            info.append(branch_features(ids, index, p, valid, null, dist, True))
        for p, empirical, mask, mass in suffix_branches(
                exact, canonical, allowed, cont_bins, p0, self.delta, self.config.discount_floor):
            probs.append(p)
            info.append(branch_features(ids, cont_bins, empirical, mask, mass, dist, False))
        candidates, avail, features = (torch.stack(items, dim=2) for items in zip(*info))
        agree = (candidates[..., :, None] == candidates[..., None, :]) & avail[..., None, :]
        agreement = (agree.sum(-1) - 1) / (avail.sum(-1, keepdim=True) - 1).clamp_min(1)
        return probs, torch.stack(nulls, -1), candidates, avail, features, agreement

    def generator(self, x, a, b, targets, s, prior):
        z = precise(F.linear(x, a))
        morph = self.mos_proj(x)
        if s is not None:
            z = z + precise(prior.to(self.lang.prior.dtype) @ self.lang.prior)
            gamma, beta = F.linear(s, self.lang.film).chunk(2, -1)
            morph = (1 + gamma) * morph + beta
        z1 = z.logsumexp(-1, keepdim=True)
        p = (z if targets is None else z.gather(-1, targets)) - z1
        z = precise(F.linear(morph, b))
        z2 = z.logsumexp(-1, keepdim=True)
        q = (z if targets is None else z.gather(-1, targets)) - z2
        pi = precise(self.mos_gate(x)).log_softmax(-1)
        return torch.logaddexp(p + pi[..., :1], q + pi[..., 1:]), z1, z2, pi[..., 1:].exp()

    def predict(self, ids, y=None):
        return self._predict(ids, y, None)[:-1]

    def _predict(self, ids, y, balance, expert_drop_prob=None, table_drop_probs=None):
        embeddings, a, b = self.compose()
        x, mid, context, s, prior, logits, routes, router_aux = self.hidden(
            ids, embeddings, balance, expert_drop_prob, table_drop_probs)
        bins = token_bins(ids, context[0])
        probs, null, candidates, avail, features, agree = self.copy_branches(ids, x, mid, context, bins)
        targets = torch.cat((y[..., None], candidates), -1) if y is not None else None
        chunks = []
        size = self.config.vocab_chunk
        for start in range(0, ids.numel(), size):
            sl = slice(start, start + size)
            chunks.append(self.generator(
                x.flatten(0, 1)[sl], a, b, None if targets is None else targets.flatten(0, 1)[sl],
                None if s is None else s.flatten(0, 1)[sl], None if prior is None else prior.flatten(0, 1)[sl]
            ))
        gathered, z1, z2, pi2 = (torch.cat(parts).view(*ids.shape, -1) for parts in zip(*chunks))
        if y is None:
            gen, verify = gathered, gathered.gather(-1, candidates)
        else:
            gen, verify = gathered[..., :1], gathered[..., 1:]
        f = torch.cat((verify[..., None], features[..., :-1], agree[..., None], features[..., -1:]), -1)
        f = torch.cat((f.masked_fill(~avail[..., None], 0).flatten(-2), z1 / 10, z2 / 10), -1)
        if self.config.use_copy_calib:
            rate, support = copy_calibration(ids, bins, probs, null, candidates, avail)
            f = torch.cat((f, rate, support), -1)
        hidden = self.copy_gate(torch.cat((x, f.to(x.dtype)), -1))
        if s is not None:
            hidden = hidden + F.linear(s, self.lang.copy_gate)
        scores = precise(self.copy_out(F.silu(hidden)))
        log_w = scores.masked_fill(~F.pad(avail, (1, 0), value=True), -torch.inf).log_softmax(-1)
        result = mix_copy(gen, log_w, null, probs, ids, y)
        z_loss = z1.square().mean() + z2.square().mean()
        return result, z_loss, pi2.squeeze(-1), log_w.exp(), logits, routes, router_aux

    def objective(self, ids, y, row_weights=None, lang=None, wiki=None, cooldown=0., return_stats=False,
                  expert_drop_prob=None, table_drop_probs=None):
        balance = None
        if self.training and self.config.lang_weighted_balance:
            if lang is None or lang.shape != (ids.size(0),):
                raise ValueError("Weighted balancing requires one language per training row")
            balance = torch.where(lang == 0, 4/7, 2.)
        elif self.training and self.config.router_aux_weight:
            balance = torch.ones(ids.size(0), device=ids.device)
        logp, z_loss, pi2, weights, logits, _, router_aux = self._predict(
            ids, y, balance, expert_drop_prob, table_drop_probs)
        nll = -logp.squeeze(-1)
        if row_weights is not None and row_weights.shape != (ids.size(0),):
            raise ValueError("Expected one weight per row")
        weighted = nll if row_weights is None else nll * row_weights[:, None]
        loss = weighted.mean() + 1e-4 * (1 - .5 * cooldown) * z_loss
        if self.training and self.config.router_aux_weight:
            loss = loss + self.config.router_aux_weight * router_aux
        ce = bce = acc = reg_acc = count = loss.new_zeros(())
        if self.training and logits is not None and lang is not None and wiki is not None:
            valid = (content_positions(ids) >= 4) & (ids != 1)
            count = valid.sum()
            mask = valid.to(logits.dtype) / count.clamp_min(1)
            yl, yw = lang[:, None].expand_as(ids), wiki[:, None].expand_as(ids)
            ce = (F.cross_entropy(logits[..., :4].transpose(1, 2), yl, reduction="none") * mask).sum()
            bce = (F.binary_cross_entropy_with_logits(logits[..., 4], yw.float(), reduction="none") * mask).sum()
            acc = ((logits[..., :4].argmax(-1) == yl) * mask).sum()
            reg_acc = (((logits[..., 4] > 0) == yw.bool()) * mask).sum()
            loss = loss + .02 * ce + .01 * bce
        if return_stats:
            rare = y >= 4096
            stats = torch.stack((nll.mean(), z_loss, ce, bce, acc, reg_acc, count, pi2.mean(),
                                 (pi2 * rare).sum(), rare.sum(), *weights.mean((0, 1)).unbind(), router_aux))
            return loss, nll.detach(), stats.detach()
        return loss, nll.detach()

    def forward(self, input_ids, labels=None):
        logits = self.predict(input_ids)[0]
        loss = None
        if labels is not None:
            loss = F.nll_loss(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logits)


# Include this standalone module when a caller uses HF save_pretrained directly.
IberiaConfig.register_for_auto_class()
IberiaForCausalLM.register_for_auto_class("AutoModelForCausalLM")
