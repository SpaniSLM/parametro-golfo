# SPDX-License-Identifier: Apache-2.0
"""Self-contained MorfMoRE causal LM for Transformers 4.x.

Backbone and dispatch derived from Golfo MoE, Pícaro (ArthurOstapenko),
Cauce Léxico (@EduardGilM) and Brétema (@rubenfb23), Apache-2.0.
"""

import base64
import math
import sys
import zlib
from array import array

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class MorfMoREConfig(PretrainedConfig):
    model_type = "morfmore"

    def __init__(
        self, vocab_size=16384, hidden_size=640, num_hidden_layers=12, head_dim=64,
        num_key_value_heads=5, num_pools=2, moe_experts=64, moe_topk=4,
        moe_expert_ffn=448, moe_shared_ffn=768, ffn_act="relu2", skip_mode="unet",
        use_morph_embed=True, morph_dim=128, morph_count=28286, morph_csr_b64=None,
        canon_map_b64=None, use_mos_morph=True, mos_rank=128, use_tn_ple=True,
        tn_rank=48, ple_dim=64, use_copy_abstain=True, pointer=64, pointer_scale=1.65,
        logit_calib=True, sim_router_weight=0.0, aux_loss_weight=0.0, z_loss_weight=1e-4,
        max_position_embeddings=1000, rope_theta=10000.0, tie_word_embeddings=True,
        bos_token_id=0, eos_token_id=1, attn_block_size=0, use_depth_input=False,
        tn_residue_mods=(16381, 16411), copy_mode="v1", pointer_heads=2, **kwargs,
    ):
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id,
                         tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.use_cache = False
        self.auto_map = {
            "AutoConfig": "modeling_morfmore.MorfMoREConfig",
            "AutoModelForCausalLM": "modeling_morfmore.MorfMoRELM",
        }
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.head_dim = head_dim
        self.num_attention_heads = hidden_size // head_dim
        self.num_key_value_heads = num_key_value_heads
        self.num_pools = num_pools
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.moe_expert_ffn = moe_expert_ffn
        self.moe_shared_ffn = moe_shared_ffn
        self.ffn_act = ffn_act
        self.skip_mode = skip_mode
        self.use_morph_embed = use_morph_embed
        self.morph_dim = morph_dim
        self.morph_count = morph_count
        self.morph_csr_b64 = morph_csr_b64
        self.canon_map_b64 = canon_map_b64
        self.use_mos_morph = use_mos_morph
        self.mos_rank = mos_rank
        self.use_tn_ple = use_tn_ple
        self.tn_rank = tn_rank
        self.ple_dim = ple_dim
        self.use_copy_abstain = use_copy_abstain
        self.pointer = pointer
        self.pointer_scale = pointer_scale
        self.attn_block_size = attn_block_size
        self.use_depth_input = use_depth_input
        self.tn_residue_mods = list(tn_residue_mods)
        self.copy_mode = copy_mode
        self.pointer_heads = pointer_heads
        if copy_mode not in ("v1", "v2") or (copy_mode == "v2" and pointer_heads != 2):
            raise ValueError("Invalid copy mode or pointer count")
        if attn_block_size < 0 or len(tn_residue_mods) != 2 or min(tn_residue_mods) < 1:
            raise ValueError("Invalid block size or residue moduli")
        self.logit_calib = logit_calib
        self.sim_router_weight = sim_router_weight
        self.aux_loss_weight = aux_loss_weight
        self.z_loss_weight = z_loss_weight
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        if head_dim % 2 or hidden_size % (head_dim * num_key_value_heads):
            raise ValueError("Invalid RoPE/GQA dimensions")
        if not 1 <= num_pools <= num_hidden_layers or not 1 <= moe_topk <= moe_experts:
            raise ValueError("Invalid pool or router dimensions")
        if ffn_act not in ("relu2", "xielu") or skip_mode not in ("unet", "depth_attn"):
            raise ValueError("Unknown activation or skip mode")
        if use_mos_morph and (not use_morph_embed or morph_dim != mos_rank):
            raise ValueError("MoS-Morph requires MorphEmbed of the same rank")


def unpack_table(data, code):
    values = array(code)
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    return torch.tensor(values, dtype=torch.long)


def decode_tables(c):
    # The first V+1 signed 32-bit words delimit the unsigned 16-bit multiset.
    if not c.morph_csr_b64 or not c.canon_map_b64:
        raise ValueError("Missing tokenizer tables. Construct the config with morfmore.budget.preset")
    raw = zlib.decompress(base64.b64decode(c.morph_csr_b64))
    cut = 4 * (c.vocab_size + 1)
    offsets = unpack_table(raw[:cut], "i")
    grams = unpack_table(raw[cut:], "H")
    canon = unpack_table(zlib.decompress(base64.b64decode(c.canon_map_b64)), "H")
    if canon.numel() != c.vocab_size:
        raise ValueError("Invalid canonical table")
    return grams, offsets, canon


def precise(x):
    return x if x.dtype == torch.float64 else x.float()


def rms(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)


def rotate(x, cos, sin):
    a, b = rms(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def lagged(x, doc, offset=1):
    if offset >= x.size(1):
        return torch.zeros_like(x)
    valid = doc[:, offset:] == doc[:, :-offset]
    return F.pad(x[:, :-offset] * valid.unsqueeze(-1), (0, 0, offset, 0))


class CanonConv(nn.Module):
    def __init__(self, d):
        super().__init__()
        w = torch.zeros(4, d)
        w[0] = 1
        self.weight = nn.Parameter(w)

    def forward(self, x, doc):
        w = self.weight.to(x.dtype)
        y = x * w[0]
        for i in range(1, min(4, x.size(1))):
            y = torch.addcmul(y, lagged(x, doc, i), w[i])
        return y


class Activation(nn.Module):
    def __init__(self, kind, experts=None):
        super().__init__()
        self.kind = kind
        if kind == "xielu":
            shape = () if experts is None else (experts, 1, 1)
            init = math.log(math.expm1(0.8))
            self.alpha_p = nn.Parameter(torch.full(shape, init))
            self.alpha_n = nn.Parameter(torch.full(shape, init))

    def forward(self, x, indices=None):
        if self.kind == "relu2":
            return F.relu(x).square()
        ap = F.softplus(self.alpha_p).to(x.dtype)
        an = F.softplus(self.alpha_n).to(x.dtype)
        if indices is not None:
            ap = ap.flatten()[indices, None]
            an = an.flatten()[indices, None]
        neg = torch.expm1(x.clamp(-10, 0)) - x
        return 0.5 * x + torch.where(x > 0, ap * x.square(), an * neg)


def use_grouped_mm(x):
    return (x.is_cuda and torch.is_autocast_enabled()
            and torch.get_autocast_dtype("cuda") == torch.bfloat16 and hasattr(F, "grouped_mm"))


class ExpertPool(nn.Module):
    """Only the model owns these weights. Blocks pass the pool by argument."""

    def __init__(self, c):
        super().__init__()
        e, h, d = c.moe_experts, c.moe_expert_ffn, c.hidden_size
        self.w_up = nn.Parameter(torch.empty(e, h, d))
        self.w_down = nn.Parameter(torch.empty(e, d, h))
        nn.init.normal_(self.w_up, std=0.02)
        nn.init.normal_(self.w_down, std=0.02 / math.sqrt(2 * c.num_hidden_layers))
        self.act = Activation(c.ffn_act, e)

    def grouped(self, x, idx, load, order):
        ends = load.cumsum(0, dtype=torch.int32)
        rows = x.index_select(0, order // idx.size(1)).bfloat16()
        h = F.grouped_mm(rows, self.w_up.bfloat16().mT, offs=ends)
        mid = self.act(h, idx.flatten()[order]).bfloat16()
        out = F.grouped_mm(mid, self.w_down.bfloat16().mT, offs=ends)
        return torch.empty_like(out).index_copy_(0, order, out)

    def dispatch(self, x, idx, load):
        e, _, d = self.w_up.shape
        flat = idx.flatten()
        order = flat.argsort(stable=True)
        if use_grouped_mm(x):
            return self.grouped(x, idx, load, order), 0

        # Aligned padded BMM for eager CPU/FP32. Only real assignments are gathered.
        m = ((int(load.max().item()) + 15) // 16) * 16
        rank = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=x.device))
        slot = flat * m + rank - (load.cumsum(0) - load)[flat]
        rows = x.new_zeros(e * m, d).index_copy_(0, slot, x.repeat_interleave(idx.size(1), dim=0))
        mid = self.act(torch.bmm(rows.view(e, m, d), self.w_up.mT))
        out = torch.bmm(mid, self.w_down.mT).view(-1, d)
        return out.index_select(0, slot), e * m - flat.numel()


class MoRE(nn.Module):
    def __init__(self, c):
        super().__init__()
        e, d = c.moe_experts, c.hidden_size
        self.router = nn.Linear(d, e, bias=False, dtype=torch.float32)
        self.register_buffer("router_bias", torch.zeros(e, dtype=torch.float32))
        self.register_buffer("_load_acc", torch.zeros(e, dtype=torch.long), persistent=False)
        self.register_buffer("_pad_acc", torch.zeros((), dtype=torch.long), persistent=False)
        self.topk = c.moe_topk
        self.sim_weight = c.sim_router_weight
        self.aux_weight = c.aux_loss_weight / c.num_hidden_layers
        self.depth_input = nn.Parameter(torch.zeros(d)) if c.use_depth_input else None
        self.depth_scale = nn.Parameter(torch.zeros(d))
        self.shared = nn.Sequential()
        self.shared.add_module("up", nn.Linear(d, c.moe_shared_ffn, bias=False))
        self.shared.add_module("act", Activation(c.ffn_act))
        self.shared.add_module("down", nn.Linear(c.moe_shared_ffn, d, bias=False))

    def routed(self, z, pool):
        if self.depth_input is not None:
            z = z + self.depth_input.to(z.dtype)
        x = z.flatten(0, -2)
        with torch.autocast(x.device.type, enabled=False):
            scores = F.linear(x.float(), self.router.weight.float()).sigmoid()
            idx = (scores + self.router_bias.float()).topk(self.topk, dim=-1).indices
            weights = scores.gather(1, idx)
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
            sim = scores.new_zeros(())
            if self.training and self.sim_weight > 0:
                sample = torch.linspace(0, len(x) - 1, min(64, len(x)), device=x.device).long()
                u = F.normalize(x.detach()[sample].float(), dim=-1)
                p = F.normalize(scores[sample], dim=-1)
                sim = self.sim_weight * F.mse_loss(p @ p.T, (u @ u.T).clamp_min(0))
        flat = idx.flatten()
        # Fixed-size histogram avoids data-dependent output shapes in the compiled path.
        load = self._load_acc.new_zeros(self._load_acc.shape).scatter_add_(0, flat, torch.ones_like(flat))
        if self.training and self.aux_weight > 0:
            probs = scores / scores.sum(-1, keepdim=True).clamp_min(1e-12)
            frac = load.float() / max(1, flat.numel())
            sim = sim + self.aux_weight * (scores.size(-1) * (frac * probs.mean(0)).sum())
        out, pad = pool.dispatch(x, idx, load)
        if self.training:
            self._load_acc.add_(load)
            self._pad_acc.add_(pad)
        mixed = (out.view(len(x), self.topk, -1) * weights.to(out.dtype).unsqueeze(-1)).sum(1)
        return mixed.view_as(z), sim

    def forward(self, z, pool):
        routed, sim = self.routed(z, pool)
        return self.shared(z) + (1 + self.depth_scale.to(z.dtype)) * routed, sim


class TNMemory(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.vocab = c.vocab_size
        self.factors = nn.ModuleList(nn.Embedding(self.vocab, c.tn_rank) for _ in range(3))
        self.residues = nn.ModuleList(nn.Embedding(mod, 16) for mod in tuple(c.tn_residue_mods))

    def forward(self, ids, doc, canon):
        current = canon[ids]
        u0, u1, u2 = self.factors
        bigram = u0(current) * lagged(u1(current), doc)
        trigram = bigram * lagged(u2(current), doc, 2)
        pair = ids + self.vocab * F.pad(ids[:, :-1], (1, 0))
        valid = F.pad(doc[:, 1:] == doc[:, :-1], (1, 0))
        crt = torch.cat([tab(pair % tab.num_embeddings) for tab in self.residues], -1)
        return torch.cat((bigram, trigram, crt * valid[..., None]), -1)


class PLE(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, h = c.hidden_size, c.ple_dim
        self.gate = nn.Linear(d, h, bias=False)
        self.read = nn.Linear(2 * c.tn_rank + 32, h, bias=False)
        self.write = nn.Linear(h, d, bias=False)

    def forward(self, h, memory):
        return h + self.write(F.silu(self.gate(rms(h))) * self.read(memory))


def causal_sdpa(q, k, v, allowed, bs):
    if not bs:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None])
    t = q.size(2)
    parts = []
    for a in range(0, t, bs):
        b = min(a + bs, t)
        parts.append(F.scaled_dot_product_attention(
            q[:, :, a:b], k[:, :, :b], v[:, :, :b], attn_mask=allowed[:, None, a:b, :b]
        ))
    return torch.cat(parts, dim=2)


class Block(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        d, heads = c.hidden_size, c.num_attention_heads
        self.pool_id = i * c.num_pools // c.num_hidden_layers
        self.ple = PLE(c) if c.use_tn_ple else None
        self.mix = nn.Parameter(torch.zeros(d))
        self.canon_a = CanonConv(d)
        self.canon_f = CanonConv(d)
        self.kv = c.num_key_value_heads * c.head_dim
        self.head_dim = c.head_dim
        self.attn_block_size = c.attn_block_size
        self.rep = heads // c.num_key_value_heads
        self.qkv = nn.Linear(d, d + 2 * self.kv, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.gain = nn.Parameter(torch.full((heads, 1, 1), 1.5))
        self.v_lambda = nn.Parameter(torch.full((1, c.num_key_value_heads, 1, 1), 0.15)) if i else None
        self.gate = nn.Linear(heads, heads, bias=False)
        self.ffn = MoRE(c)
        if c.skip_mode == "depth_attn":
            self.query = nn.Parameter(torch.zeros(d))

    def forward(self, h, start, v0, doc, allowed, cos, sin, memory, pool):
        if self.ple is not None:
            h = self.ple(h, memory)
        h = h + self.mix.to(h.dtype) * start
        z = self.canon_a(rms(h), doc)
        b, t, d = h.shape
        q, k, v = (
            s.view(b, t, -1, self.head_dim).transpose(1, 2)
            for s in self.qkv(z).split((d, self.kv, self.kv), -1)
        )
        if v0 is None:
            v0 = v
        else:
            v = torch.lerp(v, v0, self.v_lambda.to(v.dtype))
        q = rotate(q, cos.to(q.dtype), sin.to(q.dtype)) * self.gain.to(q.dtype)
        k = rotate(k, cos.to(k.dtype), sin.to(k.dtype))
        values = v.repeat_interleave(self.rep, 1)
        a = causal_sdpa(q, k.repeat_interleave(self.rep, 1), values, allowed, self.attn_block_size)
        unit = F.normalize(precise(values), dim=-1, eps=1e-6).to(a.dtype)
        a = (a - (a * unit).sum(-1, keepdim=True) * unit).transpose(1, 2)
        gates = 2 * self.gate(z[..., :self.gate.in_features]).sigmoid()
        h = h + self.proj((a * gates.unsqueeze(-1)).reshape(b, t, d))
        ffn, sim = self.ffn(self.canon_f(rms(h), doc), pool)
        return h + ffn, v0, sim


def suffix_matches(ids, allowed, dtype=torch.float32):
    """Uniform over longest matching ends j < t. Resolve modal ties by earliest j."""
    b, t = ids.shape
    pos = torch.arange(t, device=ids.device)
    match = (ids[:, :, None] == ids[:, None, :]) & allowed.tril(-1)
    lengths = match.to(torch.int32)
    for _ in range(3):
        match = match & F.pad(match[:, :-1, :-1], (1, 0, 1, 0))
        lengths = lengths + match
    longest = lengths.amax(-1)
    chosen = (lengths == longest.unsqueeze(-1)) & (lengths > 0)
    count = chosen.sum(-1).to(dtype)
    last = (chosen * pos.int()).amax(-1)
    continuation = F.pad(ids[:, 1:], (0, 1))
    # Compact equal token IDs to the same bin. Only selected positions vote.
    ordered, perm = continuation.sort(-1)
    bins = F.pad((ordered[:, 1:] != ordered[:, :-1]).long().cumsum(-1), (1, 0))
    bins = torch.empty_like(bins).scatter_(1, perm, bins)[:, None, :].expand(b, t, t)
    votes = torch.zeros_like(lengths).scatter_add_(-1, bins, chosen.int())
    support, best = (votes.gather(-1, bins) * chosen).max(-1)
    valid = longest > 0
    candidate = torch.where(valid, continuation.gather(1, best), ids)
    recency = torch.where(valid, pos - last, 0).to(dtype).log1p()
    features = (longest.to(dtype) / 4, recency, support / count.clamp_min(1), count.log1p())
    return chosen.to(dtype) / count.clamp_min(1)[..., None], continuation, candidate, features, valid


def token_bins(tokens):
    ordered, perm = tokens.sort(-1)
    groups = F.pad((ordered[:, 1:] != ordered[:, :-1]).long().cumsum(-1), (1, 0))
    return torch.empty_like(groups).scatter_(1, perm, groups)


def modal_features(prob, valid, tokens, bins, distance):
    """Sum duplicate votes, breaking modal ties at the earliest eligible position."""
    index = bins[:, None, :].expand_as(prob)
    totals = torch.zeros_like(prob).scatter_add_(-1, index, prob)
    conf, best = totals.gather(-1, index).masked_fill(~valid, 0).max(-1)
    candidate = tokens.gather(1, best)
    same = valid & (tokens[:, None, :] == candidate[..., None])
    last_dist = distance.expand_as(valid).masked_fill(~same, tokens.size(1)).amin(-1)
    available = valid.any(-1)
    recency = last_dist.masked_fill(~available, 0).to(prob.dtype).log1p() / math.log(1001)
    return candidate.masked_fill(~available, 0), conf, recency, available


def log_mass(p):
    # Avoid log(0) gradients without adding a probability floor to the mixture.
    empty = p == 0
    return p.masked_fill(empty, 1).log().masked_fill(empty, -torch.inf)


class MorfMoRELM(PreTrainedModel):
    config_class = MorfMoREConfig
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.hidden_size
        grams, offsets, canon = decode_tables(c)
        self.register_buffer("flat_ids", grams, persistent=False)
        self.register_buffer("offsets", offsets, persistent=False)
        self.register_buffer("canon_map", canon, persistent=False)
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.head = None if c.tie_word_embeddings else nn.Linear(d, c.vocab_size, bias=False)
        if c.use_morph_embed:
            self.morph_emb = nn.Embedding(c.morph_count, c.morph_dim)
            self.morph_proj = nn.Linear(c.morph_dim, d, bias=False)
            if self.head is not None:
                self.head_morph_proj = nn.Linear(c.morph_dim, d, bias=False)
        if c.use_mos_morph:
            self.mos_base = nn.Embedding(c.vocab_size, c.mos_rank)
            self.mos_proj = nn.Linear(d, c.mos_rank, bias=False)
            self.mos_gate = nn.Linear(d, 2)
        if c.logit_calib:
            self.calib = nn.Parameter(torch.zeros(2))
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d))
        self.tn = TNMemory(c) if c.use_tn_ple else None
        self.pools = nn.ModuleList(ExpertPool(c) for _ in range(c.num_pools))
        self.layers = nn.ModuleList(Block(c, i) for i in range(c.num_hidden_layers))
        if c.skip_mode == "unet":
            self.skips = nn.Parameter(torch.zeros(c.num_hidden_layers // 2))
        if c.use_copy_abstain and c.copy_mode == "v2":
            self.pointer = nn.Linear(d, 2 * c.pointer_heads * c.pointer, bias=False)
            self.distance_bias = nn.Parameter(torch.zeros(2, 32))
            self.frequency_bias = nn.Parameter(torch.zeros(2))
            self.suffix_decay = nn.Parameter(torch.full((4,), math.log(math.expm1(0.01))))
            self.abstain = nn.Sequential(nn.Linear(d + 26, 32), nn.SiLU(), nn.Linear(32, 7))
            pos = torch.arange(c.max_position_embeddings)
            dist = (pos[:, None] - pos).clamp_min(0)
            self.register_buffer("dist_bucket", (1 + dist).log2().long().clamp_max(31), persistent=False)
            self.register_buffer("distance", dist, persistent=False)
        elif c.use_copy_abstain:
            self.pointer = nn.Linear(d, 3 * c.pointer, bias=False)
            self.abstain = nn.Sequential(nn.Linear(d + 10, 32), nn.SiLU(), nn.Linear(32, 3))
        t, half = c.max_position_embeddings, c.head_dim // 2
        phase = torch.arange(t)[:, None] * c.rope_theta ** (-torch.arange(half).float() / half)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)
        self.register_buffer("tri", torch.ones(t, t, dtype=torch.bool).tril(), persistent=False)
        self.reset_parameters()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        loaded = super().from_pretrained(*args, **kwargs)
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        # CPU BLAS can change reduction order for unaligned safetensors mmap slices.
        # Align once at load time, including the small PLE and router matrices.
        with torch.no_grad():
            for p in model.parameters():
                if p.device.type == "cpu" and p.ndim >= 2 and p.data_ptr() % 64:
                    p.set_(p.clone())
        return loaded

    def get_input_embeddings(self):
        return self.tokens

    @torch.no_grad()
    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    module.bias.zero_()
        self.tokens.weight.normal_(std=0.007)
        if self.head is not None:
            self.head.weight.normal_(std=0.007)
        if self.config.use_morph_embed:
            self.morph_proj.weight.normal_(std=0.007 / math.sqrt(self.config.morph_dim))
            if self.head is not None:
                self.head_morph_proj.weight.normal_(std=0.007 / math.sqrt(self.config.morph_dim))
        if self.config.use_mos_morph:
            self.mos_base.weight.normal_(std=0.007)
            self.mos_proj.weight.normal_(std=0.02 / math.sqrt(self.config.hidden_size))
            self.mos_gate.weight.zero_()
            self.mos_gate.bias[1] = -2
        if self.config.use_copy_abstain:
            self.abstain[-1].weight.normal_(std=0.01)
            self.abstain[-1].bias[1:] = -3
        for layer in self.layers:
            layer.gate.weight.zero_()
            for proj in (layer.proj, layer.ffn.shared.down):
                proj.weight.normal_(std=0.02 / math.sqrt(2 * len(self.layers)))
            if layer.ple is not None:
                layer.ple.write.weight.normal_(std=0.005 / math.sqrt(len(self.layers)))

    @torch.no_grad()
    def update_router_biases(self, gamma):
        routes = [layer.ffn for layer in self.layers]
        loads = torch.stack([f._load_acc for f in routes])
        padding = torch.stack([f._pad_acc for f in routes]).sum()
        mean = loads.float().mean(-1, keepdim=True)
        for f, delta in zip(routes, (mean - loads).sign().unbind()):
            f.router_bias.add_(delta, alpha=gamma)
            f._load_acc.zero_()
            f._pad_acc.zero_()
        ratios = loads.amax(-1, keepdim=True) / mean.clamp_min(1)
        self.last_load_ratio = ratios.mean().item()
        self.max_layer_load_ratio = ratios.max().item()
        active = loads.sum().item()
        return active + padding.item(), active

    def compose(self):
        a = self.tokens.weight
        head = None if self.head is None else self.head.weight
        b = None
        if self.config.use_morph_embed:
            m = F.embedding_bag(self.flat_ids, self.morph_emb.weight, self.offsets,
                                mode="mean", include_last_offset=True)
            a = a + self.morph_proj(m)
            if head is not None:
                head = head + self.head_morph_proj(m)
            if self.config.use_mos_morph:
                b = self.mos_base.weight + m
        return a, a if head is None else head, b

    def hidden(self, ids, embeddings):
        t = ids.size(1)
        if not 0 < t <= self.config.max_position_embeddings:
            raise ValueError("Invalid context length")
        doc = (ids == self.config.eos_token_id).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]) & self.tri[:t, :t]
        x = rms(F.embedding(ids, embeddings))
        if x.is_cuda and torch.is_autocast_enabled():
            x = x.to(torch.get_autocast_dtype("cuda"))
        h = x + self.lag.to(x.dtype) * lagged(x, doc) + self.lag2.to(x.dtype) * lagged(x, doc, 2)
        memory = self.tn(ids, doc, self.canon_map) if self.tn is not None else None
        start, v0 = h, None
        history, keys = [], []
        sim = x.new_zeros((), dtype=torch.float32)
        for i, layer in enumerate(self.layers):
            if self.config.skip_mode == "depth_attn":
                history.append(h)
                keys.append(rms(h))
                scores = torch.stack([(key * layer.query.to(h.dtype)).sum(-1) for key in keys], -1)
                weights = precise(scores).softmax(-1).to(h.dtype).split(1, -1)
                h = sum(w * state for w, state in zip(weights, history))
            else:
                j = len(self.layers) - i - 1
                if j < len(self.skips):
                    h = h + self.skips[j].to(h.dtype) * history[j]
            h, v0, reg = layer(h, start, v0, doc, allowed, self.cos[:t], self.sin[:t],
                               memory, self.pools[layer.pool_id])
            sim = sim + reg
            if self.config.skip_mode == "unet" and i < len(self.skips):
                history.append(h)
        return rms(h), doc, allowed, sim

    def copy_v2(self, x, ids, allowed):
        t = ids.size(1)
        dist = self.distance[:t, :t]
        bucket = self.dist_bucket[:t, :t]
        strict = allowed.tril(-1)
        cont = F.pad(ids[:, 1:], (0, 1))
        match = (ids[:, :, None] == ids[:, None, :]) & allowed
        # For j <= t, start with the count through j, then add matches in (j,t].
        prior = match.sum(-1, dtype=torch.int32) - 1
        counts = match.cumsum(1, dtype=torch.int32) + prior[:, None, :]
        q0, k0, q1, k1 = self.pointer(x).chunk(4, -1)
        branches = []
        for i, (q, k, mask, tokens) in enumerate(((q0, k0, allowed, ids), (q1, k1, strict, cont))):
            scores = precise(rms(q) @ rms(k).mT) * (self.config.pointer_scale / math.sqrt(q.size(-1)))
            freq = counts if i == 0 else F.pad(counts[:, :, 1:], (0, 1))
            scores = scores + self.distance_bias[i, bucket] + self.frequency_bias[i] * freq.to(scores.dtype).log1p()
            scores = scores.masked_fill(~mask, -torch.inf).masked_fill(~mask.any(-1, keepdim=True), 0)
            branches.append((tokens, scores.softmax(-1).masked_fill(~mask, 0), mask))

        one = match & strict
        valid = one
        for n, decay in enumerate(F.softplus(precise(self.suffix_decay)).unbind()):
            if n:
                valid = one & F.pad(valid[:, :-1, :-1], (1, 0, 1, 0))
            # Subtract the nearest distance before exponentiation to avoid underflow.
            nearest = dist.expand_as(valid).masked_fill(~valid, t).amin(-1, keepdim=True)
            w = (-decay * (dist - nearest).clamp_min(0)).exp() * valid
            branches.append((cont, w / w.sum(-1, keepdim=True).clamp_min(1e-30), valid))

        bins = token_bins(ids), token_bins(cont)
        modes = [modal_features(prob, mask, tokens, bins[min(i, 1)], dist)
                 for i, (tokens, prob, mask) in enumerate(branches)]
        candidates, conf, recency, avail = (torch.stack(items, -1) for items in zip(*modes))
        agree = (candidates[..., :, None] == candidates[..., None, :]) & avail[..., None, :]
        support = (agree.sum(-1) - 1).masked_fill(~avail, 0).to(conf.dtype) / 5
        return branches, candidates, avail, (conf, recency, support)

    def mix_v2(self, x, gen, y, branches, avail, features, verify, z1, z2):
        f = torch.cat((*features, verify.masked_fill(~avail, 0), z1 / 10, z2 / 10), -1)
        logits = precise(self.abstain(torch.cat((x, f.to(x.dtype)), -1)))
        log_w = logits.masked_fill(~F.pad(avail, (1, 0), value=True), -torch.inf).log_softmax(-1)
        mixed = gen + log_w[..., :1]
        for (tokens, prob, _), weight in zip(branches, log_w[..., 1:].split(1, -1)):
            if y is None:
                mass = torch.zeros_like(gen).scatter_add_(-1, tokens[:, None, :].expand_as(prob), prob)
            else:
                mass = (prob * (tokens[:, None, :] == y[..., None])).sum(-1, keepdim=True)
            mixed = torch.logaddexp(mixed, weight + log_mass(mass))
        weights = log_w[..., 1:].exp().mean((0, 1))
        return mixed, weights[0], weights[1], weights[2:].sum()

    def generator(self, x, a, b, targets=None):
        """One pass over each head. In training gather y and all candidates before mixing."""
        z = precise(F.linear(x, a))
        if self.config.logit_calib:
            z = z + F.logsigmoid(self.calib[0] * z + self.calib[1])
        z1 = z.logsumexp(-1, keepdim=True)
        p = (z if targets is None else z.gather(-1, targets)) - z1
        if b is None:
            return p, z1, torch.zeros_like(z1), torch.zeros_like(z1)
        z = precise(F.linear(self.mos_proj(x), b))
        z2 = z.logsumexp(-1, keepdim=True)
        q = (z if targets is None else z.gather(-1, targets)) - z2
        pi = precise(self.mos_gate(x)).log_softmax(-1)
        mixed = torch.logaddexp(p + pi[..., :1], q + pi[..., 1:])
        return mixed, z1, z2, pi[..., 1:].exp()

    def predict(self, ids, y=None):
        embeddings, a, b = self.compose()
        x, doc, allowed, sim = self.hidden(ids, embeddings)
        candidates = ids[..., None].expand(-1, -1, 0)
        v2 = self.config.use_copy_abstain and self.config.copy_mode == "v2"
        if v2:
            branches, candidates, avail, features = self.copy_v2(x, ids, allowed)
        elif self.config.use_copy_abstain:
            q, before, now = self.pointer(x).chunk(3, -1)
            key = now + lagged(before, doc)
            scores = precise(rms(q) @ rms(key).mT) * (self.config.pointer_scale / math.sqrt(q.size(-1)))
            copy = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
            peak, best = copy.max(-1)
            entropy = -(copy * copy.clamp_min(1e-30).log()).sum(-1)
            suffix, continuation, modal, features, valid = suffix_matches(ids, allowed, copy.dtype)
            candidates = torch.stack((ids.gather(1, best), modal), -1)

        if y is None:
            gen, z1, z2, pi2 = self.generator(x, a, b)
            verify = gen.gather(-1, candidates)
        else:
            targets = torch.cat((y[..., None], candidates), -1)
            chunks = [
                self.generator(rows, a, b, labels)
                for rows, labels in zip(x.flatten(0, 1).split(1024), targets.flatten(0, 1).split(1024))
            ]
            gathered, z1, z2, pi2 = (torch.cat(parts).view(*ids.shape, -1) for parts in zip(*chunks))
            gen, verify = gathered[..., :1], gathered[..., 1:]

        z_loss = z1.square().mean()
        if b is not None:
            z_loss = z_loss + z2.square().mean()
        cw = sw = induction = gen.new_zeros(())
        if v2:
            gen, cw, induction, sw = self.mix_v2(x, gen, y, branches, avail, features, verify, z1, z2)
        elif self.config.use_copy_abstain:
            summary = torch.stack((peak, entropy, *features), -1)
            f = torch.cat((summary, verify, z1 / 10, z2 / 10), -1)
            logits = precise(self.abstain(torch.cat((x, f.to(x.dtype)), -1)))
            logits = torch.cat((logits[..., :2], logits[..., 2:].masked_fill(~valid[..., None], -torch.inf)), -1)
            log_w = logits.log_softmax(-1)
            cw, sw = log_w[..., 1:].exp().mean((0, 1)).unbind()
            sources = ((ids, copy * log_w[..., 1:2].exp()), (continuation, suffix * log_w[..., 2:].exp()))
            mass = torch.zeros_like(gen)
            for tokens, prob in sources:
                if y is None:
                    mass.scatter_add_(-1, tokens[:, None, :].expand_as(prob), prob)
                else:
                    mass = mass + (prob * (tokens[:, None, :] == y[..., None])).sum(-1, keepdim=True)
            gen = torch.logaddexp(gen + log_w[..., :1], log_mass(mass))
        rare = (y >= 4096) if y is not None else torch.zeros_like(ids, dtype=torch.bool)
        count = rare.sum()
        pi2_rare = (pi2.squeeze(-1) * rare).sum() / count.clamp_min(1)
        stats = torch.stack((sim, cw, sw, pi2.mean(), induction, pi2_rare, count)).detach()
        return gen, z_loss, sim, stats

    def objective(self, ids, y, return_stats=False, row_weights=None):
        logp, z_loss, sim, stats = self.predict(ids, y)
        nll = -logp.squeeze(-1)
        if row_weights is not None and row_weights.shape != (ids.size(0),):
            raise ValueError("Expected one weight per row")
        weighted = nll if row_weights is None else nll * row_weights[:, None]
        loss = weighted.mean() + self.config.z_loss_weight * z_loss + sim
        if return_stats:
            return loss, nll.detach(), stats
        return loss, nll.detach()

    def forward(self, input_ids, labels=None, **kwargs):
        logits, _, _, _ = self.predict(input_ids)
        loss = None
        if labels is not None:
            loss = F.nll_loss(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logits)
