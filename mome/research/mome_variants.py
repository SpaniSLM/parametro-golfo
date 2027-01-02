"""Research-only Ultra ablations. Run python -m mome.research.mome_variants for costs.

Construct VariantLM(MoMEGolfoConfig("mome_ultra"), "A") and pass shifted targets
as in mome.train. Use its state_dict with the same variant, not the stock HF
exporter. The control reuses Ultra's seeded weights. Shared slots and per-head
routing follow Li, Sigal & Liao's nanochat reference (see ../NOTICE).
"""

import json
import math
from copy import copy

import torch
import torch.nn.functional as F
from torch import nn
from transformers.modeling_outputs import CausalLMOutput

from ..configuration_mome import MoMEGolfoConfig
from ..flops_audit import MINIGOLFO_CAP, count_model_params
from ..modeling_mome import (
    BigramMoMEBlock,
    CanonConv,
    MoMEGolfoForCausalLM,
    MoMEValueBlock,
    bigram_hash,
    layout,
    memory_bank,
    rotate,
)
from ..optim import MoMEOptimizer

VARIANTS = ("control", "A", "B-dual", "B-tri", "B", "C-linear", "C-conv", "C", "D")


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


def add_shared_slot(cfg, bank):
    extra = memory_bank(cfg, bank.size(0), 1)
    return nn.Parameter(torch.cat((bank.detach(), extra.detach()), dim=1))


class Reader(MoMEValueBlock):
    """Adapt an initialized Ultra reader, retaining its router and bank draws."""

    def __init__(self, base, cfg, variant):
        nn.Module.__init__(self)
        self.heads, self.slots, self.topk = base.heads, base.slots, base.topk
        self.router, self.value_gate, self.memory = (
            base.router,
            base.value_gate,
            base.memory,
        )
        self.shared = variant == "A"
        if self.shared and self.memory is not None:
            self.memory = add_shared_slot(cfg, self.memory)
        # CanonConv is residual depthwise Conv1d with each tap masked by
        # document-relative position. This is separate from the backbone Canon.
        self.canon = CanonConv(cfg.hidden_size, 4) if variant in ("C", "C-conv") else None
        self.full_gate = variant in ("C", "C-linear")
        if self.full_gate:
            self.value_gate = nn.Sequential(
                nn.Linear(cfg.hidden_size, 64, bias=False),
                nn.SiLU(),
                nn.Linear(64, self.heads, bias=False),
            )
            nn.init.zeros_(self.value_gate[-1].weight)

    def forward(self, h, ids, positions, valid, bank=None):
        bank = self.memory if bank is None else bank
        context = self.canon(h, positions, valid) if self.canon is not None else h
        scores = self.router(context).float().unflatten(-1, (self.heads, self.slots)).sigmoid()
        w, idx = scores.topk(self.topk, dim=-1, sorted=False)
        w = w / (w.sum(-1, keepdim=True) + 1e-10)
        if self.shared:
            # The last slot is outside top-k and has unconditional weight 1.
            idx = torch.cat((idx, torch.full_like(idx[..., :1], self.slots)), -1)
            w = torch.cat((w, torch.ones_like(w[..., :1])), -1)
        selected = F.embedding(ids[..., None, None] * bank.size(1) + idx, bank.flatten(0, 1))
        value = (w[..., None] * selected).sum(-2)
        gate_input = h if self.full_gate else h[..., : self.value_gate.in_features]
        gate = 2 * self.value_gate(gate_input).float().sigmoid()
        return value * gate[..., None]


class VariantLM(MoMEGolfoForCausalLM):
    """Ultra-only proxy. Each variant changes just the selected memory path."""

    def __init__(self, config, variant):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant}")
        if not (
            config.preset == "mome_ultra"
            and config.use_doc_mask
            and config.eos_token_id is not None
            and config.use_pointer_head
            and config.gated_attention_per_head
            and config.use_gated_attention
            and config.use_qk_norm
            and config.use_canon
            and config.num_moe_experts
            and config.mome_layers == list(range(1, config.num_hidden_layers, 2))
            and config.bigram_layers == list(range(0, config.num_hidden_layers, 2))
        ):
            raise ValueError("Expected Ultra with alternating memory, EOS masking, Canon, GQA and pointer")
        super().__init__(config)
        self.variant = variant
        self.primes = (
            dual_primes(config.bigram_buckets, config.vocab_size) if variant in ("B", "B-dual") else None
        )
        self.tri_layers = (
            [i for i in config.bigram_layers if 2 * i >= config.num_hidden_layers]
            if variant in ("B", "B-tri")
            else []
        )
        if variant in ("B", "B-tri") and not self.tri_layers:
            raise ValueError("Trigram requires at least one upper even layer")
        tri = copy(config)
        tri.bigram_slots = 6
        self.tri_rows = max(2, config.bigram_buckets // 2)
        if variant == "A":
            self.bigram_memory = add_shared_slot(config, self.bigram_memory)
        # One registered parameter keeps all network-shared tables in the
        # stock optimizer's memory group (including its EMA exclusion).
        self.shapes = [(config.bigram_buckets, self.bigram_memory.size(1))]
        if self.primes:
            self.shapes = [(p + 1, config.bigram_slots) for p in self.primes]
        if self.tri_layers:
            self.shapes.append((self.tri_rows, tri.bigram_slots))
        if len(self.shapes) > 1:
            rows = sum(r * s for r, s in self.shapes)
            packed = memory_bank(config, rows, 1)
            if not self.primes:
                with torch.no_grad():
                    packed[: self.bigram_memory.size(0) * config.bigram_slots, 0].copy_(
                        self.bigram_memory.flatten(0, 1)
                    )
            self.bigram_memory = packed

        for i, block in enumerate(self.blocks):
            if block.mome is not None:
                block.mome = Reader(block.mome, config, variant)
            else:
                block.bigram = Reader(block.bigram, config, variant)
                if self.primes:
                    block.second = Reader(BigramMoMEBlock(config), config, variant)
                if i in self.tri_layers:
                    block.trigram = Reader(BigramMoMEBlock(tri), tri, variant)
            if variant == "D":
                # Zero starts exactly at Ultra. tanh bounds the learned K
                # contribution per KV head without another lookup or projection.
                block.key_mix = nn.Parameter(torch.zeros(config.num_key_value_heads))

    def tables(self, ids, valid):
        cfg = self.config
        if self.primes:
            keys = list(dual_hash(ids, valid, cfg.eos_token_id, cfg.vocab_size, self.primes))
        else:
            keys = [bigram_hash(ids, valid, cfg.bigram_buckets, cfg.eos_token_id)]
        if self.tri_layers:
            keys.append(trigram_hash(ids, valid, cfg.eos_token_id, self.tri_rows))
        pieces = self.bigram_memory.flatten(0, 1).split([r * s for r, s in self.shapes])
        return [
            (key, piece.view(r, s, -1)) for key, piece, (r, s) in zip(keys, pieces, self.shapes, strict=True)
        ]

    def read_memory(self, i, h, ids, pos, valid, tables):
        block = self.blocks[i]
        if block.mome is not None:
            return block.mome(h, ids, pos, valid)
        readers = [block.bigram]
        if self.primes:
            readers.append(block.second)
        if i in self.tri_layers:
            readers.append(block.trigram)
        values = [reader(h, key, pos, valid, bank) for reader, (key, bank) in zip(readers, tables)]
        if len(values) == 1:
            return values[0]
        return sum(values) / math.sqrt(len(values))

    def forward(self, input_ids, attention_mask=None, targets=None):
        """Ultra's training and logits paths, with memory injected before QK norm."""
        cfg, ids = self.config, input_ids
        if ids.ndim != 2 or not 1 <= ids.size(1) <= cfg.max_position_embeddings:
            raise ValueError("Expected [batch, length] within configured context")
        if targets is not None and targets.shape != ids.shape:
            raise ValueError("Expected shifted targets matching input_ids")
        pos, valid, allow = layout(ids, attention_mask, cfg.eos_token_id, True)
        tables = self.tables(ids, valid)
        d = cfg.head_dim
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2, device=ids.device).float() / d))
        angles = pos[:, None, :, None].float() * inv
        angles = torch.cat((angles, angles), -1)
        cos, sin = angles.cos(), angles.sin()
        x = x0 = self.emb(ids)
        v0 = None
        skips, aux_losses = [], []
        for i, block in enumerate(self.blocks):
            if block.skip is not None:
                x = x + block.skip * skips.pop()
            if block.x0_mix is not None:
                x = x + block.x0_mix * x0
            h = block.canon(block.ln1(x), pos, valid)
            q, k, v = (
                z.view(*ids.shape, -1, d)
                for z in block.qkv(h).split((block.q_width, block.kv_width, block.kv_width), dim=-1)
            )
            if block.v0_mix is not None:
                v = v + block.v0_mix.to(v.dtype) * v0
            memory = self.read_memory(i, h, ids, pos, valid, tables).to(v.dtype)
            v = v + memory
            if self.variant == "D":
                k = k + block.key_mix.tanh().to(k.dtype)[:, None] * memory
            if i == 0:
                v0 = v
            q, k = (F.rms_norm(z, (d,), eps=1e-6) for z in (q, k))
            q, k = (rotate(z.transpose(1, 2), cos, sin).to(v.dtype) for z in (q, k))
            repeat = block.heads // block.kv_heads
            k, values = (z.repeat_interleave(repeat, dim=1) for z in (k, v.transpose(1, 2)))
            a = F.scaled_dot_product_attention(q, k, values, attn_mask=allow[:, None]).transpose(1, 2)
            a = a * block.g_proj(h).sigmoid().unsqueeze(-1)
            x = x + block.proj(a.flatten(2))
            ff, aux = block.moe(block.ln2(x), valid)
            x = x + ff
            if aux is not None:
                aux_losses.append(aux)
            if cfg.use_unet and i < len(self.blocks) // 2:
                skips.append(x)
        h = self.ln(x)
        logits = self.pointer(h, F.linear(h, self.emb.weight), ids, allow, pos, valid, targets)
        if targets is None:
            return CausalLMOutput(logits=logits)
        loss = -logits.mean()
        if aux_losses:
            loss = loss + cfg.moe_aux_loss_coef * (sum(aux_losses) / len(aux_losses))
        return loss


def audit_variant(model, steps=3906, batch=128, seq_len=1000):
    """Analytic counterpart to flops_audit.audit_flops, also usable on meta.

    Each extra index costs the same 16/token reserve as Ultra's bigram hash.
    All manual depthwise taps are charged at 6ND, including router convolutions.
    """
    cfg = model.config
    params = count_model_params(model)
    extra_reads = sum(m.heads * cfg.head_dim for m in model.modules() if isinstance(m, Reader) and m.shared)
    active = params["active_per_token"] + extra_reads
    tokens = steps * batch * seq_len
    matrices = (
        model.emb.weight.numel()
        + params["moe_routed_active_per_token"]
        + sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))
    )
    conv = sum(p.numel() for n, p in model.named_parameters() if ".canon." in n)
    attn = 6 * cfg.num_attention_heads * cfg.head_dim * cfg.num_hidden_layers * (seq_len + 1)
    pointer = 6 * cfg.pointer_heads * cfg.pointer_dim * seq_len
    opt = MoMEOptimizer(model).total_flops(steps)
    extended = tokens * (6 * (matrices + conv) + attn + pointer + 16 * len(model.shapes)) + opt
    six_nd = 6 * active * tokens
    reported = max(six_nd, extended)
    return {
        "variant": model.variant,
        "total": params["total"],
        "active": active,
        "adamw_bytes": 16 * params["total"],
        "flops_6nd_active": six_nd,
        "flops_extended_causal": extended,
        "flops_reported": reported,
        "headroom": MINIGOLFO_CAP - reported,
    }


def ultra_costs():
    for variant in VARIANTS:
        with torch.device("meta"):
            row = audit_variant(VariantLM(MoMEGolfoConfig("mome_ultra"), variant))
        if variant == "control":
            control = row["flops_reported"]
        row["delta_flops"] = row["flops_reported"] - control
        yield row


if __name__ == "__main__":
    for result in ultra_costs():
        print(json.dumps(result))
