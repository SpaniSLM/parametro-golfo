# SPDX-License-Identifier: Apache-2.0
"""Tokenizer compilation and Minigolfo operation ledger. Run python -m morfmore.budget."""

import base64
import hashlib
import json
import struct
import unicodedata
import zlib
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

from .modeling_morfmore import MorfMoREConfig, MorfMoRELM
from .optim import Recipe, ns_cost, partition

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
WAVE1 = ("morfmore-v1", "morfmore-wide768", "morfmore-simrouter")
WAVE2 = ("morfmore-v2-500", "morfmore-v2-1000", "morfmore-v2-900")
PRESETS = WAVE1 + WAVE2
CUTS = (10, 25, 50, 75, 100)
PLAN_CAP = 293_000_000_000_000_000
CAP = 300_000_000_000_000_000


def decode_vocab():
    raw = TOKENIZER.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer.json SHA-256")
    vocab = json.loads(raw)["model"]["vocab"]
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    reverse = {chr(i): i for i in visible}
    for j, i in enumerate(sorted(set(range(256)) - visible)):
        reverse[chr(256 + j)] = i
    return [bytes(reverse[ch] for ch in token).decode("utf-8", "surrogateescape")
            for token in sorted(vocab, key=vocab.get)]


@lru_cache(maxsize=1)
def tokenizer_tables():
    grams, first = {}, {}
    flat, offsets, canon = [], [0], []
    for i, token in enumerate(decode_vocab()):
        key = unicodedata.normalize("NFKC", token).lower().strip()
        canon.append(first.setdefault(key, i))
        chars = (-1, *map(ord, token), -2)
        for n in (2, 3, 4):
            for start in range(len(chars) - n + 1):
                flat.append(grams.setdefault(chars[start:start + n], len(grams)))
        offsets.append(len(flat))
    if len(canon) != 16384 or len(grams) != 28286:
        raise ValueError(f"Unexpected vocabulary or gram count: {len(canon)}, {len(grams)}")

    def pack(code, values):
        return struct.pack(f"<{len(values)}{code}", *values)

    def encode(raw):
        return base64.b64encode(zlib.compress(raw)).decode("ascii")

    return encode(pack("i", offsets) + pack("H", flat)), encode(pack("H", canon))


def preset(name, smoke=False):
    if name not in PRESETS:
        raise ValueError(name)
    csr, canon = tokenizer_tables()
    opts = {}
    recipe = Recipe()
    if name == PRESETS[1]:
        opts.update(hidden_size=768, num_key_value_heads=4, num_pools=3, moe_experts=32,
                    moe_topk=2, moe_expert_ffn=512, moe_shared_ffn=768, use_mos_morph=False)
        recipe = Recipe(lr_muon=0.010)
    if name == PRESETS[2]:
        opts.update(ffn_act="xielu", skip_mode="depth_attn", sim_router_weight=0.005)
    if name in WAVE2:
        opts.update(attn_block_size=256, use_depth_input=True, tie_word_embeddings=False,
                    morph_dim=64, mos_rank=64, tn_residue_mods=(65521, 65519),
                    copy_mode="v2", pointer=32, moe_topk=2, num_pools=6, moe_expert_ffn=576,
                    aux_loss_weight=0.005)
        recipe = Recipe(lr_tokens=0.008, lr_head=0.0016, lr_memory=0.007, lr_router=0.0008,
                        lr_scalars=0.006, lr_other=0.003, wd_tokens=0, wd_head=0.02,
                        wd_memory=0, wd_other=0.01, expert_ns_iters=3, warmup_steps=150,
                        cooldown=0.40, ema_rate=0.003, router_gamma_init=0.004,
                        router_gamma_start=0.75, router_gamma_end=0.90, weighting="ess")
        if name == "morfmore-v2-500":
            opts.update(hidden_size=768, num_key_value_heads=4, moe_experts=32)
            recipe = replace(recipe, batch=40, micro=8, lr_muon=0.010, lr_tokens=0.007,
                             lr_head=0.0014, lr_memory=0.006, cooldown=0.45,
                             decay_shape="linear", ema_rate=0.005)
        elif name == "morfmore-v2-1000":
            opts.update(hidden_size=512, num_key_value_heads=2, num_hidden_layers=10,
                        num_pools=5, moe_experts=96, moe_expert_ffn=448, moe_shared_ffn=512)
            recipe = replace(recipe, max_rows=1_000_000, lr_muon=0.013)
        else:
            opts.update(hidden_size=512, num_key_value_heads=2, moe_shared_ffn=256)
            recipe = replace(recipe, max_rows=900_000, batch=60, lr_muon=0.014)
    if smoke:
        opts.update(hidden_size=32, head_dim=8, num_key_value_heads=2, num_hidden_layers=6,
                    moe_experts=8, moe_expert_ffn=16, moe_shared_ffn=24, morph_dim=8,
                    mos_rank=8, tn_rank=4, ple_dim=8, pointer=8, max_position_embeddings=16)
        if name in WAVE2:
            opts.update(num_pools=3, attn_block_size=4)
        recipe = replace(recipe, max_rows=40, batch=2, micro=1, warmup_steps=min(recipe.warmup_steps, 2))
    return MorfMoREConfig(morph_csr_b64=csr, canon_map_b64=canon, **opts), recipe


def audit(c, r, model=None):
    if model is None:
        with torch.device("meta"):
            model = MorfMoRELM(c)
    steps = r.steps
    if steps <= 0 or any(steps * pct % 100 for pct in CUTS):
        raise ValueError("Checkpoints must land on exact step boundaries")
    d, t, layers = c.hidden_size, c.max_position_embeddings, c.num_hidden_layers
    v, e, k = c.vocab_size, c.moe_experts, c.moe_topk
    tokens = r.max_rows * t
    micros = r.max_rows // r.micro
    total = sum(v.numel() for v in model.state_dict().values())
    trainable = sum(p.numel() for p in model.parameters())
    expert = 2 * d * c.moe_expert_ffn
    per_expert = expert + 2 * (c.ffn_act == "xielu")
    # Keep every table and persistent bias, replace stored pools by L*K applications.
    active = total + (layers * k - c.num_pools * e) * per_expert
    muon, adam = partition(model, r)
    adam_size = sum(p.numel() for group in adam.values() for p in group)
    slots = layers * k * tokens
    per_slot = 6 * expert + 48 * c.moe_expert_ffn
    linear = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))
    if c.tie_word_embeddings:
        linear += d * v
    # Composition runs per vocabulary per microbatch, never per token.
    composition = 0
    if c.use_morph_embed:
        projection = d * c.morph_dim * (1 if c.tie_word_embeddings else 2)
        linear -= projection
        composition = micros * (
            6 * v * projection + 8 * model.flat_ids.numel() * c.morph_dim
            + 8 * v * (2 * d + c.morph_dim)
        )
    if c.use_mos_morph:
        linear += v * c.mos_rank
    # Conservative forward/backward pointwise allowances in operations per token.
    scalar = {
        "norm_rope_xsa_conv_residual": layers * 320 * d + 128 * d,
        "attention_softmax": 48 * layers * c.num_attention_heads * t,
        "shared_activation": 48 * layers * c.moe_shared_ffn,
        "router_and_merge": layers * (96 * e + 16 * k * d),
        "vocab_reductions_calibration": v * (80 + 48 * c.use_mos_morph),
        "suffix_pointer_abstention": (256 * t + 64 * d) * c.use_copy_abstain,
        "tn_ple": (64 * c.tn_rank + layers * 48 * c.ple_dim) * c.use_tn_ple,
        "depth_attention": 16 * d * layers * (layers + 1) // 2 if c.skip_mode == "depth_attn" else 0,
    }
    if c.use_copy_abstain and c.copy_mode == "v2":
        scalar.update(induction_distance_frequency=192 * t, suffix_and_modal_bins=512 * t,
                      gate_verification=128 * d + 128 * 26)
    if c.use_depth_input:
        scalar["depth_input"] = 8 * layers * d
    if r.weighting == "ess":
        scalar["ess"] = 64
    sample = min(r.micro * t, 64)
    sim = layers * micros * (sample**2 * (2 * d + 6 * e + 16) + 32 * sample * (d + e))
    breakdown = {
        "linear": 6 * linear * tokens,
        "routed": slots * per_slot,
        "morph_composition": composition,
        "pointer_scores": 6 * c.pointer * t * tokens * c.use_copy_abstain * (2 if c.copy_mode == "v2" else 1),
        "sim_router": sim if c.sim_router_weight else 0,
        "newton_schulz": steps * ns_cost(muon, r),
        "ema": 3 * total * steps,
        "adamw": 24 * adam_size * steps,
        "scalar_reserve": tokens * sum(scalar.values()),
        "clip_norm_muon_and_accumulation": 128 * trainable * steps + 2 * micros * (trainable + layers * e * expert),
    }
    common = sum(breakdown.values())
    # SDPA may recompute QK in backward. Charge this separately from QK and AV.
    square_attention = 6 * 2 * layers * d * t * tokens
    causal_attention = 6 * layers * d * (t + 1) * tokens
    square = common + square_attention + square_attention // 6
    causal = common + causal_attention + causal_attention // 6
    six_nd = 6 * active * tokens
    # Only one row of each factor and residue table is read per input token.
    unused = sum((tab.num_embeddings - 1) * tab.embedding_dim
                 for tab in model.tn.modules() if isinstance(tab, nn.Embedding)) if model.tn else 0
    bs = c.attn_block_size or t
    padded_t = ((t + bs - 1) // bs) * bs
    block_pos = sum(bs * min(a + bs, padded_t) for a in range(0, padded_t, bs))
    block_attention = 12 * layers * d * block_pos * r.max_rows
    block = common + block_attention + block_attention // 6
    operating = block if c.attn_block_size else square
    if max(operating, six_nd) > PLAN_CAP:
        raise ValueError(f"Budget exceeded: 6ND={six_nd}, operating={operating}, square={square}")
    return {
        "parametros": {"totales": total, "activos": active},
        "trainable": trainable, "tokens": tokens, "steps": steps,
        "active_slots": slots, "flops_per_slot": per_slot, "flops_6nd_active": six_nd,
        "flops_6nd_active_ex_lookup": 6 * (active - unused) * tokens,
        "F_operating_total": operating, "F_block_total": block, "block_pos": block_pos,
        "attention_block": block_attention, "recompute_block": block_attention // 6,
        "F_causal_total": causal, "F_square_total": square, "breakdown": breakdown,
        "scalar_per_token": scalar, "attention_square": square_attention,
        "attention_causal": causal_attention, "recompute_square": square_attention // 6,
    }


def executed_flops(report, done, actual_slots):
    planned = report["active_slots"] * done // report["steps"]
    if actual_slots < planned:
        raise ValueError("Missing expert assignments")
    return (report["F_operating_total"] * done // report["steps"]
            + (actual_slots - planned) * report["flops_per_slot"])


if __name__ == "__main__":
    for name in PRESETS:
        print(name, json.dumps(audit(*preset(name)), indent=2))
