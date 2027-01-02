# SPDX-License-Identifier: Apache-2.0
"""Iberia presets and integer ledger. ByteLevel/CSR adapted from MorfMoRE
(FranciscoAndreo) and canonicalization from Machado (Iznardo), Apache-2.0.
"""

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

from .modeling_iberia import MODS_V2, IberiaConfig, IberiaForCausalLM
from .optim import Recipe, ns_cost, partition

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
# d, head dimension (4 Q / 2 KV), expert FFN, shared FFN, microbatch, LR, epochs, drops.
V4_GEOMETRY = {
    "a":   (640, 128, 320, 2240, 10, .0115, 1., (0.,)),
    "a15": (512, 96, 320, 1472, 10, .0125, 1.5, (0., .05)),
    "b":   (448, 64, 384, 768, 10, .0135, 2., (0., .05)),
    "c":   (384, 64, 224, 352, 20, .0145, 3., (0., .05, .08)),
    "cplus": (384, 64, 256, 368, 20, .0145, 3., (0.,)*3),
    "d":     (320, 64, 192, 208, 20, .016, 4., (0.,)*4),
}
V4_PRESETS = {
    **{f"iberia-500k-{key}": (key, 500_000) for key in V4_GEOMETRY},
    "iberia-500k-b-tied": ("b", 500_000),
    **{f"iberia-{key}120": (key, 120_000) for key in ("a", "b", "c")},
    "iberia-b120-tied": ("b", 120_000),
    "iberia-c120-plus": ("cplus", 120_000),
    "iberia-d120": ("d", 120_000),
}
PRESETS = ("iberia-base-pilot", "iberia-lang-pilot", "iberia-base-1950", "iberia-lang-1950",
           "iberia-v2-base-pilot", "iberia-v2-lang-pilot", "iberia-v2-base-1946", "iberia-v2-lang-1946",
           "iberia-v3-base-pilot", "iberia-v3-lang-pilot", "iberia-v3-base-1950", "iberia-v3-lang-1950",
           "iberia-flagship-base-1950", "iberia-flagship-lang-1950", *V4_PRESETS)
CUTS = (10, 25, 50, 75, 100)
PLAN_CAP = 293_000_000_000_000_000
V2_CAP = 292_500_000_000_000_000


@lru_cache(maxsize=1)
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


@lru_cache(maxsize=2)
def tokenizer_tables(v2=False):
    grams, flat, offsets = {}, [], [0]
    dictionaries = [{} for _ in range(4)]
    maps = [[] for _ in dictionaries]
    incomplete = 0
    for i, token in enumerate(decode_vocab()):
        try:
            token.encode("utf-8", "strict")
            key = unicodedata.normalize("NFKC", token).lstrip().casefold().strip() or token
            keys = (key, key[:3], key[-3:], key[-4:]) if i >= 2 else (i,) * 4
        except UnicodeEncodeError:
            incomplete += 1
            keys = (i,) * 4
        for key, mapping, values in zip(keys, dictionaries, maps):
            values.append(mapping.setdefault(key, len(mapping)))
        chars = (-1, *map(ord, token), -2)
        for n in (2, 3, 4):
            for start in range(len(chars) - n + 1):
                flat.append(grams.setdefault(chars[start:start + n], len(grams)))
        offsets.append(len(flat))
    sizes = (len(offsets)-1, *(len(d) for d in dictionaries), incomplete, len(grams), len(flat))
    if sizes != (16384, 13071, 3275, 3360, 7165, 155, 28286, 317388):
        raise ValueError(f"Unexpected tokenizer counts {sizes}")

    def pack(code, values):
        return struct.pack(f"<{len(values)}{code}", *values)

    def encode(raw):
        return base64.b64encode(zlib.compress(raw)).decode("ascii")

    lexical = maps if v2 else maps[:3]
    return encode(pack("i", offsets) + pack("H", flat)), encode(b"".join(pack("H", m) for m in lexical))


def preset(name, smoke=False):
    if name not in PRESETS:
        raise ValueError(name)
    v2 = name.startswith("iberia-v2-")
    v3 = name.startswith("iberia-v3-")
    flagship = name.startswith("iberia-flagship-")
    csr, lexical = tokenizer_tables(v2)
    opts = {}
    if v2:
        opts.update(mods=MODS_V2, table_dim=80, canon_k=8, pointer_canon_k=4, discount_floor=0.,
                    use_deep_affinity=False, router_aux_weight=.004, lang_weighted_balance=True)
    elif v3:
        opts.update(global_layers=(1, 3, 5, 7, 9, 11, 13), pointer_canon_k=4, discount_floor=0.,
                    use_deep_affinity=False)
    elif flagship:
        opts.update(pointer_canon_k=4, discount_floor=0., use_deep_affinity=False,
                    clamp_router_select=True, lang_ramp_power=2.)
    rows = 1_946_000 if v2 else 1_950_000
    recipe = Recipe(max_rows=250_000 if name.endswith("pilot") else rows, micro=25 if (v2 or v3 or flagship) else 5)
    if name in V4_PRESETS:
        key, rows = V4_PRESETS[name]
        d, hd, expert, shared, micro, lr, epochs, drops = V4_GEOMETRY[key]
        wave2 = key in ("cplus", "d")
        opts.update(hidden_size=d, head_dim=hd, moe_expert_ffn=expert, moe_shared_ffn=shared,
                    training_rows=rows,
                    lexical_mode="compact_asym", use_copy_calib=True, tied_expert_pairs=name.endswith("-tied"),
                    use_deep_affinity=False, clamp_router_select=False, lang_ramp_power=1.,
                    pointer_canon_k=4, discount_floor=0.)
        if wave2:
            opts.update(wave2=True, table_dim=16, attn_block_size=256)
        if key == "cplus":
            opts.update(moe_expert_ffns=(224,)*6 + (256,)*2 + (288,)*6,
                        moe_shared_ffns=(464,)*6 + (368,)*2 + (272,)*6)
        recipe = Recipe(max_rows=int(rows*epochs), unique_rows=rows, micro=micro, lr_muon=lr,
                        weighting="multiepoch_ess", repeat_expert_mask=drops,
                        repeat_table_mask_scale=float(epochs > 1 and not wave2))
    if smoke:
        mods = (53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101)
        opts.update(hidden_size=32, head_dim=8, moe_expert_ffn=16, moe_shared_ffn=24,
                    morph_dim=8, table_dim=8, engram_dim=8, ple_dim=4, pointer=8,
                    max_position_embeddings=32, attn_block_size=8, mods=mods if v2 else mods[:8])
        if name in V4_PRESETS:
            opts["table_dim"] = 16 if wave2 else 32
            if key == "cplus":
                opts.update(moe_expert_ffns=(8,)*6 + (16,)*2 + (24,)*6,
                            moe_shared_ffns=(56,)*6 + (32,)*2 + (8,)*6)
            recipe = replace(recipe, max_rows=int(80*epochs), unique_rows=80, batch=2, micro=2)
            opts["training_rows"] = recipe.unique_rows
        else:
            recipe = Recipe(max_rows=80, batch=2, micro=2)
    lang = "-lang-" in name or name in V4_PRESETS
    return IberiaConfig(morph_csr_b64=csr, lexical_b64=lexical, use_lang_state=lang, **opts), recipe


def block_pairs(t, bs, global_layer, padded=True):
    end = ((t + bs - 1) // bs) * bs if padded else t
    return sum((min(a+bs, end)-a) * (min(a+bs, end) - (0 if global_layer else max(0, a-bs)))
               for a in range(0, end, bs))


def audit(c, r, model=None):
    if model is None:
        with torch.device("meta"):
            model = IberiaForCausalLM(c)
    steps = r.steps
    if any(steps * pct % 100 for pct in CUTS):
        raise ValueError("Checkpoints must land on exact step boundaries")
    d, t, layers = c.hidden_size, c.max_position_embeddings, c.num_hidden_layers
    v, e, k = c.vocab_size, c.moe_experts, c.moe_topk
    if not 0 < r.prefix_rows <= r.total_rows:
        raise ValueError("Invalid unique row count")
    if c.lexical_mode == "compact_asym" and (r.prefix_rows > 500_000 or r.prefix_rows % r.batch):
        raise ValueError("Minigolfo requires at most 500000 unique rows and whole batches per epoch")
    tokens = r.total_rows * t
    repeated = max(0, r.total_rows - r.prefix_rows)
    assert tokens - t * repeated == t * min(r.total_rows, r.prefix_rows)
    micros = r.max_rows // r.micro
    stored = sum(v.numel() for v in model.state_dict().values())
    trainable = sum(p.numel() for p in model.parameters())
    # Legacy ledgers included persistent controller biases in their parameter count.
    wave2 = getattr(c, "wave2", False)
    uniform = c.moe_expert_ffns is None and c.moe_shared_ffns is None
    total = stored if uniform and not wave2 else trainable
    widths = [c.ffn_widths(i) for i in range(layers)]
    expert = [2 * d * h for h, _ in widths]
    routed = k * sum(expert)
    unused = sum((tab.num_embeddings - 1) * tab.embedding_dim for tab in model.tables)
    # Tied matrices are stored and optimized once, but executed in both layers.
    banks = expert[::2] if c.tied_expert_pairs else expert
    active = total - e * sum(banks) + routed - unused
    muon, adam = partition(model, r)
    adam_size = sum(p.numel() for group in adam.values() for p in group)
    slots = layers * k * tokens
    # Production is unpadded. Charge any extra reference slots at the widest layer.
    per_slot = max(h for h, _ in widths) * (12*d + 128)
    # nn.Linear includes both shared expert projections at each layer's actual width.
    linear = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))
    linear += v*c.morph_dim + 4*(d+2) + 4*c.pointer + routed
    if model.lang is not None:
        linear += sum(p.numel() for p in model.lang.parameters(recurse=False))
    composition = micros * (6*v*(2*c.morph_dim*d) + 8*model.flat_ids.numel()*c.morph_dim
                            + 8*v*(2*d+c.morph_dim))
    scalar = {
        "norm_rope_xsa_conv_residual": layers * 320 * d + 128 * d,
        "attention_softmax": 48 * layers * c.num_attention_heads * t,
        "splines": 128 * sum(k*h + shared for h, shared in widths),
        "router_and_merge": layers * (96*e + 16*k*d + 32*e),
        "vocab_reductions": 128*v,
        "rosa_suffix_pointer_gate": 2048*t + 128*(d + 82),
        "lexical_memory": 323584,
        "weighting": 256,
        "lang": 416256 if c.use_lang_state else 0,
        # The original reserve includes four backbone taps and eight tables.
        # Extra K/V and PLE projections are already in the linear ledger.
        "extra_canon": 6 * 2 * layers * d * max(0, c.canon_k - 4),
        "pointer_canon": 6 * sum(p.k_conv.weight.numel() for p in model.pointers if p.k_conv is not None),
        "router_balance": 64 * layers * e if c.lang_weighted_balance or c.router_aux_weight else 0,
        "extra_lexical": 40448 * (len(c.mods) - 8),
    }
    if c.use_copy_calib:
        scalar["copy_calibration"] = 4096
    if c.lexical_mode == "compact_asym":
        scalar["repeat_masks"] = 32 * (layers*k + len(c.mods)) + 4*len(c.mods)*c.table_dim

    def pairs(padded):
        return sum(block_pairs(t, c.attn_block_size, i in c.global_layers, padded) for i in range(layers))

    attention = 12 * c.num_attention_heads * c.head_dim * pairs(True) * r.max_rows
    trunk = {key: p for key, p in muon.items() if not key[0].startswith("expert")}
    experts = {key: p for key, p in muon.items() if key[0].startswith("expert")}
    breakdown = {
        "linear": 6 * (linear - routed) * tokens,
        "routed": 6 * routed * tokens,
        "attention_block": attention, "recompute_qk": attention // 6,
        "pointer_scores": 6*4*c.pointer*t*tokens,
        "lang_state": 8*32*t*tokens if c.use_lang_state else 0,
        "morph_composition": composition,
        "ns_trunk": steps * ns_cost(trunk, r),
        "ns_experts": steps * ns_cost(experts, r),
        "adamw": 24 * steps * adam_size,
        "ema": 3 * steps * stored,
        "clip_norm_muon_and_accumulation": 128*steps*trainable + 2*micros*(trainable + e*sum(expert)),
        "scalar_reserve": tokens * sum(scalar.values()),
        "spline_checkpoint": tokens * scalar["splines"] if c.spline_ckpt else 0,
    }
    operating = sum(breakdown.values())
    six_nd = 6 * active * tokens
    full_tables = 6 * (active + unused) * tokens
    cap = V2_CAP if len(c.mods) == 11 or wave2 else PLAN_CAP
    if max(operating, six_nd) > cap or (c.lexical_mode == "compact_asym" and full_tables > cap):
        raise ValueError(f"Budget exceeded: 6ND={six_nd}, operating={operating}, full tables={full_tables}")
    variance = sum((n if role.endswith("up") else m) * sum(p.numel()//(m*n) for p in params)
                   for (role, m, n), params in muon.items())
    muon_size = trainable - adam_size
    return {
        "parametros": {"totales": total, "activos": active},
        "trainable": trainable, "linear": linear, "tokens": tokens, "steps": steps, "cap": cap,
        "muon": muon_size, "variance": variance, "adamw": adam_size,
        "state_bytes": 4*(2*stored + trainable + muon_size + variance + 2*adam_size),
        "checkpoint_numel": stored,
        "active_slots": slots, "flops_per_slot": per_slot, "flops_6nd_active": six_nd,
        "flops_6nd_full_tables": full_tables, "flops_operating": operating,
        "filas_repetidas": repeated, "unique_rows": r.prefix_rows, "total_rows": r.total_rows,
        "epochs": r.total_rows / r.prefix_rows,
        "F_operating_total": operating, "block_pos": pairs(True), "block_pos_unpadded": pairs(False),
        "breakdown": breakdown, "scalar_per_token": scalar,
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
