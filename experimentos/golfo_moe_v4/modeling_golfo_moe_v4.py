"""GolfoMoEV4ForCausalLM: arquitectura MoE-64 de baja activación autocontenida (trust_remote_code=True).

Diseñada para maximizar tokens únicos vistos (~1,90-1,98 B tokens, shards 0..3 en orden estricto)
dentro de <= 3,00e17 FLOPs estrictos (auditado con PyTorch FlopCounterMode + NorMuon V5):
1. Tronco Chinchilla-MoE extremo: 14L × d=320 con atención desacoplada Q=256 / KV=128 (GQA 4/2),
   QK-Norm + q_gain, máscara causal por documento (FlexAttention / SDPA), XSA, Gated Attention,
   Value Residuals (v0), Canon-A/C (k=4, <eos>-aislado), saltos U-Net por canal, x0 y ReadoutSkip.
2. MoE-64 fino en todas las capas: experto compartido con puerta (2·sigmoid) + 64 expertos con
   activación cuadrática C1 Spline-KAN7 compartida por capa (compatible con F.grouped_mm BF16) y
   balanceo dual (sesgo FP32 congelado al 90 % + pérdida auxiliar Switch).
3. Memoria léxica de doble nivel (0 FLOPs matriciales de consulta):
   - Capa 0: SmearGate + lag2 + lex_v5 (8 tablas hash coprimas 262k con decodificación ByteLevel UTF-8
     inversa guardada en buffers persistentes: bigram/trigram crudo, 2g/3g/4g/skip-2g canónicos,
     sufijo morfológico 3-char y prefijo+sufijo 3-char).
   - Multi-profundidad: PLE de bajo rango (rank=32) en capas 1..L-1 + DeepSeek Engram en capas
     intermedias [2, 6, 10] (tablas coprimas canónicas+crudas, gating norm(h)·norm(k) y Conv1d causal).
   - ROSA causal en 2 profundidades (L0 sobre embeddings, L//2 sobre estados contextuales h_{j+1}).
4. Salida adaptativa de 8 ramas (estrictamente intra-documento, <eos>-aislada):
   - Rama 0: cabeza generativa con logit soft-capping (30,0), calibración afín y z-loss (1e-4).
   - Ramas 1-2: puntero causal multicabeza (2×64, cabeza 1 cruzada final-Q × mid-K) con temperaturas
     aprendidas, 32 buckets logarítmicos de distancia, sesgo de frecuencia causal y null-key.
   - Ramas 3-7: 5 ramas exactas de continuación por sufijo (1g, 2g, 3g, 4g, 5-6g) con descuento
     aprendido y decaimiento de recencia.
   En entrenamiento calcula la NLL exacta de la mezcla mediante Chunked Linear CE por token (~4,7 GiB
   menos VRAM, 0 pérdida de calidad); en forward() devuelve log-probabilidades exactas normalizadas.

Atribuciones (Apache-2.0):
- Memoria léxica, ByteLevel canon, atención desacoplada, ROSA dual y sufijos: inspirados en
  Cauce Léxico (@EduardGilM, PR #48/#89), Pícaro v2 (@ArthurOstapenko, PR #111),
  Engram-MoE-20M (@hsilvosa, PR #124) y Machado (@Iznardo, PR #131).
- Máscara por documento (docmask): inspirada en R5 (@LManuXx, PR #92).
- Optimizador NorMuon V5: adaptado de @maarcoscuesta18 (PR #67 y #108) y modded-nanogpt.
- Value Residuals, U-Net, Canon Conv1d, DeepSeek Engram y balanceo aux-loss-free: inspirados en
  KellerJordan/modded-nanogpt, ResFormer, DeepSeek-V3 y DeepSeek Engram.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import unicodedata
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from torch.nn.attention.flex_attention import BlockMask, flex_attention
except ImportError:  # pragma: no cover
    BlockMask, flex_attention = (), None

try:
    from .configuration_golfo_moe_v4 import GolfoMoEV4Config
except ImportError:
    from configuration_golfo_moe_v4 import GolfoMoEV4Config


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=eps).to(x.dtype)


def _rope_cache(length: int, head_dim: int, device: torch.device | str, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(length, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    cos = cos.unsqueeze(0).unsqueeze(0).to(q.dtype)
    sin = sin.unsqueeze(0).unsqueeze(0).to(q.dtype)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def compute_doc_ids(input_ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    return input_ids.eq(eos_token_id).to(torch.int64).cumsum(dim=-1)


def same_doc_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    return (doc_ids[:, :, None] == doc_ids[:, None, :]).tril()


def _gpt2_byte_decoder() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _stable_hash(text: str, mod: int = 1_000_000_007) -> int:
    h = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return (int.from_bytes(h, "little") % (mod - 1)) + 1


def build_token_maps_from_tokenizer(tokenizer_json: Path, vocab_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construye mapas deterministas ByteLevel UTF-8 (canon_id, suffix3_hash, prefsuf_hash)."""
    data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    vocab: dict[str, int] = data.get("model", {}).get("vocab", {})
    byte_dec = _gpt2_byte_decoder()

    canon_ids = torch.arange(vocab_size, dtype=torch.int64)
    suf3_map = torch.zeros(vocab_size, dtype=torch.int64)
    ps_map = torch.zeros(vocab_size, dtype=torch.int64)
    seen_canon: dict[str, int] = {}

    for tok_str, tid in vocab.items():
        if not (0 <= tid < vocab_size):
            continue
        raw_bytes = bytearray()
        ok = True
        for ch in tok_str:
            b = byte_dec.get(ch)
            if b is None:
                ok = False
                break
            raw_bytes.append(b)
        if ok:
            decoded = raw_bytes.decode("utf-8", errors="replace")
        else:
            decoded = tok_str.replace("Ġ", " ")
        norm = unicodedata.normalize("NFKC", decoded).lower().strip()
        if not norm:
            norm = tok_str.lower()
        cid = seen_canon.setdefault(norm, len(seen_canon) + 1)
        canon_ids[tid] = cid
        clean = "".join(c for c in norm if c.isalnum())
        if len(clean) >= 2:
            suf = clean[-3:] if len(clean) >= 3 else clean
            pref = clean[:3] if len(clean) >= 3 else clean
            suf3_map[tid] = _stable_hash(f"s:{suf}")
            ps_map[tid] = _stable_hash(f"ps:{pref}|{suf}")
    return canon_ids, suf3_map, ps_map


def _build_log_dist_buckets(max_len: int, num_buckets: int) -> torch.Tensor:
    d = torch.arange(max_len, dtype=torch.float32)
    b = torch.clamp((torch.log1p(d) / math.log1p(max(max_len, 2)) * (num_buckets - 1)).long(), 0, num_buckets - 1)
    return b


def causal_doc_dwconv(x: torch.Tensor, weight: torch.Tensor, doc_masks: list[torch.Tensor]) -> torch.Tensor:
    w = weight.to(x.dtype)
    acc = x * w[0]
    t = x.size(1)
    for o in range(1, weight.shape[0]):
        if o < t:
            shifted = F.pad(x[:, :-o] * doc_masks[o - 1].to(x.dtype), (0, 0, o, 0))
            acc = acc + shifted * w[o]
    return acc


class SplineKAN7(nn.Module):
    """Activación cuadrática C1 de 7 nudos por canal (inicializada exactamente a ReLU²)."""

    def __init__(self, width: int):
        super().__init__()
        init = torch.zeros((9, width), dtype=torch.float32)
        init[1] = 1.0  # ReLU² exacto en paso 0
        self.coeff = nn.Parameter(init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b, c, d1, d2, d3, e1, e2, e3 = self.coeff.float().unbind(0)
        z = x.float()
        zp = z.relu()
        zn = (-z).relu()
        y = a * z + b * zp.square() - c * zn.square()
        y = (
            y
            + d1 * (z - 0.75).relu().square()
            + d2 * (z - 1.75).relu().square()
            + d3 * (z - 3.0).relu().square()
            - e1 * (-z - 0.75).relu().square()
            - e2 * (-z - 1.75).relu().square()
            - e3 * (-z - 3.0).relu().square()
        )
        return y.to(x.dtype)


class SharedOrDenseMLP(nn.Module):
    def __init__(self, d: int, h: int, act: str = "splinekan7"):
        super().__init__()
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)
        self.act = SplineKAN7(h) if act == "splinekan7" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up_proj(x)
        if self.act is not None:
            h = self.act(h)
        else:
            h = F.relu(h)
            h = h * h
        return self.down_proj(h.to(x.dtype))


class LexV5Memory(nn.Module):
    """8 tablas hash coprimas UTF-8 (crudo 2g/3g, canónico 2g/3g/4g/skip-2g, sufijo 3c, pref+suf 3c)."""

    _PRIMES = (262139, 262127, 262121, 262111, 262103, 262079, 262069, 262051)

    def __init__(self, cfg: GolfoMoEV4Config):
        super().__init__()
        b = int(cfg.lex_buckets)
        self.dim = int(cfg.lex_dim)
        self.eos_id = cfg.eos_token_id
        self.mods = tuple(min(p, b) if b >= 262144 else max(101, b - 2 * i - 1) for i, p in enumerate(self._PRIMES))
        self.tables = nn.ModuleList([nn.Embedding(m, self.dim) for m in self.mods])
        self.proj = nn.Linear(8 * self.dim, cfg.hidden_size, bias=False)
        self.gate = nn.Linear(cfg.hidden_size, 1, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        raw_ids: torch.Tensor,
        canon_ids: torch.Tensor,
        suf3_ids: torch.Tensor,
        ps_ids: torch.Tensor,
        doc_ids: torch.Tensor,
    ) -> torch.Tensor:
        eos = self.eos_id
        t = raw_ids.size(1)
        not_eos = raw_ids.ne(eos)

        def _shift_mask(ids_t: torch.Tensor, off: int):
            if t <= off:
                return torch.full_like(ids_t, eos), torch.zeros_like(not_eos)
            s = F.pad(ids_t[:, :-off], (off, 0), value=eos)
            same = F.pad(doc_ids[:, off:] == doc_ids[:, :-off], (off, 0), value=False)
            prev_ne = F.pad(not_eos[:, :-off], (off, 0), value=False)
            return s, not_eos & same & prev_ne

        r0 = raw_ids
        r1, v1 = _shift_mask(r0, 1)
        r2, v2 = _shift_mask(r0, 2)
        v2 = v1 & v2
        c0 = canon_ids
        c1 = F.pad(c0[:, :-1], (1, 0), value=eos) if t > 1 else torch.full_like(c0, eos)
        c2 = F.pad(c0[:, :-2], (2, 0), value=eos) if t > 2 else torch.full_like(c0, eos)
        c3 = F.pad(c0[:, :-3], (3, 0), value=eos) if t > 3 else torch.full_like(c0, eos)
        _, v3 = _shift_mask(r0, 3)
        v3 = v2 & v3

        m0 = not_eos.unsqueeze(-1).to(h.dtype)
        m1 = v1.unsqueeze(-1).to(h.dtype)
        m2 = v2.unsqueeze(-1).to(h.dtype)
        m3 = v3.unsqueeze(-1).to(h.dtype)

        idxs = (
            ((r1 * 1_000_003) ^ (r0 * 92_821 + 17)) % self.mods[0],
            ((r2 * 73_856_093) ^ (r1 * 19_349_663) ^ (r0 * 83_492_791 + 97)) % self.mods[1],
            ((c1 * 2_654_435_761) ^ (c0 * 64_513 + 31337)) % self.mods[2],
            ((c2 * 1_000_033) ^ (c1 * 193_496_63) ^ (c0 * 83_492_791)) % self.mods[3],
            ((c3 * 49_979_687) ^ (c2 * 15_485_863) ^ (c1 * 1_299_709) ^ (c0 * 92_821 + 53)) % self.mods[4],
            ((c2 * 738_560_93) ^ (c0 * 19_349_663 + 997)) % self.mods[5],
            (suf3_ids * 1_000_003 + 19) % self.mods[6],
            (ps_ids * 2_654_435_761 + 43) % self.mods[7],
        )
        masks = (m1, m2, m1, m2, m3, m2, m0, m0)
        feats = [tbl(idx).to(h.dtype) * m for tbl, idx, m in zip(self.tables, idxs, masks)]
        extra = _rms_norm(self.proj(_rms_norm(torch.cat(feats, dim=-1))))
        gate = torch.sigmoid(self.gate(h).float() - 1.5).to(h.dtype)
        return extra * gate * m0


class EngramModule(nn.Module):
    """DeepSeek Engram multi-profundidad: 4 tablas coprimas + gating norm(h)·norm(k) + Conv1d causal."""

    def __init__(self, cfg: GolfoMoEV4Config, layer_seed: int):
        super().__init__()
        self.d = cfg.hidden_size
        self.eos_id = cfg.eos_token_id
        b = int(cfg.engram_buckets)
        self.mods = (b - 1, b - 13, b - 27, b - 49)
        self.t_c2 = nn.Embedding(self.mods[0], cfg.engram_dim)
        self.t_c3 = nn.Embedding(self.mods[1], cfg.engram_dim)
        self.t_r2 = nn.Embedding(self.mods[2], cfg.engram_dim)
        self.t_sk = nn.Embedding(self.mods[3], cfg.engram_dim)
        self.salt = 997 * (layer_seed + 1)

        cat_dim = 4 * cfg.engram_dim
        self.w_k = nn.Linear(cat_dim, self.d, bias=False)
        self.w_v = nn.Linear(cat_dim, self.d, bias=False)
        self.gate_bias = nn.Parameter(torch.tensor(-1.5))
        self.dw_weight = (
            nn.Parameter(torch.zeros(cfg.engram_conv_kernel, self.d)) if cfg.engram_conv_kernel > 1 else None
        )

    def forward(
        self,
        h: torch.Tensor,
        raw_ids: torch.Tensor,
        canon_ids: torch.Tensor,
        doc_ids: torch.Tensor,
        doc_masks: list[torch.Tensor],
    ) -> torch.Tensor:
        eos = self.eos_id
        t = raw_ids.size(1)
        not_eos = raw_ids.ne(eos)
        if t > 1:
            r1 = F.pad(raw_ids[:, :-1], (1, 0), value=eos)
            c1 = F.pad(canon_ids[:, :-1], (1, 0), value=eos)
            v1 = not_eos & F.pad(doc_ids[:, 1:] == doc_ids[:, :-1], (1, 0), value=False) & F.pad(not_eos[:, :-1], (1, 0), value=False)
        else:
            r1 = torch.full_like(raw_ids, eos)
            c1 = torch.full_like(canon_ids, eos)
            v1 = torch.zeros_like(not_eos)
        if t > 2:
            c2 = F.pad(canon_ids[:, :-2], (2, 0), value=eos)
            v2 = v1 & F.pad(doc_ids[:, 2:] == doc_ids[:, :-2], (2, 0), value=False) & F.pad(not_eos[:, :-2], (2, 0), value=False)
        else:
            c2 = torch.full_like(canon_ids, eos)
            v2 = torch.zeros_like(not_eos)

        m1 = v1.unsqueeze(-1).to(h.dtype)
        m2 = v2.unsqueeze(-1).to(h.dtype)
        s = self.salt
        hc2 = ((c1 * 1_000_003) ^ (canon_ids * 92_821 + s)) % self.mods[0]
        hc3 = ((c2 * 1_000_033) ^ (c1 * 193_496_63) ^ (canon_ids * 83_492_791 + s)) % self.mods[1]
        hr2 = ((r1 * 2_654_435_761) ^ (raw_ids * 1_000_003 + s)) % self.mods[2]
        hsk = ((c2 * 738_560_93) ^ (canon_ids * 19_349_663 + s)) % self.mods[3]

        e_cat = _rms_norm(
            torch.cat(
                [
                    self.t_c2(hc2).to(h.dtype) * m1,
                    self.t_c3(hc3).to(h.dtype) * m2,
                    self.t_r2(hr2).to(h.dtype) * m1,
                    self.t_sk(hsk).to(h.dtype) * m2,
                ],
                dim=-1,
            )
        )
        k_t = self.w_k(e_cat)
        v_t = self.w_v(e_cat)
        dot = (_rms_norm(h).float() * _rms_norm(k_t).float()).sum(dim=-1, keepdim=True) / math.sqrt(self.d)
        alpha = torch.sigmoid(dot + self.gate_bias.float()).to(h.dtype)
        gv = alpha * v_t
        if self.dw_weight is not None:
            gv = gv + F.silu(causal_doc_dwconv(gv, self.dw_weight, doc_masks))
        return h + gv * m1


class GolfoAttentionV4(nn.Module):
    """Atención GQA desacoplada (Q=attn_dim / KV=kv_heads*head_dim) con QK-Norm, XSA, gate y ValueRes."""

    def __init__(self, cfg: GolfoMoEV4Config, layer_idx: int):
        super().__init__()
        self.d = cfg.hidden_size
        self.attn_dim = cfg.attn_dim
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.use_qk_norm = cfg.use_qk_norm
        self.use_xsa = cfg.use_xsa
        self.use_gated_attention = cfg.use_gated_attention
        self.use_value_residual = cfg.use_value_residual and (layer_idx > 0)

        self.q_proj = nn.Linear(self.d, self.attn_dim, bias=False)
        self.k_proj = nn.Linear(self.d, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.attn_dim, self.d, bias=False)

        if self.use_qk_norm:
            self.q_norm = nn.Parameter(torch.ones(self.head_dim))
            self.k_norm = nn.Parameter(torch.ones(self.head_dim))
            self.q_gain = nn.Parameter(torch.full((1, self.num_heads, 1, 1), 1.5))

        if self.use_gated_attention:
            self.attn_gate = nn.Linear(self.d, self.num_heads, bias=True)

        if self.use_value_residual:
            self.v_res_logit = nn.Parameter(torch.full((1, 1, self.num_kv_heads, 1), -1.6))

    def _norm_w(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.head_dim,), weight=w.to(x.dtype), eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: Optional[torch.Tensor] = None,
        attn_mask=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(b, t, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim)

        v_raw = v
        if self.use_value_residual and v0 is not None:
            lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0.to(v.dtype)

        if self.use_qk_norm:
            q = self._norm_w(q, self.q_norm)
            k = self._norm_w(k, self.k_norm)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        if self.use_qk_norm:
            q = q * self.q_gain.to(q.dtype)

        repeat = self.num_heads // self.num_kv_heads
        if attn_mask is None:
            if repeat > 1 and (q.dtype == torch.float32 or not q.is_cuda):
                out = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1), is_causal=True
                )
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(repeat > 1))
        elif flex_attention is not None and isinstance(attn_mask, BlockMask):
            out = flex_attention(q, k, v, block_mask=attn_mask, enable_gqa=(repeat > 1))
        else:
            k_a = k.repeat_interleave(repeat, 1) if repeat > 1 else k
            v_a = v.repeat_interleave(repeat, 1) if repeat > 1 else v
            out = F.scaled_dot_product_attention(q, k_a, v_a, attn_mask=attn_mask[:, None])

        if self.use_xsa:
            v_xsa = v.repeat_interleave(repeat, 1) if repeat > 1 else v
            u = F.normalize(v_xsa.float(), dim=-1, eps=1e-6)
            out_f = out.float()
            out = (out_f - (out_f * u).sum(dim=-1, keepdim=True) * u).to(out.dtype)

        out = out.transpose(1, 2)
        if self.use_gated_attention:
            out = out * (2.0 * torch.sigmoid(self.attn_gate(x))).unsqueeze(-1).to(out.dtype)
        return self.o_proj(out.reshape(b, t, self.attn_dim)), v_raw


class FineGrainedMoEV4(nn.Module):
    """MoE fino con experto compartido (con puerta opcional), Spline-KAN7 compartida y F.grouped_mm contiguo."""

    def __init__(self, cfg: GolfoMoEV4Config, moe_backend: str = "auto"):
        super().__init__()
        d = cfg.hidden_size
        self.d = d
        self.n_experts = cfg.n_routed_experts
        self.top_k = cfg.num_experts_per_tok
        self.moe_dim = cfg.moe_intermediate_size
        self.moe_backend = moe_backend
        self.use_shared_gate = cfg.use_shared_gate

        self.gate = nn.Linear(d, self.n_experts, bias=False)
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_experts, dtype=torch.float32))
        self.register_buffer("_load_accum", torch.zeros(self.n_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("_entropy_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_entropy_steps", torch.zeros((), dtype=torch.float32), persistent=False)

        # Pesos contiguos [E, D, H] y [E, H, D] para F.grouped_mm sin trasponer
        self.w_up = nn.Parameter(torch.empty(self.n_experts, d, self.moe_dim))
        self.w_down = nn.Parameter(torch.empty(self.n_experts, self.moe_dim, d))
        self.expert_act = SplineKAN7(self.moe_dim) if cfg.ffn_act == "splinekan7" else None

        self.shared_experts = (
            SharedOrDenseMLP(d, cfg.shared_intermediate_size, act=cfg.ffn_act)
            if cfg.shared_intermediate_size > 0
            else None
        )
        self.shared_gate = nn.Linear(d, 1, bias=False) if (self.shared_experts is not None and self.use_shared_gate) else None

    def _compute_dtype(self, x_flat: torch.Tensor) -> torch.dtype:
        if x_flat.is_cuda and torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
        return x_flat.dtype

    def _use_grouped_mm(self, x_flat: torch.Tensor) -> tuple[bool, torch.dtype]:
        dt = self._compute_dtype(x_flat)
        if self.moe_backend == "loop":
            return False, dt
        can = hasattr(F, "grouped_mm") and x_flat.is_cuda and dt in (torch.bfloat16, torch.float16)
        if self.moe_backend == "grouped_mm" and not can:
            raise RuntimeError(f"grouped_mm requiere CUDA+BF16/FP16 (cuda={x_flat.is_cuda}, dtype={dt})")
        return can, dt

    def _act(self, h: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        if self.expert_act is not None:
            return self.expert_act(h).to(dt)
        hr = F.relu(h)
        return (hr * hr).to(dt)

    @torch.compiler.disable
    def _routed_loop(self, x_sorted: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        chunks = x_sorted.split(counts.tolist(), dim=0)
        outs = []
        for e, chunk in enumerate(chunks):
            if chunk.shape[0] == 0:
                continue
            h = chunk @ self.w_up[e].to(chunk.dtype)
            h = self._act(h, chunk.dtype)
            outs.append(h @ self.w_down[e].to(chunk.dtype))
        return torch.cat(outs, dim=0) if outs else x_sorted.new_empty(0, self.d)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        x_flat = x.reshape(-1, d)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(x_flat.float(), self.gate.weight.float())
            z_loss = logits.square().mean()
            scores = logits.sigmoid()
            with torch.no_grad():
                sel_scores = scores + self.e_score_correction_bias.unsqueeze(0)
                topk_idx = torch.topk(sel_scores, k=self.top_k, dim=-1, sorted=False)[1]
            topk_w = scores.gather(1, topk_idx)
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
            flat_exp = topk_idx.reshape(-1)
            counts = torch.zeros(self.n_experts, device=flat_exp.device, dtype=torch.int32)
            counts.scatter_add_(0, flat_exp, torch.ones_like(flat_exp, dtype=torch.int32))
            probs_sm = logits.softmax(dim=-1).mean(dim=0)
            frac = counts.float() / max(flat_exp.numel(), 1)
            aux_loss = self.n_experts * (frac * probs_sm).sum()

        if self.training:
            with torch.no_grad():
                self._load_accum.add_(counts.float())
                probs_e = scores.detach() / (scores.detach().sum(dim=-1, keepdim=True) + 1e-12)
                ent = -(probs_e * (probs_e + 1e-12).log()).sum(dim=-1).mean()
                self._entropy_sum.add_(ent)
                self._entropy_steps.add_(1.0)

        order = torch.argsort(flat_exp)
        token_idx = torch.div(order, self.top_k, rounding_mode="floor")
        x_sorted = x_flat.index_select(0, token_idx)
        w_sorted = topk_w.reshape(-1).index_select(0, order).unsqueeze(-1)

        use_gmm, dt = self._use_grouped_mm(x_sorted)
        if use_gmm:
            offs = counts.cumsum(0, dtype=torch.int32)
            h_mid = F.grouped_mm(x_sorted.to(dt), self.w_up.to(dt), offs=offs, out_dtype=dt)
            h_mid = self._act(h_mid, dt)
            y_sorted = F.grouped_mm(h_mid, self.w_down.to(dt), offs=offs, out_dtype=dt)
        else:
            y_sorted = self._routed_loop(x_sorted, counts)

        routed_out = torch.zeros_like(x_flat, dtype=torch.float32)
        routed_out.index_add_(0, token_idx, y_sorted.float() * w_sorted)

        out = routed_out.to(x.dtype)
        if self.shared_experts is not None:
            s_out = self.shared_experts(x_flat)
            if self.shared_gate is not None:
                s_out = s_out * (2.0 * torch.sigmoid(self.shared_gate(x_flat))).to(s_out.dtype)
            out = out + s_out
        return out.view(b, t, d), z_loss, aux_loss


class GolfoBlockV4(nn.Module):
    def __init__(self, cfg: GolfoMoEV4Config, layer_idx: int, moe_backend: str = "auto"):
        super().__init__()
        d = cfg.hidden_size
        self.layer_idx = layer_idx
        self.is_moe = layer_idx >= cfg.first_k_dense_replace
        self.use_conv = cfg.conv_kernel_size > 1
        self.use_ple = cfg.ple_rank > 0 and layer_idx > 0

        self.in_norm_w = nn.Parameter(torch.ones(d))
        self.post_norm_w = nn.Parameter(torch.ones(d))
        if self.use_conv:
            self.conv_a = nn.Parameter(torch.zeros(cfg.conv_kernel_size, d))
            self.conv_c = nn.Parameter(torch.zeros(cfg.conv_kernel_size, d))

        self.self_attn = GolfoAttentionV4(cfg, layer_idx)
        self.mlp: nn.Module = (
            FineGrainedMoEV4(cfg, moe_backend=moe_backend)
            if self.is_moe
            else SharedOrDenseMLP(d, cfg.shared_intermediate_size * 2, act=cfg.ffn_act)
        )

        if self.use_ple:
            self.ple_proj = nn.Linear(cfg.ple_rank, d, bias=False)
            self.ple_gate = nn.Linear(d, 1, bias=False)

    def _norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), weight=w.to(x.dtype), eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        doc_masks: list[torch.Tensor],
        v0: Optional[torch.Tensor] = None,
        attn_mask=None,
        ple_vec: Optional[torch.Tensor] = None,
        not_eos_f: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.use_ple and ple_vec is not None:
            pg = torch.sigmoid(self.ple_gate(x).float() - 1.5).to(x.dtype)
            if not_eos_f is not None:
                pg = pg * not_eos_f.to(x.dtype)
            x = x + _rms_norm(self.ple_proj(ple_vec)) * pg

        h_a = self._norm(x, self.in_norm_w)
        if self.use_conv:
            h_a = h_a + causal_doc_dwconv(h_a, self.conv_a, doc_masks)
        attn_out, v_raw = self.self_attn(h_a, cos, sin, v0=v0, attn_mask=attn_mask)
        x = x + attn_out

        h_m = self._norm(x, self.post_norm_w)
        if self.use_conv:
            h_m = h_m + causal_doc_dwconv(h_m, self.conv_c, doc_masks)
        if self.is_moe:
            m_out, z_loss, aux_loss = self.mlp(h_m)
            return x + m_out, v_raw, z_loss, aux_loss
        return x + self.mlp(h_m), v_raw, None, None


@torch.no_grad()
def _compute_suffix_match_cascade(
    input_ids: torch.Tensor,
    doc_ids: torch.Tensor,
    max_order: int = 5,
) -> list[torch.Tensor]:
    """Calcula eq_k(i, j): igualdad exacta de sufijo de longitud k, j < i, mismo documento."""
    b, t = input_ids.shape
    same_strict = (doc_ids[:, :, None] == doc_ids[:, None, :]) & torch.ones(
        t, t, device=input_ids.device, dtype=torch.bool
    ).tril(diagonal=-1).unsqueeze(0)
    eq1 = (input_ids[:, :, None] == input_ids[:, None, :]) & same_strict
    matches = [eq1]
    cur = eq1
    for _ in range(1, max_order):
        prev = F.pad(cur[:, :-1, :-1], (1, 0, 1, 0), value=False)
        cur = prev & eq1
        matches.append(cur)
    return matches


@torch.no_grad()
def _rosa_best_continuation(
    eq_matches: list[torch.Tensor],
    max_order: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Devuelve (j_plus_1, has_match) estrictamente causal (j <= i - 2 -> j + 1 < i)."""
    b, t, _ = eq_matches[0].shape
    device = eq_matches[0].device
    # Requerir j <= i - 2 garantiza que j + 1 < i (nunca lee la posición actual i)
    strict_prev2 = torch.ones(t, t, device=device, dtype=torch.bool).tril(diagonal=-2).unsqueeze(0)
    order_map = torch.zeros((b, t, t), device=device, dtype=torch.int32)
    for k in range(min(max_order, len(eq_matches))):
        order_map = torch.where(eq_matches[k] & strict_prev2, k + 1, order_map)
    j_pos = torch.arange(t, device=device, dtype=torch.int32).view(1, 1, t)
    score = torch.where(order_map > 0, order_map * (t + 1) + j_pos, torch.zeros_like(order_map))
    best_score, best_j = score.max(dim=-1)
    has_match = best_score > 0
    best_jp1 = torch.where(has_match, (best_j + 1).clamp(max=t - 1), torch.zeros_like(best_j))
    return best_jp1, has_match


def _gather_seq(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))


class GolfoMoEV4Model(nn.Module):
    def __init__(self, cfg: GolfoMoEV4Config, moe_backend: str = "auto"):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_size
        self.embed_tokens = nn.Embedding(cfg.vocab_size, d)

        # Buffers persistentes deterministas de normalización ByteLevel UTF-8 (guardados en safetensors)
        self.register_buffer("canon_id_map", torch.arange(cfg.vocab_size, dtype=torch.int64))
        self.register_buffer("suffix3_map", torch.zeros(cfg.vocab_size, dtype=torch.int64))
        self.register_buffer("prefsuf_map", torch.zeros(cfg.vocab_size, dtype=torch.int64))

        if cfg.use_smear:
            self.smear_lag = nn.Parameter(torch.zeros(d))
        if cfg.use_lag2:
            self.smear_lag2 = nn.Parameter(torch.zeros(d))
        if cfg.lex_buckets > 0:
            self.lex_mem = LexV5Memory(cfg)
        if cfg.ple_rank > 0:
            self.ple_embed = nn.Embedding(cfg.vocab_size, cfg.ple_rank)

        if cfg.use_rosa:
            self.rosa0_scale = nn.Parameter(torch.zeros(d))
            self.rosa0_gate = nn.Linear(d, 1, bias=False)
            if 0 < cfg.rosa_mid_layer < cfg.num_hidden_layers:
                self.rosam_scale = nn.Parameter(torch.zeros(d))
                self.rosam_gate = nn.Linear(d, 1, bias=False)

        self.layers = nn.ModuleList(
            [GolfoBlockV4(cfg, i, moe_backend=moe_backend) for i in range(cfg.num_hidden_layers)]
        )
        self.engrams = nn.ModuleDict(
            {
                str(li): EngramModule(cfg, li)
                for li in cfg.engram_layers
                if 0 < li < cfg.num_hidden_layers
            }
        )
        self.norm_w = nn.Parameter(torch.ones(d))

        self.half_layers = cfg.num_hidden_layers // 2
        if cfg.use_unet_skips and self.half_layers > 0:
            self.unet_scales = nn.Parameter(torch.zeros(self.half_layers, d))
        if cfg.use_x0_residual and cfg.num_hidden_layers > 1:
            self.x0_lambdas = nn.Parameter(torch.zeros(cfg.num_hidden_layers - 1, d))
        if cfg.use_readout_skip and cfg.num_hidden_layers > 2:
            self.readout_weights = nn.Parameter(torch.zeros(cfg.num_hidden_layers))

        # Salida adaptativa de 8 ramas: [gen, ptr0, ptr1, suf1g, suf2g, suf3g, suf4g, suf5-6g]
        self.n_branches = 1 + (cfg.pointer_heads if cfg.pointer_heads > 0 else 0) + (5 if cfg.use_suffix_branches else 0)
        if cfg.pointer_heads > 0:
            hp, dp = cfg.pointer_heads, cfg.pointer_dim
            self.ptr_proj = nn.Linear(d, 3 * hp * dp, bias=False)
            self.ptr_mid_proj = (
                nn.Linear(d, 2 * dp, bias=False)
                if (hp >= 2 and 0 < cfg.pointer_mid_layer < cfg.num_hidden_layers)
                else None
            )
            self.ptr_temp = nn.Parameter(torch.full((1, hp, 1, 1), float(cfg.pointer_init_temp)))
            self.ptr_dist_bias = nn.Parameter(torch.zeros(hp, cfg.pointer_dist_buckets))
            self.ptr_freq_bias = nn.Parameter(torch.zeros(hp))
            self.ptr_null_logit = nn.Parameter(torch.full((1, hp, 1, 1), -1.0))
            self.register_buffer(
                "dist_buckets",
                _build_log_dist_buckets(cfg.max_position_embeddings, cfg.pointer_dist_buckets),
                persistent=False,
            )

        if cfg.use_suffix_branches:
            self.suffix_discounts = nn.Parameter(torch.full((5,), -1.5))  # sigmoid(-1.5) ≈ 0.18
            self.suffix_recency = nn.Parameter(torch.tensor(float(cfg.suffix_recency_decay)))

        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.logit_bias = nn.Parameter(torch.tensor(0.0))
        stat_dim = 5 if cfg.use_suffix_branches else 0
        self.branch_router = nn.Linear(d + stat_dim, self.n_branches, bias=True)

        cos, sin = _rope_cache(cfg.max_position_embeddings, cfg.head_dim, device="cpu", base=cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attn_mask=None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t = input_ids.shape
        eos_id = self.cfg.eos_token_id
        doc_ids = compute_doc_ids(input_ids, eos_id)
        doc_causal = same_doc_causal_mask(doc_ids)

        if attn_mask is None and self.cfg.use_doc_mask:
            attn_mask = doc_causal

        doc_masks: list[torch.Tensor] = []
        max_k = max(self.cfg.conv_kernel_size, self.cfg.engram_conv_kernel)
        if max_k > 1:
            for o in range(1, max_k):
                if o < t:
                    doc_masks.append((doc_ids[:, o:] == doc_ids[:, :-o]).unsqueeze(-1))

        if t > self.cos.shape[0]:
            cos, sin = _rope_cache(t, self.cfg.head_dim, device=input_ids.device, base=self.cfg.rope_theta)
        else:
            cos, sin = self.cos[:t], self.sin[:t]

        canon_ids = self.canon_id_map[input_ids]
        suf3_ids = self.suffix3_map[input_ids]
        ps_ids = self.prefsuf_map[input_ids]
        not_eos_f = input_ids.ne(eos_id).unsqueeze(-1)

        # Precalcular cascada exacta de sufijos una sola vez (reutilizada por ROSA y ramas de sufijo)
        need_matches = self.cfg.use_rosa or self.cfg.use_suffix_branches
        eq_matches = (
            _compute_suffix_match_cascade(input_ids, doc_ids, max_order=5) if need_matches else []
        )
        rosa_jp1, rosa_has = (
            _rosa_best_continuation(eq_matches, max_order=self.cfg.rosa_max_order)
            if self.cfg.use_rosa
            else (None, None)
        )

        x = self.embed_tokens(input_ids)
        if x.device.type != "meta" and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = _rms_norm(x)

        if self.cfg.use_smear and t > 1:
            prev1 = F.pad(x[:, :-1], (0, 0, 1, 0))
            x = x + self.smear_lag.to(x.dtype) * prev1 * not_eos_f.to(x.dtype)
        if self.cfg.use_lag2 and t > 2:
            same2 = F.pad(doc_ids[:, 2:] == doc_ids[:, :-2], (2, 0), value=False).unsqueeze(-1)
            prev2 = F.pad(x[:, :-2], (0, 0, 2, 0))
            x = x + self.smear_lag2.to(x.dtype) * prev2 * same2.to(x.dtype)
        if self.cfg.lex_buckets > 0:
            x = x + self.lex_mem(x, input_ids, canon_ids, suf3_ids, ps_ids, doc_ids)

        if self.cfg.use_rosa and rosa_jp1 is not None:
            r0_vec = _gather_seq(x, rosa_jp1) * rosa_has.unsqueeze(-1).to(x.dtype)
            r0_g = torch.sigmoid(self.rosa0_gate(x).float() - 1.5).to(x.dtype)
            x = x + r0_vec * self.rosa0_scale.to(x.dtype) * r0_g

        ple_vec = (
            _rms_norm(self.ple_embed(input_ids).to(x.dtype))
            if self.cfg.ple_rank > 0
            else None
        )

        x0 = x
        v0: Optional[torch.Tensor] = None
        h_mid: Optional[torch.Tensor] = None
        skips: list[torch.Tensor] = []
        readout_acc: Optional[torch.Tensor] = None
        z_loss_sum: Optional[torch.Tensor] = None
        aux_loss_sum: Optional[torch.Tensor] = None
        n_moe = 0
        n_layers = self.cfg.num_hidden_layers
        mid_layer = self.cfg.pointer_mid_layer

        if self.cfg.use_readout_skip and hasattr(self, "readout_weights"):
            ro_w = torch.softmax(self.readout_weights.float(), dim=0).to(x.dtype)
        else:
            ro_w = None

        for i, layer in enumerate(self.layers):
            if str(i) in self.engrams:
                x = self.engrams[str(i)](x, input_ids, canon_ids, doc_ids, doc_masks)
            if self.cfg.use_unet_skips and i >= (n_layers - self.half_layers) and skips:
                dec_idx = i - (n_layers - self.half_layers)
                x = x + self.unet_scales[dec_idx].to(x.dtype) * skips.pop()
            if self.cfg.use_x0_residual and i > 0:
                x = x + self.x0_lambdas[i - 1].to(x.dtype) * x0
            if self.cfg.use_rosa and i == self.cfg.rosa_mid_layer and hasattr(self, "rosam_scale") and rosa_jp1 is not None:
                rm_vec = _gather_seq(x, rosa_jp1) * rosa_has.unsqueeze(-1).to(x.dtype)
                rm_g = torch.sigmoid(self.rosam_gate(x).float() - 1.5).to(x.dtype)
                x = x + rm_vec * self.rosam_scale.to(x.dtype) * rm_g

            x, v_raw, z_loss, aux_loss = layer(
                x, cos, sin, doc_masks, v0=v0, attn_mask=attn_mask, ple_vec=ple_vec, not_eos_f=not_eos_f
            )
            if i == 0:
                v0 = v_raw
            if i == mid_layer - 1:
                h_mid = x
            if self.cfg.use_unet_skips and i < self.half_layers:
                skips.append(x)
            if ro_w is not None:
                readout_acc = x * ro_w[i] if readout_acc is None else (readout_acc + x * ro_w[i])
            if z_loss is not None:
                z_loss_sum = z_loss if z_loss_sum is None else (z_loss_sum + z_loss)
                aux_loss_sum = aux_loss if aux_loss_sum is None else (aux_loss_sum + aux_loss)
                n_moe += 1

        h_out = readout_acc if readout_acc is not None else x
        h = F.rms_norm(h_out, (h_out.size(-1),), weight=self.norm_w.to(h_out.dtype), eps=1e-6)
        z_mean = (z_loss_sum / n_moe) if (z_loss_sum is not None and n_moe > 0) else h.new_zeros((), dtype=torch.float32)
        aux_mean = (aux_loss_sum / n_moe) if (aux_loss_sum is not None and n_moe > 0) else h.new_zeros((), dtype=torch.float32)

        # Construir distribuciones de copia (ramas 1..n_branches-1) en forma (B, R, T, T)
        copy_branches: list[torch.Tensor] = []
        match_stats_list: list[torch.Tensor] = []

        if self.cfg.pointer_heads > 0:
            hp, dp = self.cfg.pointer_heads, self.cfg.pointer_dim
            q_p, before_p, curr_p = self.ptr_proj(h).chunk(3, dim=-1)
            key_p = curr_p + F.pad(before_p[:, :-1], (0, 0, 1, 0)) * not_eos_f.to(h.dtype)
            q_p = _rms_norm(q_p.view(b, t, hp, dp).transpose(1, 2))
            key_p = _rms_norm(key_p.view(b, t, hp, dp).transpose(1, 2))
            if self.ptr_mid_proj is not None and h_mid is not None:
                # Cabeza 1 cruzada: Q final × K de capa intermedia (captura repetición semántica/estructural)
                mb, mc = self.ptr_mid_proj(h_mid).chunk(2, dim=-1)
                mid_k = mc + F.pad(mb[:, :-1], (0, 0, 1, 0)) * not_eos_f.to(h.dtype)
                key_p = key_p.clone()
                key_p[:, 1] = _rms_norm(mid_k)

            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                scores = (q_p.float() @ key_p.float().transpose(-2, -1)) * (dp ** -0.5) * self.ptr_temp.float()
                idx_pos = torch.arange(t, device=h.device)
                dist = (idx_pos[:, None] - idx_pos[None, :]).clamp(min=0)
                if t <= self.dist_buckets.numel():
                    bk = self.dist_buckets[dist]
                else:
                    bk = _build_log_dist_buckets(t, self.cfg.pointer_dist_buckets).to(h.device)[dist]
                scores = scores + self.ptr_dist_bias[:, bk].unsqueeze(0)
                if eq_matches:
                    freq = eq_matches[0].float().sum(dim=-1, keepdim=True).unsqueeze(1)  # (B, 1, T, 1)
                    scores = scores + self.ptr_freq_bias.view(1, hp, 1, 1) * torch.log1p(freq)
                allowed = doc_causal.unsqueeze(1)
                scores = scores.masked_fill(~allowed, float("-inf"))
                # Null-key aprendible: permite que la cabeza se abstenga cleanly (masa restante va a 0 copia)
                null_s = self.ptr_null_logit.float().expand(b, hp, t, 1)
                probs_with_null = torch.cat([scores, null_s], dim=-1).softmax(dim=-1)
                ptr_probs = probs_with_null[..., :-1]  # (B, hp, T, T)
                for hi in range(hp):
                    copy_branches.append(ptr_probs[:, hi])

        if self.cfg.use_suffix_branches:
            # 5 ramas exactas: continuación de sufijos 1g, 2g, 3g, 4g, 5-6g (token j+1 tras match en j < i)
            idx_pos = torch.arange(t, device=h.device)
            dist = (idx_pos[:, None] - idx_pos[None, :]).clamp(min=0).float()
            rec_w = torch.exp(-F.softplus(self.suffix_recency.float()) * dist).unsqueeze(0)
            for k_idx in range(5):
                m_k = eq_matches[k_idx].float()
                cnt = m_k.sum(dim=-1, keepdim=True)
                match_stats_list.append(torch.log1p(cnt.squeeze(-1)))
                disc = torch.sigmoid(self.suffix_discounts[k_idx].float())
                w_k = m_k * rec_w
                w_k = w_k / (w_k.sum(dim=-1, keepdim=True) + 1e-12)
                # Desplazar distribución de j -> j+1 (el token que sigue a la coincidencia)
                w_jp1 = F.pad(w_k[:, :, :-1], (1, 0), value=0.0) * (1.0 - disc)
                copy_branches.append(w_jp1)

        if copy_branches:
            copy_stack = torch.stack(copy_branches, dim=1)  # (B, R, T, T)
            router_in = torch.cat([h] + [s.unsqueeze(-1).to(h.dtype) for s in match_stats_list], dim=-1)
            branch_logits = self.branch_router(router_in).float()
            branch_w = branch_logits.softmax(dim=-1)  # (B, T, 1 + R)
            # Guardar (branch_w, copy_stack) agrupados en un único tensor no es necesario: devolvemos tupla
            return h, (branch_w, copy_stack), z_mean, aux_mean, None
        return h, None, z_mean, aux_mean, None


class _ChunkedLinearCEPerTokenV4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, weight, targets, chunk_size, softcap, l_scale, l_bias):
        h_2d = h.reshape(-1, h.shape[-1])
        t_1d = targets.reshape(-1)
        n = t_1d.numel()
        dt = h_2d.dtype
        w_c = weight.to(dt)
        sc = float(l_scale.item())
        sb = float(l_bias.item())
        ce_out = torch.empty(n, device=h.device, dtype=torch.float32)
        z_sum = h_2d.new_zeros((), dtype=torch.float32)
        for i in range(0, n, chunk_size):
            j = min(i + chunk_size, n)
            logits_i = F.linear(h_2d[i:j], w_c).float()
            if softcap > 0.0:
                logits_i = softcap * torch.tanh(logits_i / softcap)
            logits_i = logits_i * sc + sb
            lse = torch.logsumexp(logits_i, dim=-1)
            z_sum = z_sum + lse.square().sum()
            ce_out[i:j] = lse - logits_i.gather(1, t_1d[i:j].unsqueeze(1)).squeeze(1)
        ctx.save_for_backward(h, weight, targets, l_scale, l_bias)
        ctx.chunk_size = chunk_size
        ctx.softcap = softcap
        return ce_out.view(targets.shape), z_sum / n

    @staticmethod
    def backward(ctx, grad_ce, grad_z):
        h, weight, targets, l_scale, l_bias = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        softcap = ctx.softcap
        h_2d = h.reshape(-1, h.shape[-1])
        t_1d = targets.reshape(-1)
        g_1d = grad_ce.reshape(-1).float()
        gz = grad_z.float() / t_1d.numel()
        dt = h_2d.dtype
        w_c = weight.to(dt)
        sc = float(l_scale.item())
        sb = float(l_bias.item())

        grad_h = torch.empty_like(h_2d)
        grad_w = torch.zeros_like(weight, dtype=torch.float32)
        grad_scale = l_scale.new_zeros((), dtype=torch.float32)
        grad_bias = l_bias.new_zeros((), dtype=torch.float32)

        for i in range(0, t_1d.numel(), chunk_size):
            j = min(i + chunk_size, t_1d.numel())
            h_i = h_2d[i:j]
            t_i = t_1d[i:j]
            raw_i = F.linear(h_i, w_c).float()
            if softcap > 0.0:
                th = torch.tanh(raw_i / softcap)
                pre_i = softcap * th
            else:
                th = None
                pre_i = raw_i
            logits_i = pre_i * sc + sb
            lse = torch.logsumexp(logits_i, dim=-1, keepdim=True)
            probs = torch.exp(logits_i - lse)
            g_ce_i = g_1d[i:j].unsqueeze(1)
            dl_i = probs * (g_ce_i + 2.0 * gz * lse)
            dl_i.scatter_add_(1, t_i.unsqueeze(1), -g_ce_i)
            grad_scale.add_((dl_i * pre_i).sum())
            grad_bias.add_(dl_i.sum())
            dpre_i = dl_i * sc
            if th is not None:
                dpre_i = dpre_i * (1.0 - th * th)
            dpre_dt = dpre_i.to(dt)
            grad_h[i:j] = dpre_dt @ w_c
            grad_w.add_((dpre_dt.t() @ h_i).float())

        return grad_h.view_as(h), grad_w.to(weight.dtype), None, None, None, grad_scale.to(l_scale.dtype), grad_bias.to(l_bias.dtype)


def compute_multibranch_nll(
    h: torch.Tensor,
    lm_head_weight: torch.Tensor,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    mix_pack: Optional[tuple[torch.Tensor, torch.Tensor]],
    logit_scale: torch.Tensor,
    logit_bias: torch.Tensor,
    chunk_size: int = 4096,
    softcap: float = 30.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Devuelve (nll_por_token [B, T], logit_z_loss) sin materializar logits (B, T, V)."""
    if h.is_cuda and torch.is_autocast_enabled("cuda"):
        h = h.to(torch.get_autocast_dtype("cuda"))
    if chunk_size > 0:
        ce, logit_z = _ChunkedLinearCEPerTokenV4.apply(h, lm_head_weight, targets, chunk_size, float(softcap), logit_scale, logit_bias)
    else:
        raw = F.linear(h, lm_head_weight.to(h.dtype)).float()
        if softcap > 0.0:
            raw = softcap * torch.tanh(raw / softcap)
        logits = raw * logit_scale.float() + logit_bias.float()
        lse = torch.logsumexp(logits, dim=-1)
        logit_z = lse.square().mean()
        ce = lse - logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    if mix_pack is None:
        return ce, logit_z

    branch_w, copy_stack = mix_pack  # branch_w: (B, T, 1+R), copy_stack: (B, R, T, T)
    match_tok = (input_ids[:, None, :] == targets[:, :, None]).float()  # (B, T, T)
    # P_copy_combined[b, i] = sum_r w_r[b, i] * P_r(y[b, i] | <= i)
    w_copy = branch_w[:, :, 1:].transpose(1, 2)  # (B, R, T)
    p_copy_eff = (w_copy.unsqueeze(-1) * copy_stack).sum(dim=1)  # (B, T, T)
    p_copy_target = (p_copy_eff * match_tok).sum(dim=-1)  # (B, T)
    # Si un puntero usó null-key o un sufijo tuvo descuento, la masa no asignada refuerza P_gen!
    mass_copy = p_copy_eff.sum(dim=-1).clamp(max=1.0)
    w_gen_eff = (1.0 - mass_copy).clamp_min(1e-6)
    nll = -torch.logaddexp(
        w_gen_eff.log() - ce,
        p_copy_target.clamp_min(1e-30).log(),
    )
    return nll, logit_z


class GolfoMoEV4ForCausalLM(PreTrainedModel):
    config_class = GolfoMoEV4Config
    _supports_sdpa = True
    _tied_weights_keys = []

    def __init__(self, cfg: GolfoMoEV4Config, moe_backend: str = "auto"):
        super().__init__(cfg)
        self.model = GolfoMoEV4Model(cfg, moe_backend=moe_backend)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.post_init()
        self._init_custom_weights()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, 0.0, self.config.initializer_range)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _init_custom_weights(self) -> None:
        std = self.config.initializer_range
        res_std = std / math.sqrt(2 * self.config.num_hidden_layers)
        nn.init.normal_(self.model.embed_tokens.weight, 0.0, std)
        nn.init.normal_(self.lm_head.weight, 0.0, 0.007)

        if hasattr(self.model, "lex_mem"):
            for tbl in self.model.lex_mem.tables:
                nn.init.normal_(tbl.weight, 0.0, std)
            nn.init.normal_(self.model.lex_mem.proj.weight, 0.0, std)
            nn.init.zeros_(self.model.lex_mem.gate.weight)
        if hasattr(self.model, "ple_embed"):
            nn.init.normal_(self.model.ple_embed.weight, 0.0, std)
        if hasattr(self.model, "rosa0_gate"):
            nn.init.zeros_(self.model.rosa0_gate.weight)
            nn.init.zeros_(self.model.rosa0_scale)
        if hasattr(self.model, "rosam_gate"):
            nn.init.zeros_(self.model.rosam_gate.weight)
            nn.init.zeros_(self.model.rosam_scale)
        for eg in self.model.engrams.values():
            for tbl in (eg.t_c2, eg.t_c3, eg.t_r2, eg.t_sk):
                nn.init.normal_(tbl.weight, 0.0, std)
            nn.init.normal_(eg.w_k.weight, 0.0, std)
            nn.init.normal_(eg.w_v.weight, 0.0, res_std)
            if eg.dw_weight is not None:
                nn.init.zeros_(eg.dw_weight)

        # Router de salida arranca favoreciendo la rama generativa (evita ruido inicial de sufijos)
        nn.init.zeros_(self.model.branch_router.weight)
        with torch.no_grad():
            self.model.branch_router.bias.fill_(-2.0)
            self.model.branch_router.bias[0] = 2.0

        for layer in self.model.layers:
            if layer.use_conv:
                nn.init.zeros_(layer.conv_a)
                nn.init.zeros_(layer.conv_c)
            nn.init.normal_(layer.self_attn.q_proj.weight, 0.0, std)
            nn.init.normal_(layer.self_attn.k_proj.weight, 0.0, std)
            nn.init.normal_(layer.self_attn.v_proj.weight, 0.0, std)
            nn.init.normal_(layer.self_attn.o_proj.weight, 0.0, res_std)
            if layer.self_attn.use_gated_attention:
                nn.init.zeros_(layer.self_attn.attn_gate.weight)
                nn.init.zeros_(layer.self_attn.attn_gate.bias)
            if layer.use_ple:
                nn.init.normal_(layer.ple_proj.weight, 0.0, std)
                nn.init.zeros_(layer.ple_gate.weight)
            if isinstance(layer.mlp, FineGrainedMoEV4):
                nn.init.normal_(layer.mlp.gate.weight, 0.0, 0.002)
                layer.mlp.e_score_correction_bias.zero_()
                nn.init.normal_(layer.mlp.w_up, 0.0, std)
                nn.init.normal_(layer.mlp.w_down, 0.0, res_std)
                if layer.mlp.shared_experts is not None:
                    nn.init.normal_(layer.mlp.shared_experts.up_proj.weight, 0.0, std)
                    nn.init.normal_(layer.mlp.shared_experts.down_proj.weight, 0.0, res_std)
                if layer.mlp.shared_gate is not None:
                    nn.init.zeros_(layer.mlp.shared_gate.weight)
            else:
                nn.init.normal_(layer.mlp.up_proj.weight, 0.0, std)
                nn.init.normal_(layer.mlp.down_proj.weight, 0.0, res_std)

    def install_token_maps(self, tokenizer_json: Path) -> None:
        canon, suf3, ps = build_token_maps_from_tokenizer(tokenizer_json, self.config.vocab_size)
        self.model.canon_id_map.copy_(canon.to(self.model.canon_id_map.device))
        self.model.suffix3_map.copy_(suf3.to(self.model.suffix3_map.device))
        self.model.prefsuf_map.copy_(ps.to(self.model.prefsuf_map.device))

    def set_moe_backend(self, backend: str) -> None:
        for layer in self.model.layers:
            if isinstance(layer.mlp, FineGrainedMoEV4):
                layer.mlp.moe_backend = backend

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = True,
        **kwargs,
    ):
        if attention_mask is not None and not bool(attention_mask[:, 0].all()):
            raise ValueError("GolfoMoEV4ForCausalLM requiere relleno a la derecha.")

        h, mix_pack, _, _, _ = self.model(input_ids)
        raw = self.lm_head(h).float()
        cap = float(self.config.final_logit_softcap or 0.0)
        if cap > 0.0:
            raw = cap * torch.tanh(raw / cap)
        logits = raw * self.model.logit_scale.float() + self.model.logit_bias.float()

        if mix_pack is not None:
            branch_w, copy_stack = mix_pack
            w_copy = branch_w[:, :, 1:].transpose(1, 2)
            p_copy_eff = (w_copy.unsqueeze(-1) * copy_stack).sum(dim=1)  # (B, T, T)
            mass_copy = p_copy_eff.sum(dim=-1, keepdim=True).clamp(max=1.0)
            w_gen_eff = (1.0 - mass_copy).clamp_min(1e-6)
            prob = logits.softmax(dim=-1) * w_gen_eff
            prob.scatter_add_(-1, input_ids[:, None, :].expand_as(p_copy_eff), p_copy_eff)
            out_logits = prob.clamp_min(1e-38).log()
        else:
            out_logits = logits.log_softmax(dim=-1)

        loss = None
        if labels is not None:
            loss = F.nll_loss(out_logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())

        if not return_dict:
            return (loss, out_logits) if loss is not None else (out_logits,)
        return CausalLMOutputWithPast(loss=loss, logits=out_logits)

    @torch.no_grad()
    def update_expert_biases(self, gamma: float, ddp_world_size: int = 1) -> dict[str, float]:
        max_ratios, min_ratios, entropies, dead_total, bias_max = [], [], [], 0, 0.0
        for layer in self.model.layers:
            if not isinstance(layer.mlp, FineGrainedMoEV4):
                continue
            moe = layer.mlp
            load = moe._load_accum.clone()
            if ddp_world_size > 1 and torch.distributed.is_initialized():
                torch.distributed.all_reduce(load)
            total = load.sum().item()
            if total > 0:
                mean_load = load.mean()
                if gamma > 0.0:
                    moe.e_score_correction_bias.add_(gamma * torch.sign(mean_load - load)).clamp_(-4.0, 4.0)
                    moe.e_score_correction_bias.sub_(moe.e_score_correction_bias.mean())
                ratios = load / (mean_load + 1e-9)
                max_ratios.append(ratios.max().item())
                min_ratios.append(ratios.min().item())
                dead_total += int((ratios < 0.05).sum().item())
                bias_max = max(bias_max, moe.e_score_correction_bias.abs().max().item())
            if moe._entropy_steps.item() > 0:
                entropies.append((moe._entropy_sum / moe._entropy_steps).item())
            moe._load_accum.zero_()
            moe._entropy_sum.zero_()
            moe._entropy_steps.zero_()
        if not max_ratios:
            return {}
        return {
            "router_max_load": round(max(max_ratios), 3),
            "router_avg_max_load": round(sum(max_ratios) / len(max_ratios), 3),
            "router_min_load": round(min(min_ratios), 3),
            "router_entropy": round(sum(entropies) / max(len(entropies), 1), 3),
            "dead_experts": dead_total,
            "bias_abs_max": round(bias_max, 4),
        }


def count_params_v4(model: GolfoMoEV4ForCausalLM) -> dict[str, int]:
    """Cuenta parámetros únicos totales y activos matriciales por token (convención PR #124/#131)."""
    cfg = model.config
    totales = sum(p.numel() for p in model.parameters())
    lookup_params = model.model.embed_tokens.weight.numel()
    if hasattr(model.model, "lex_mem"):
        lookup_params += sum(t.weight.numel() for t in model.model.lex_mem.tables)
    if hasattr(model.model, "ple_embed"):
        lookup_params += model.model.ple_embed.weight.numel()
    for eg in model.model.engrams.values():
        lookup_params += sum(t.weight.numel() for t in (eg.t_c2, eg.t_c3, eg.t_r2, eg.t_sk))

    inactive_experts = 0
    for layer in model.model.layers:
        if isinstance(layer.mlp, FineGrainedMoEV4):
            per_exp = 2 * cfg.hidden_size * cfg.moe_intermediate_size
            inactive_experts += (cfg.n_routed_experts - cfg.num_experts_per_tok) * per_exp

    activos_matmul = totales - lookup_params - inactive_experts
    return {
        "totales": int(totales),
        "activos_matmul": int(activos_matmul),
        "tablas_lookup": int(lookup_params),
        "expertos_inactivos": int(inactive_experts),
    }


def estimate_flops_v4(
    cfg: GolfoMoEV4Config,
    params: dict[str, int],
    tokens: int,
    steps: int = 0,
    optim_step_flops: int = 0,
) -> dict[str, int]:
    t = cfg.max_position_embeddings
    d = cfg.hidden_size
    L = cfg.num_hidden_layers
    n_mm = params["activos_matmul"]
    # Proyecciones matmul activas (incl. lm_head, Engram k/v, PLE proj, ptr_proj, expertos top-k)
    flops_proj = 6 * n_mm * tokens
    # Atención causal desacoplada: 6*(T+1)*attn_dim*L*D + recomputación (T+1)*attn_dim*L*D
    attn_causal = 6 * (t + 1) * cfg.attn_dim * L * tokens
    attn_recomp = (t + 1) * cfg.attn_dim * L * tokens
    # Puntero causal de copia (2 cabezas × 64)
    ptr_flops = 6 * t * (cfg.pointer_heads * cfg.pointer_dim) * tokens if cfg.pointer_heads > 0 else 0
    # Reserva conservadora: ROSA + sufijos + Canon + índices + escalares + EMA
    overhead = (192 * d * L + 32 * cfg.vocab_size + 48 * t) * tokens
    optim_total = optim_step_flops * steps
    total_estricto = flops_proj + attn_causal + attn_recomp + ptr_flops + overhead + optim_total
    return {
        "flops_6nd_matmul": flops_proj,
        "flops_atencion_causal": attn_causal,
        "flops_recomp_atencion": attn_recomp,
        "flops_puntero": ptr_flops,
        "flops_optimizador": optim_total,
        "flops_overhead_escalar": overhead,
        "flops_detallados_estrictos": total_estricto,
    }


def save_checkpoint_v4(
    model: GolfoMoEV4ForCausalLM,
    out_dir: Path,
    tokenizer_json: Path,
    dtype: torch.dtype | None = torch.bfloat16,
) -> None:
    from transformers import PreTrainedTokenizerFast

    out_dir.mkdir(parents=True, exist_ok=True)
    copy_model = GolfoMoEV4ForCausalLM(model.config, moe_backend="auto")
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    copy_model.load_state_dict(sd, strict=True)

    if dtype is not None:
        copy_model = copy_model.to(dtype=dtype)
        # Mantener coeficientes de SplineKAN7, sesgos de router y calibración en FP32
        copy_model.model.logit_scale.data = copy_model.model.logit_scale.data.float()
        copy_model.model.logit_bias.data = copy_model.model.logit_bias.data.float()
        for layer in copy_model.model.layers:
            if isinstance(layer.mlp, FineGrainedMoEV4):
                layer.mlp.e_score_correction_bias.data = layer.mlp.e_score_correction_bias.data.float()
                if layer.mlp.expert_act is not None:
                    layer.mlp.expert_act.coeff.data = layer.mlp.expert_act.coeff.data.float()
                if layer.mlp.shared_experts is not None and layer.mlp.shared_experts.act is not None:
                    layer.mlp.shared_experts.act.coeff.data = layer.mlp.shared_experts.act.coeff.data.float()

    copy_model.save_pretrained(out_dir, safe_serialization=True)
    src_dir = Path(__file__).resolve().parent
    for fname in ("configuration_golfo_moe_v4.py", "modeling_golfo_moe_v4.py"):
        shutil.copyfile(src_dir / fname, out_dir / fname)
    PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_json),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out_dir)


GolfoMoEV4Config.register_for_auto_class()
GolfoMoEV4ForCausalLM.register_for_auto_class("AutoModelForCausalLM")
