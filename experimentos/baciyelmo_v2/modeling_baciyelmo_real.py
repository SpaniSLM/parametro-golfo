# INICIO MODULO HF
# Derivado de Alberti v4 (Iznardo), MoE-128 NS5 (Neorichi) y memoria de
# pablosanchezcontento-afk. Apache 2.0. Referencias y licencia al final.
# Astra incorpora una memoria de citas con persistencia, mezcla bayesiana
# causal, diccionario de continuaciones y corrección de fronteras BPE.
# https://github.com/cervanteslabs/parametro-golfo/pull/255
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


def _top_primes_below(limit: int, k: int) -> list[int]:
    primes: list[int] = []
    n = max(3, int(limit) - 1)
    if n % 2 == 0:
        n -= 1
    while len(primes) < k and n >= 3:
        is_p = True
        d = 3
        while d * d <= n:
            if n % d == 0:
                is_p = False
                break
            d += 2
        if is_p:
            primes.append(n)
        n -= 2
    while len(primes) < k:
        primes.append(max(2, limit))
    return primes


class Gen27W7Config(PretrainedConfig):
    model_type = "baciyelmo_real"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 512,
        num_hidden_layers: int = 18,
        attn_dim: int = 384,
        head_dim: int = 64,
        num_kv_heads: int = 2,
        # MoE
        moe_experts: int = 64,
        moe_topk: int = 3,
        moe_expert_dim: int = 320,
        moe_shared_dim: int = 512,
        moe_aux_weight: float = 0.005,
        moe_weighted_balance: bool = True,
        # Block features
        canon_kernel: int = 8,
        soft_xsa: bool = True,
        gated_attn: bool = True,
        value_residual: bool = True,
        unet_per_channel: bool = True,
        intra_doc_mask: bool = True,
        readout_layers: tuple[int, ...] = (5, 8),
        backout_layer: int = 12,
        value_embeds: int = 0,  # 0 (Arm A) or 2 (Arm B symmetric VE on (0,L-1) and (1,L-2))
        # Lexical & Engram memory
        lex_tables: int = 10,
        lex_buckets: int = 262144,
        lex_dim: int = 96,
        lex_ple_rank: int = 48,
        lex_mid_inject: bool = True,
        engram_layers: tuple[int, ...] = (5, 12),
        engram_post: bool = True,
        engram_tables: int = 6,
        engram_buckets: int = 65536,
        engram_dim: int = 32,
        engram_signed: bool = True,
        # MorphEmbed & MoS-Morph
        morph_dim: int = 48,
        morph_vocab_size: int = 21000,
        morph_nnz: int = 285000,
        mos_rank: int = 48,
        loss_chunks: int = 4,
        # Retrieval & Readout
        rosa_layer0: bool = True,
        rosa_mid_canon: bool = True,
        delta_dim: int = 128,
        delta_heads: int = 2,
        delta_write_gate: bool = True,
        pointer_dim: int = 128,
        pointer_heads: int = 4,
        pointer_scale: float = 1.65,
        pointer_dist_buckets: int = 32,
        suffix_max_order: int = 16,
        suffix_recency_decay: float = 0.5,
        z_loss_weight: float = 1e-4,
        logit_calib: bool = True,
        # Standard HF fields
        max_position_embeddings: int = 1000,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        use_cache: bool = False,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.attn_dim = attn_dim
        self.head_dim = head_dim
        self.num_attention_heads = attn_dim // head_dim
        self.num_key_value_heads = num_kv_heads
        self.num_kv_heads = num_kv_heads
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.moe_expert_dim = moe_expert_dim
        self.moe_shared_dim = moe_shared_dim
        self.moe_aux_weight = moe_aux_weight
        self.moe_weighted_balance = moe_weighted_balance
        self.canon_kernel = canon_kernel
        self.soft_xsa = soft_xsa
        self.gated_attn = gated_attn
        self.value_residual = value_residual
        self.unet_per_channel = unet_per_channel
        self.intra_doc_mask = intra_doc_mask
        self.readout_layers = tuple(int(x) for x in readout_layers)
        self.backout_layer = int(backout_layer)
        self.value_embeds = int(value_embeds)
        self.lex_tables = lex_tables
        self.lex_buckets = lex_buckets
        self.lex_dim = lex_dim
        self.lex_ple_rank = lex_ple_rank
        self.lex_mid_inject = lex_mid_inject
        self.engram_layers = tuple(int(x) for x in engram_layers)
        self.engram_post = bool(engram_post)
        self.engram_tables = engram_tables
        self.engram_buckets = engram_buckets
        self.engram_dim = engram_dim
        self.engram_signed = bool(engram_signed)
        self.morph_dim = morph_dim
        self.morph_vocab_size = int(morph_vocab_size)
        self.morph_nnz = int(morph_nnz)
        self.mos_rank = mos_rank
        self.loss_chunks = loss_chunks
        self.rosa_layer0 = rosa_layer0
        self.rosa_mid_canon = rosa_mid_canon
        self.delta_dim = delta_dim
        self.delta_heads = delta_heads
        self.delta_write_gate = delta_write_gate
        self.pointer_dim = pointer_dim
        self.pointer_heads = pointer_heads
        self.pointer_scale = pointer_scale
        self.pointer_dist_buckets = pointer_dist_buckets
        self.suffix_max_order = suffix_max_order
        self.suffix_recency_decay = suffix_recency_decay
        self.z_loss_weight = z_loss_weight
        self.logit_calib = logit_calib
        self.max_position_embeddings = max_position_embeddings


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def apply_dyn_dropout(
    x: torch.Tensor, p: torch.Tensor | float, training: bool
) -> torch.Tensor:
    """Compile-friendly dropout accepting a 0-D tensor prob (zero Dynamo recompiles on schedule!)."""
    if not training:
        return x
    if isinstance(p, (int, float)):
        return F.dropout(x, p=float(p), training=True) if p > 0.0 else x
    keep = (1.0 - p).clamp_min(1e-4)
    mask = (torch.rand(x.shape, device=x.device, dtype=torch.float32) >= p).to(x.dtype)
    return x * (mask / keep.to(x.dtype))


def apply_spline_kan7(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """7-knot C1 quadratic spline per channel (exact ReLU^2 at init)."""
    z = x.float()
    a, b, c, d1, d2, d3, e1, e2, e3 = coeff.float().unbind(dim=0)
    zp = z.relu()
    zn = (-z).relu()
    out = a * z + b * zp.square() - c * zn.square()
    out = (
        out
        + d1 * (z - 0.75).relu().square()
        + d2 * (z - 1.75).relu().square()
        + d3 * (z - 3.0).relu().square()
        - e1 * (-z - 0.75).relu().square()
        - e2 * (-z - 1.75).relu().square()
        - e3 * (-z - 3.0).relu().square()
    )
    return out.to(x.dtype)


def _init_spline7(h: int) -> nn.Parameter:
    init = torch.zeros((9, h), dtype=torch.float32)
    init[1] = 1.0
    return nn.Parameter(init)


class CausalCanonConv(nn.Module):
    """Causal depthwise short-conv (k=8 or k=4, identity-init) with strict <eos> reset."""

    def __init__(self, d: int, k: int = 8):
        super().__init__()
        self.k = k
        w = torch.zeros(k, d)
        w[0] = 1.0
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for off in range(1, self.k):
            if off >= t:
                break
            shifted = F.pad(x[:, :-off, :], (0, 0, off, 0))
            same_doc = doc_id[:, off:] == doc_id[:, :-off]
            same_doc = F.pad(same_doc, (off, 0), value=False)
            out = out + (shifted * same_doc.unsqueeze(-1).to(x.dtype)) * w[off]
        return out


class EngramModule(nn.Module):
    """Independent depth-specific Engram memory (6 x 65k x 32, +-1 count-sketch sign,
    context-dot gate, causal conv k=4, AND scheduled engram_dropout).
    """

    def __init__(
        self,
        d: int,
        n_tables: int = 6,
        buckets: int = 65536,
        dim: int = 32,
        signed: bool = True,
        salt: int = 0,
    ):
        super().__init__()
        self.n_tables = n_tables
        self.signed = signed
        self.salt = salt
        # Distinct prime sets per depth so the 3 Engram layers never collide identically
        all_p = _top_primes_below(buckets - salt * 131, n_tables)
        self.mods = all_p
        self.embs = nn.ModuleList(nn.Embedding(m, dim) for m in self.mods)
        in_d = n_tables * dim
        self.k_proj = nn.Linear(in_d, d, bias=False)
        self.v_proj = nn.Linear(in_d, d, bias=False)
        self.conv = CausalCanonConv(d, k=4)
        self.scale = nn.Parameter(torch.zeros(d))

    def forward(
        self,
        h: torch.Tensor,
        ids: torch.Tensor,
        cid: torch.Tensor,
        doc_id: torch.Tensor,
        eos: int,
        drop_p: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos), eos
        )
        s = self.salt + 1
        h_raw = [
            cprev1 * (32771 + 17 * s) + cid,  # canon 2g A
            cid * (40503 + 29 * s) + cprev1 * 131,  # canon 2g B
            cprev2 * (68917 + 31 * s) + cprev1 * 31337 + cid,  # canon 3g A
            cprev2 * (92821 + 37 * s) + cprev1 * 17923 + cid * 7,  # canon 3g B
            cprev2 * (104729 + 41 * s) + cid,  # canon skip-2g
            prev1 * (52433 + 43 * s) + ids,  # raw 2g
        ]
        parts = []
        for idx_t, (tbl, hv) in enumerate(zip(self.embs, h_raw[: self.n_tables])):
            bkt = hv % self.mods[idx_t]
            e = rms_norm(tbl(bkt))
            if self.signed:
                # Independent hash bit for count-sketch +-1 sign
                sgn = 1.0 - 2.0 * (((hv * 2654435761 + 17 * (idx_t + 1)) >> 16) & 1).to(
                    e.dtype
                )
                e = e * sgn.unsqueeze(-1)
            parts.append(e)
        cat = torch.cat(parts, dim=-1)
        cat = apply_dyn_dropout(cat, drop_p, self.training)
        k_vec = rms_norm(self.k_proj(cat))
        v_vec = self.v_proj(cat)
        h_norm = rms_norm(h)
        # Context-conditioned dot-product gate
        dot = (h_norm * k_vec).sum(dim=-1, keepdim=True) / math.sqrt(h.size(-1))
        g = torch.sigmoid(dot - 1.5).to(h.dtype)
        out = self.conv(v_vec * g, doc_id)
        return h + self.scale.to(h.dtype) * out


class CausalDeltaReadoutV2(nn.Module):
    """Causal residual-prediction reader with Wave 7 contextual write-gate W_write.

    For each strictly earlier same-doc position j < t (with x_{j+1} != eos):
      r_j = W_v RMS(E[x_{j+1}]) - W_p h_j
      s_{t,j}^{(a)} = temp_a * <q_t, k_j> - decay_a * log(1 + t - j) + logsigmoid(W_write h_j)
    Null-key column allows abstention. Zero persistent state; strictly causal.
    """

    def __init__(
        self, d: int, delta_dim: int = 128, heads: int = 2, write_gate: bool = True
    ):
        super().__init__()
        assert delta_dim % heads == 0
        self.heads = heads
        self.hd = delta_dim // heads
        self.q_proj = nn.Linear(d, delta_dim, bias=False)
        self.k_proj = nn.Linear(d, delta_dim, bias=False)
        self.val_proj = nn.Linear(d, delta_dim, bias=False)
        self.pred_proj = nn.Linear(d, delta_dim, bias=False)
        self.o_proj = nn.Linear(delta_dim, d, bias=False)
        self.gate_proj = nn.Linear(d, 1, bias=False)
        self.log_temp = nn.Parameter(torch.zeros(heads))
        self.decay_raw = nn.Parameter(torch.full((heads,), -1.0))
        if write_gate:
            self.write_proj = nn.Linear(d, heads, bias=True)
            nn.init.zeros_(self.write_proj.weight)
            nn.init.constant_(self.write_proj.bias, 2.0)
        else:
            self.write_proj = None

    def forward(
        self,
        h: torch.Tensor,
        ids: torch.Tensor,
        next_emb: torch.Tensor,
        strict_prev: torch.Tensor,
        eos: int,
    ) -> torch.Tensor:
        b, t, _ = h.shape
        hn = rms_norm(h)
        q = rms_norm(self.q_proj(hn).view(b, t, self.heads, self.hd).transpose(1, 2))
        k = rms_norm(self.k_proj(hn).view(b, t, self.heads, self.hd).transpose(1, 2))

        err = self.val_proj(next_emb) - self.pred_proj(hn)
        err_h = err.view(b, t, self.heads, self.hd).transpose(1, 2)  # [B, H, T, Dh]

        temps = (1.5 / math.sqrt(self.hd)) * torch.exp(
            self.log_temp.float().clamp(-2.0, 2.0)
        )
        scores = (q @ k.mT).float() * temps[None, :, None, None]

        pos = torch.arange(t, device=h.device, dtype=torch.float32)
        log_dist = torch.log1p((pos[:, None] - pos[None, :]).clamp_min(0.0))
        dec = F.softplus(self.decay_raw.float())
        scores = scores - dec[None, :, None, None] * log_dist[None, None, :, :]

        if self.write_proj is not None:
            w_log = F.logsigmoid(self.write_proj(hn).float())  # [B, T, H]
            scores = scores + w_log.transpose(1, 2).unsqueeze(-2)

        next_ids = F.pad(ids[:, 1:], (0, 1), value=eos)
        valid = strict_prev & (next_ids != eos)[:, None, :]
        scores = scores.masked_fill(~valid[:, None, :, :], float("-inf"))
        null_col = torch.zeros(
            (b, self.heads, t, 1), device=h.device, dtype=torch.float32
        )
        attn = torch.cat((scores, null_col), dim=-1).softmax(dim=-1)[..., :-1]
        ret = (
            (attn.to(err_h.dtype) @ err_h)
            .transpose(1, 2)
            .reshape(b, t, self.heads * self.hd)
        )
        gate = torch.sigmoid(self.gate_proj(hn) - 1.5).to(h.dtype)
        return h + gate * self.o_proj(ret)


class DenseSharedFFN(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        self.spline_coeff = _init_spline7(h)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.down(apply_spline_kan7(self.up(z), self.spline_coeff))


class Gen27W7Block(nn.Module):
    def __init__(self, c: Gen27W7Config, layer_idx: int):
        super().__init__()
        d = c.hidden_size
        self.d = d
        self.layer_idx = layer_idx
        self.attn_dim = c.attn_dim
        self.head_dim = c.head_dim
        self.heads = self.attn_dim // c.head_dim
        self.kv_heads = c.num_kv_heads
        self.kv_dim = self.kv_heads * c.head_dim
        assert self.heads % self.kv_heads == 0

        self.soft_xsa = c.soft_xsa
        self.use_vres = c.value_residual and layer_idx > 0
        self.qkv = nn.Linear(d, self.attn_dim + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(self.attn_dim, d, bias=False)
        self.mix = nn.Parameter(torch.zeros(d))
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
        if c.soft_xsa:
            self.xsa_alpha = nn.Parameter(torch.ones((1, self.heads, 1, 1)))
        else:
            self.xsa_alpha = None
        self.gate = (
            nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated_attn else None
        )
        if self.use_vres:
            self.v_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15))

        # Optional symmetric Value Embedding gate
        self.has_ve = c.value_embeds > 0 and (
            layer_idx < c.value_embeds
            or layer_idx >= c.num_hidden_layers - c.value_embeds
        )
        if self.has_ve:
            self.ve_gate = nn.Parameter(torch.zeros((1, self.kv_heads, 1, 1)))
        else:
            self.ve_gate = None

        self.canon_a = CausalCanonConv(d, c.canon_kernel)
        self.canon_c = CausalCanonConv(d, c.canon_kernel)

        # Native 3D MoE weights (zero ModuleList / zero torch.stack overhead!)
        self.moe_experts = c.moe_experts
        self.moe_topk = c.moe_topk
        self.moe_exp_dim = c.moe_expert_dim
        self.moe_weighted_balance = c.moe_weighted_balance
        self.router = nn.Linear(d, c.moe_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(c.moe_experts))
        self.w_up = nn.Parameter(torch.empty(c.moe_experts, c.moe_expert_dim, d))
        self.w_down = nn.Parameter(torch.empty(c.moe_experts, d, c.moe_expert_dim))
        self.moe_spline_coeff = _init_spline7(c.moe_expert_dim)
        self.shared_ffn = DenseSharedFFN(d, c.moe_shared_dim)
        self.shared_gate = nn.Linear(d, 1, bias=False)

    def _attention(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        ve_vec: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
    ):
        b, t, _ = z.shape
        q, k, v = self.qkv(z).split([self.attn_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        if ve_vec is not None and self.ve_gate is not None:
            ve_h = ve_vec.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
            v = v + self.ve_gate.to(v.dtype) * rms_norm(ve_h)

        v0_out = v if v0 is None else v0
        if v0 is not None and self.use_vres:
            lam = self.v_lambda.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        q = rotate(q, cos, sin) * self.gain.to(q.dtype)
        k = rotate(k, cos, sin)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k_full = k.repeat_interleave(rep, dim=1)
            v_full = v.repeat_interleave(rep, dim=1)
        else:
            k_full, v_full = k, v

        if not self.training:
            # Deterministic FP32 math attention in eval() -> zero CUDA Flash/MemEff tile drift (<1e-6 future causality!)
            scale = 1.0 / math.sqrt(self.head_dim)
            attn_logits = (q.float() @ k_full.float().mT) * scale
            if attn_mask is not None:
                attn_logits = attn_logits.masked_fill(~attn_mask, float("-inf"))
            else:
                tri_m = torch.ones((t, t), device=q.device, dtype=torch.bool).tril()
                attn_logits = attn_logits.masked_fill(~tri_m, float("-inf"))
            a = (attn_logits.softmax(dim=-1) @ v_full.float()).to(q.dtype)
        elif attn_mask is not None:
            a = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask)
        else:
            a = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)

        u = F.normalize(v_full.float(), dim=-1, eps=1e-6).to(a.dtype)
        if self.xsa_alpha is not None:
            alp = self.xsa_alpha.float().clamp(0.0, 1.5).to(a.dtype)
            a = a - alp * (a * u).sum(-1, keepdim=True) * u
        else:
            a = a - (a * u).sum(-1, keepdim=True) * u

        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(
                z[..., : self.heads], self.gate.view(self.heads, self.heads)
            )
            a = a * (2.0 * gate.sigmoid()).unsqueeze(-1)
        return self.proj(a.reshape(b, t, self.attn_dim)), v0_out

    def _route_moe(self, z, **unused):
        return route(self, z)

    def forward(
        self,
        x: torch.Tensor,
        start: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        ve_vec: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        doc_id: torch.Tensor,
        tok_bal_w: torch.Tensor | None,
        resid_drop: torch.Tensor | float,
        routed_drop: torch.Tensor | float,
        use_grouped_mm: bool,
    ):
        x = x + self.mix.to(x.dtype) * start
        z = rms_norm(x)
        z = self.canon_a(z, doc_id)
        a_out, v0_out = self._attention(z, cos, sin, v0, ve_vec, attn_mask)
        x = x + apply_dyn_dropout(a_out, resid_drop, self.training)

        zn = rms_norm(x)
        zn = self.canon_c(zn, doc_id)
        sh_out = self.shared_ffn(zn) * (2.0 * torch.sigmoid(self.shared_gate(zn)))
        sh_out = apply_dyn_dropout(sh_out, resid_drop, self.training)
        rt_out, bal, bal_load = self._route_moe(
            zn, tok_bal_w=tok_bal_w, use_grouped_mm=use_grouped_mm
        )
        rt_out = apply_dyn_dropout(rt_out, routed_drop, self.training)
        return x + sh_out + rt_out, v0_out, bal, bal_load


def _build_log_dist_buckets(max_len: int, num_buckets: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.long)
    dist = (pos[:, None] - pos[None, :]).clamp_min(0)
    exact = min(8, num_buckets)
    if num_buckets <= exact:
        return dist.clamp(max=num_buckets - 1)
    log_buckets = num_buckets - exact
    max_d = max(exact + 1, max_len - 1)
    ratio = torch.log(dist.clamp_min(exact).float() / float(exact)) / math.log(
        float(max_d) / float(exact)
    )
    bucket_far = exact + (ratio * (log_buckets - 1)).long()
    return torch.where(dist < exact, dist, bucket_far.clamp(max=num_buckets - 1))


class Gen27W7ForCausalLM(PreTrainedModel):
    config_class = Gen27W7Config
    _supports_sdpa = True

    def __init__(self, config: Gen27W7Config):
        super().__init__(config)
        self.config = config
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d))

        # MorphEmbed + MoS-Morph
        self.morph_emb = nn.Embedding(c.morph_vocab_size, c.morph_dim)
        self.morph_to_emb = nn.Linear(c.morph_dim, d, bias=False)
        self.morph_to_head = nn.Linear(c.morph_dim, d, bias=False)
        self.head = nn.Linear(d, c.vocab_size, bias=False)
        self.mos_q = nn.Linear(d, c.mos_rank, bias=False)
        self.mos_base = nn.Parameter(torch.zeros(c.vocab_size, c.mos_rank))
        self.mos_gate = nn.Linear(d, 2, bias=True)
        # Persistent CSR buffers populated deterministically from tokenizer.json
        self.register_buffer(
            "morph_indices", torch.zeros(c.morph_nnz, dtype=torch.long), persistent=True
        )
        self.register_buffer(
            "morph_offsets",
            torch.zeros(c.vocab_size + 1, dtype=torch.long),
            persistent=True,
        )
        # Precomputed row indices for scatter_add (no CSR backward quirk under compile)
        self.register_buffer(
            "morph_tok_ids", torch.zeros(c.morph_nnz, dtype=torch.long), persistent=True
        )
        self.register_buffer(
            "morph_inv_cnt",
            torch.ones(c.vocab_size, 1, dtype=torch.float32),
            persistent=True,
        )

        # Optional symmetric Value Embeddings (Arm B)
        if c.value_embeds > 0:
            kv_dim = c.num_kv_heads * c.head_dim
            self.value_emb_tables = nn.ModuleList(
                nn.Embedding(c.vocab_size, kv_dim) for _ in range(c.value_embeds)
            )
        else:
            self.value_emb_tables = None

        # Backbone layers
        self.layers = nn.ModuleList(
            Gen27W7Block(c, i) for i in range(c.num_hidden_layers)
        )
        self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2, d))
        self.readout_scales = nn.Parameter(torch.zeros(len(c.readout_layers)))
        self.backout_scale = nn.Parameter(torch.zeros(()))

        # lex_v6 (10 coprime tables) + PLE in all layers 1..L-1 + mid-layer inject
        self.lex_mods = _top_primes_below(c.lex_buckets, c.lex_tables)
        self.lex_embs = nn.ModuleList(nn.Embedding(m, c.lex_dim) for m in self.lex_mods)
        lex_cat_d = c.lex_tables * c.lex_dim
        self.lex_proj = nn.Linear(lex_cat_d, d, bias=False)
        self.lex_gates = nn.Linear(d, c.lex_tables, bias=False)
        if c.lex_mid_inject:
            self.lex_mid_proj = nn.Linear(lex_cat_d, d, bias=False)
            self.lex_mid_gates = nn.Linear(d, c.lex_tables, bias=False)
        else:
            self.lex_mid_proj = None
            self.lex_mid_gates = None
        self.lex_ple_down = nn.Linear(lex_cat_d, c.lex_ple_rank, bias=False)
        self.lex_ple_gates = nn.ModuleList(
            nn.Linear(d, c.lex_ple_rank, bias=False)
            for _ in range(c.num_hidden_layers - 1)
        )
        self.lex_ple_ups = nn.ModuleList(
            nn.Linear(c.lex_ple_rank, d, bias=False)
            for _ in range(c.num_hidden_layers - 1)
        )
        self.register_buffer(
            "canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True
        )
        self.register_buffer(
            "suffix_table",
            torch.arange(c.vocab_size, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "prefix_table",
            torch.arange(c.vocab_size, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "suffix4_table",
            torch.arange(c.vocab_size, dtype=torch.long),
            persistent=True,
        )

        # Independent 3-depth Engram modules (layers 5, 12 + post_backbone)
        self.engram_layer_map = {int(li): idx for idx, li in enumerate(c.engram_layers)}
        n_eng = len(c.engram_layers) + (1 if c.engram_post else 0)
        self.engrams = nn.ModuleList(
            EngramModule(
                d,
                c.engram_tables,
                c.engram_buckets,
                c.engram_dim,
                c.engram_signed,
                salt=i,
            )
            for i in range(n_eng)
        )

        # 2-depth ROSA
        self.rosa_scale = nn.Parameter(torch.zeros(d))
        self.rosa_gate = nn.Linear(d, 1, bias=False)
        self.rosa_mid_scale = nn.Parameter(torch.zeros(d))
        self.rosa_mid_gate = nn.Linear(d, 1, bias=False)

        # CausalDeltaReadoutV2
        self.delta_readout = CausalDeltaReadoutV2(
            d, c.delta_dim, c.delta_heads, c.delta_write_gate
        )

        # 4-head multi-layer pointer (Head 0: final->copy, Head 1: mid->copy, Head 2: final-Q x mid-K -> copy, Head 3: final->induction j+1!)
        assert c.pointer_heads == 4 and c.pointer_dim % 4 == 0
        self.ptr_heads = 4
        self.ptr_hd = c.pointer_dim // 4
        self.pointer = nn.Linear(d, 3 * c.pointer_dim, bias=False)
        self.pointer_mid = nn.Linear(d, 3 * (2 * self.ptr_hd), bias=False)
        self.ptr_log_temp = nn.Parameter(torch.zeros(4))
        self.ptr_dist_bias = nn.Parameter(torch.zeros(4, c.pointer_dist_buckets))
        self.ptr_freq_scale = nn.Parameter(torch.zeros(4))
        self.ptr_lex_bias_h = nn.Parameter(torch.zeros(4, 3))

        # 11-branch verified CopyAbstain router:
        # [gen, ptr0, ptr1, ptr2, ptr3_ind, suf1, suf2, suf3, suf4, suf5_16_skip, suf_canon]
        self.n_branches = 11
        self.n_suf_branches = 6
        self.suf_discount_raw = nn.Parameter(torch.full((4,), -1.0))
        self.suf516_skip_w = nn.Parameter(torch.tensor(0.0))
        init_dec = math.log(math.expm1(c.suffix_recency_decay))
        self.suf_recency = nn.Parameter(torch.full((self.n_suf_branches,), init_dec))
        # Router MLP: h (512) + 16 suffix/match stats + 10 branch top-confidences + 10 branch entropies = 548 -> 64 -> 11
        self.n_stats = 16
        self.router_in = nn.Linear(d + self.n_stats + 10, 64, bias=True)
        self.router_out = nn.Linear(64, self.n_branches, bias=False)

        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))

        with torch.device("cpu"):
            self.buffers_for_reading()

    def buffers_for_reading(self):
        c = self.config

        max_len = c.max_position_embeddings
        pos = torch.arange(max_len, dtype=torch.float32)
        half = c.head_dim // 2
        phase = pos[:, None] * (
            10000.0 ** (-torch.arange(half, dtype=torch.float32) / half)
        )
        self.register_buffer("cos", phase.cos()[None, None], persistent=False)
        self.register_buffer("sin", phase.sin()[None, None], persistent=False)
        self.register_buffer(
            "tri",
            torch.ones(max_len, max_len, dtype=torch.bool).tril(),
            persistent=False,
        )
        self.register_buffer(
            "dist_buckets",
            _build_log_dist_buckets(max_len, c.pointer_dist_buckets),
            persistent=False,
        )
        init_b = [0.0, -2.0, -2.0, -2.0, -2.0, -3.2, -2.6, -2.2, -1.8, -1.6, -2.4]
        self.register_buffer(
            "router_bias_init",
            torch.tensor(init_b, dtype=torch.float32),
            persistent=False,
        )

    def reset_parameters(self):
        c = self.config
        res_std = 0.02 / math.sqrt(2 * c.num_hidden_layers)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        nn.init.normal_(self.head.weight, 0.0, 0.007)
        nn.init.normal_(self.morph_emb.weight, 0.0, 0.01)
        nn.init.zeros_(self.morph_to_emb.weight)
        nn.init.zeros_(self.morph_to_head.weight)
        nn.init.normal_(self.mos_base, 0.0, 0.01)
        nn.init.zeros_(self.mos_gate.weight)
        with torch.no_grad():
            self.mos_gate.bias.copy_(
                torch.tensor(
                    [0.0, -2.0],
                    device=self.mos_gate.bias.device,
                    dtype=self.mos_gate.bias.dtype,
                )
            )
        nn.init.zeros_(self.router_out.weight)
        nn.init.zeros_(self.lag)
        nn.init.zeros_(self.lag2)
        for tbl in self.lex_embs:
            nn.init.normal_(tbl.weight, 0.0, 0.01)
        nn.init.zeros_(self.lex_gates.weight)
        if self.lex_mid_gates is not None:
            nn.init.zeros_(self.lex_mid_gates.weight)
            nn.init.normal_(self.lex_mid_proj.weight, 0.0, res_std)
        for gm, um in zip(self.lex_ple_gates, self.lex_ple_ups):
            nn.init.zeros_(gm.weight)
            nn.init.normal_(um.weight, 0.0, res_std)
        for eng in self.engrams:
            for tbl in eng.embs:
                nn.init.normal_(tbl.weight, 0.0, 0.01)
            nn.init.normal_(eng.v_proj.weight, 0.0, res_std)
            nn.init.zeros_(eng.scale)
        nn.init.zeros_(self.rosa_scale)
        nn.init.zeros_(self.rosa_gate.weight)
        nn.init.zeros_(self.rosa_mid_scale)
        nn.init.zeros_(self.rosa_mid_gate.weight)
        nn.init.zeros_(self.delta_readout.o_proj.weight)
        nn.init.zeros_(self.delta_readout.gate_proj.weight)
        if self.delta_readout.write_proj is not None:
            nn.init.zeros_(self.delta_readout.write_proj.weight)
            nn.init.constant_(self.delta_readout.write_proj.bias, 2.0)
        nn.init.zeros_(self.ptr_dist_bias)
        nn.init.zeros_(self.ptr_freq_scale)
        nn.init.zeros_(self.ptr_log_temp)
        nn.init.zeros_(self.ptr_lex_bias_h)
        if c.logit_calib:
            nn.init.zeros_(self.calib_a)
            nn.init.zeros_(self.calib_b)
        if self.value_emb_tables is not None:
            for ve in self.value_emb_tables:
                nn.init.normal_(ve.weight, 0.0, 0.02)
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, 0.0, res_std)
            nn.init.normal_(layer.shared_ffn.down.weight, 0.0, res_std)
            nn.init.zeros_(layer.shared_gate.weight)
            nn.init.normal_(layer.w_up, 0.0, 0.02)
            nn.init.normal_(layer.w_down, 0.0, res_std)

    def _compose_morph_matrix(self) -> torch.Tensor:
        """Compute [V, morph_dim] mean character n-gram embedding per vocab token."""
        if not self.training:
            # Deterministic per-bag reduction in eval() (zero CUDA atomicAdd drift -> <1e-6 PR #149!)
            return F.embedding_bag(
                self.morph_indices,
                self.morph_emb.weight,
                self.morph_offsets[:-1],
                mode="mean",
            )
        gathered = self.morph_emb(self.morph_indices)  # [nnz, M]
        out = torch.zeros(
            (self.config.vocab_size, self.config.morph_dim),
            device=gathered.device,
            dtype=gathered.dtype,
        )
        out.index_add_(0, self.morph_tok_ids, gathered)
        return out * self.morph_inv_cnt.to(gathered.dtype)

    def _doubling_suffix_lengths(
        self, seq_ids: torch.Tensor, strict_prev: torch.Tensor, eos: int
    ) -> torch.Tensor:
        """Quijote V5 O(4*T^2) exact longest matching suffix length up to 16 tokens (strictly causal, EOS-reset)."""
        t = seq_ids.size(1)
        length = (
            strict_prev
            & (seq_ids[:, :, None] == seq_ids[:, None, :])
            & (seq_ids[:, :, None] != eos)
        ).to(torch.int32)
        for span in (1, 2, 4, 8):
            if span < t:
                prev = F.pad(length[:, :-span, :-span], (span, 0, span, 0))
                length = torch.where(length == span, length + prev, length)
        return length

    def _rosa_layer0_inject(
        self,
        ids: torch.Tensor,
        x_emb: torch.Tensor,
        tok_mat: torch.Tensor,
        length: torch.Tensor,
        cont_toks: torch.Tensor,
    ) -> torch.Tensor:
        t = ids.size(1)
        with torch.no_grad():
            pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.int32)[
                None, None, :
            ]
            stride = t + 2
            l_clamped = length.clamp(max=16)
            prio = torch.where(
                l_clamped >= 2,
                (l_clamped - 1) * stride + pos_idx,
                torch.zeros_like(l_clamped),
            )
            best_val, best_j = prio.max(dim=-1)
            has_rosa_b = best_val > 0
            has_rosa = has_rosa_b.unsqueeze(-1).to(x_emb.dtype)
        pred_tok = torch.where(has_rosa_b, cont_toks.gather(-1, best_j.long()), ids)
        rosa_emb = rms_norm(F.embedding(pred_tok, tok_mat))
        gate = torch.sigmoid(self.rosa_gate(x_emb) - 1.5).to(x_emb.dtype)
        return x_emb + (self.rosa_scale.to(x_emb.dtype) * gate * has_rosa) * rosa_emb

    def _rosa_mid_canon_inject(
        self, h: torch.Tensor, length: torch.Tensor, clength: torch.Tensor
    ) -> torch.Tensor:
        t = h.size(1)
        with torch.no_grad():
            pos_idx = torch.arange(1, t + 1, device=h.device, dtype=torch.int32)[
                None, None, :
            ]
            stride = t + 2
            raw_ord = length.clamp(max=4)
            can_ord = clength.clamp(max=4)
            # Prefer exact raw 4g/3g on ties, otherwise canonical 4g > 3g > 2g
            prio = torch.where(
                raw_ord >= 4,
                4 * stride + pos_idx,
                torch.where(
                    can_ord >= 4,
                    3 * stride + pos_idx,
                    torch.where(
                        raw_ord >= 3,
                        2 * stride + pos_idx,
                        torch.where(
                            can_ord >= 3,
                            stride + pos_idx,
                            torch.where(
                                can_ord >= 2, pos_idx, torch.zeros_like(raw_ord)
                            ),
                        ),
                    ),
                ),
            )
            best_val, best_j = prio.max(dim=-1)
            has_mid = (best_val > 0).unsqueeze(-1).to(h.dtype)

        h_cont = F.pad(h[:, 1:, :], (0, 0, 0, 1))
        idx_exp = best_j.long().unsqueeze(-1).expand(-1, -1, h.size(-1))
        gathered = rms_norm(h_cont.gather(1, idx_exp))
        gate = torch.sigmoid(self.rosa_mid_gate(rms_norm(h)) - 2.0).to(h.dtype)
        return h + (self.rosa_mid_scale.to(h.dtype) * gate * has_mid) * gathered

    def _suffix_branches(
        self,
        ids: torch.Tensor,
        length: torch.Tensor,
        clength: torch.Tensor,
        strict_prev: torch.Tensor,
        allowed: torch.Tensor,
        eos: int,
    ):
        t = ids.size(1)
        m1 = length >= 1
        m2 = length >= 2
        m3 = length >= 3
        m4 = length >= 4
        m5 = length >= 5

        # 1-skip bigram: ids[t]==ids[j] AND ids[t-2]==ids[j-2] within same document
        with torch.no_grad():
            same_prev = strict_prev & F.pad(
                allowed[:, :-1, :-1], (1, 0, 1, 0), value=False
            )
            same_prev2 = same_prev & F.pad(
                same_prev[:, :-1, :-1], (1, 0, 1, 0), value=False
            )
            m1_shift2 = (
                F.pad(m1[:, :-2, :-2], (2, 0, 2, 0), value=False)
                if t > 2
                else torch.zeros_like(m1)
            )
            m_skip = m1 & m1_shift2 & same_prev2

        pos = torch.arange(t, device=ids.device, dtype=torch.float32)
        dist_norm = (pos[:, None] - pos[None, :]).clamp_min(0.0) / float(
            self.config.max_position_embeddings
        )
        decays = F.softplus(self.suf_recency.float())
        discounts = torch.sigmoid(self.suf_discount_raw.float())

        div_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor] = []
        raw_masks: list[torch.Tensor] = []

        for idx_k, (mk, mk1) in enumerate(((m1, m2), (m2, m3), (m3, m4), (m4, m5))):
            with torch.no_grad():
                ordinal = 1 + mk1.sum(dim=-1)
                first_j = F.pad(ordinal[:, 1:] == 1, (0, 1), value=False)
                ord_j = F.pad(ordinal[:, 1:], (0, 1), value=1).float()
                cnt_k = mk.float().sum(dim=-1)
                uniq_k = (mk & first_j[:, None, :]).float().sum(dim=-1)
                div_k = uniq_k / cnt_k.clamp_min(1.0)
                om1 = (ord_j - 1.0).clamp_min(1.0)
                inc_j = ord_j * torch.log(ord_j.clamp_min(1.0)) - (
                    ord_j - 1.0
                ) * torch.log(om1)
                sum_clogc = (mk.float() * inc_j[:, None, :]).sum(dim=-1)
                h_k = (
                    torch.log(cnt_k.clamp_min(1.0)) - sum_clogc / cnt_k.clamp_min(1.0)
                ).clamp_min(0.0)
                div_list.append(div_k)
                ent_list.append(h_k)
            raw_masks.append(
                mk.float() * (1.0 - discounts[idx_k] * first_j[:, None, :].float())
            )

        # Branch 5: Long suffixes 5..16g (Quijote V5 exponential weighting) + 1-skip fallback
        with torch.no_grad():
            dist_raw = (pos[:, None] - pos[None, :]).clamp_min(0.0)
            l_over = (length - 5).clamp(0, 11).float()
            w_long_base = torch.where(
                m5,
                torch.pow(2.5, l_over) / torch.sqrt(1.0 + dist_raw / 8.0),
                torch.zeros_like(l_over),
            )
            skip_only = (m_skip & ~m3).float()
        w_skip = F.softplus(self.suf516_skip_w.float())
        raw_masks.append(w_long_base + w_skip * skip_only)

        # Branch 6 (11th overall): Canonical ByteLevel suffix continuations (1..4g canonical -> raw token ids[j+1])
        with torch.no_grad():
            cm1 = clength >= 1
            cm2 = clength >= 2
            cm3 = clength >= 3
            cm4 = clength >= 4
            w_canon = (
                cm1.float()
                + 7.0 * cm2.float()
                + 56.0 * cm3.float()
                + 448.0 * cm4.float()
            )
        raw_masks.append(w_canon)

        w_list: list[torch.Tensor] = []
        has_list: list[torch.Tensor] = []
        conf_list: list[torch.Tensor] = []
        for idx_k, wk in enumerate(raw_masks):
            wk = wk * torch.exp(-decays[idx_k] * dist_norm)
            denom = wk.sum(dim=-1, keepdim=True)
            has_k = denom.squeeze(-1) > 0.0
            wk = torch.where(
                denom > 0.0, wk / denom.clamp_min(1e-12), torch.zeros_like(wk)
            )
            w_list.append(wk)
            has_list.append(has_k)
            conf_list.append(wk.max(dim=-1).values.detach())

        with torch.no_grad():
            c1 = torch.log1p(m1.float().sum(dim=-1))
            c2 = torch.log1p(m2.float().sum(dim=-1))
            c3 = torch.log1p(m3.float().sum(dim=-1))
            c4 = torch.log1p(m4.float().sum(dim=-1))
            c5_16 = torch.log1p((m5 | m_skip).float().sum(dim=-1))
            max_len_feat = length.max(dim=-1).values.float() / 16.0
            c_canon = torch.log1p(cm1.float().sum(dim=-1))
            max_can = clength.max(dim=-1).values.clamp(max=4).float() / 4.0
            stats = torch.stack(
                [c1, c2, c3, c4, c5_16, max_len_feat, c_canon, max_can]
                + div_list
                + ent_list,
                dim=-1,
            )  # [B, T, 16]
        return w_list, has_list, stats, conf_list

    def distributions(
        self,
        ids: torch.Tensor,
        aux: bool = False,
        router_row_weights: torch.Tensor | None = None,
        lex_drop: torch.Tensor | float = 0.0,
        engram_drop: torch.Tensor | float = 0.0,
        resid_drop: torch.Tensor | float = 0.0,
        routed_drop: torch.Tensor | float = 0.0,
        use_grouped_mm: bool = True,
    ):
        c = self.config
        b, t = ids.shape
        eos = c.eos_token_id
        tok_bal_w = (
            router_row_weights.float().unsqueeze(1).expand(b, t).reshape(-1)
            if (
                router_row_weights is not None
                and self.training
                and c.moe_weighted_balance
            )
            else None
        )

        doc = (ids == eos).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]) & self.tri[:t, :t]
        strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)

        # Compose MorphEmbed once per batch [V, M] -> input & output weight delta
        morph_m = self._compose_morph_matrix()  # [V, morph_dim]
        tok_mat = self.tokens.weight + self.morph_to_emb(morph_m)
        x = rms_norm(F.embedding(ids, tok_mat))
        prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev_x * (ids != eos).unsqueeze(-1)
        if t >= 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            prev2_x = F.pad(x[:, :-2], (0, 0, 2, 0))
            valid2 = (ids != eos) & (prev1_id != eos)
            x = x + self.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1)

        # lex_v6 (10 tables) + PLE + mid-inject
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos), eos
        )
        cid = self.canon_table[ids]
        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos), eos
        )
        cprev3 = F.pad(cprev2[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
        )
        prev3 = F.pad(prev2[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
        )
        cprev4 = F.pad(cprev3[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos) | (prev2 == eos) | (prev3 == eos), eos
        )
        suf3_id = self.suffix_table[ids]
        pref3_id = self.prefix_table[ids]
        suf4_id = self.suffix4_table[ids]
        suf4_prev1 = F.pad(suf4_id[:, :-1], (1, 0), value=eos).masked_fill(
            ids == eos, eos
        )
        mods = self.lex_mods
        all_idxs = [
            (prev1 * 40503 + ids) % mods[0],
            (cid * 32771 + cprev1) % mods[1],
            (cprev2 * 68917 + cprev1 * 31337 + cid) % mods[2],
            (cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % mods[3],
            (cprev2 * 92821 + cid) % mods[4],
            (cprev1 * 65599 + suf3_id) % mods[5],
            (prev2 * 104729 + prev1 * 40503 + ids) % mods[6],
            (cprev1 * 92821 + pref3_id * 31337 + suf3_id) % mods[7],
            (cprev4 * 262139 + cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid)
            % mods[8],
            (suf4_prev1 * 65599 + suf4_id) % mods[9],
        ]
        lex_parts = [
            apply_dyn_dropout(rms_norm(tbl(ix)), lex_drop, self.training)
            for tbl, ix in zip(self.lex_embs, all_idxs)
        ]
        g_lex = torch.sigmoid(self.lex_gates(x) - 1.5)
        gated_lex = [p_k * g_lex[..., k : k + 1] for k, p_k in enumerate(lex_parts)]
        x = x + self.lex_proj(torch.cat(gated_lex, dim=-1))
        u_ple = rms_norm(self.lex_ple_down(torch.cat(lex_parts, dim=-1)))

        # Suffix length matrices (reused for ROSA0, mid ROSA, pointer lex bonus, and all 6 suffix branches!)
        length = self._doubling_suffix_lengths(ids, strict_prev, eos)
        clength = self._doubling_suffix_lengths(cid, strict_prev, eos)

        x = self._rosa_layer0_inject(ids, x, tok_mat, length, cont_toks)
        start = x
        attn_mask = allowed.unsqueeze(1) if c.intra_doc_mask else None
        cos = self.cos[:, :, :t].to(x.dtype)
        sin = self.sin[:, :, :t].to(x.dtype)

        # Precompute symmetric VE vectors if enabled
        ve_vecs = (
            [ve(ids) for ve in self.value_emb_tables]
            if self.value_emb_tables is not None
            else None
        )

        h = x
        v0 = None
        balance = x.new_zeros((), dtype=torch.float32)
        bal_loads: list[torch.Tensor] = []
        half_l = c.num_hidden_layers // 2
        enc_skips: list[torch.Tensor] = []
        readout_states: dict[int, torch.Tensor] = {}
        backout_h: torch.Tensor | None = None
        x_mid: torch.Tensor | None = None

        for idx_l, layer in enumerate(self.layers):
            if idx_l >= 1:
                g_ple = torch.sigmoid(self.lex_ple_gates[idx_l - 1](rms_norm(h)) - 2.0)
                h = h + self.lex_ple_ups[idx_l - 1](u_ple * g_ple)
            if self.lex_mid_proj is not None and idx_l == half_l:
                g_mid = torch.sigmoid(self.lex_mid_gates(rms_norm(h)) - 2.0)
                h = h + self.lex_mid_proj(
                    torch.cat(
                        [
                            p_k * g_mid[..., k : k + 1]
                            for k, p_k in enumerate(lex_parts)
                        ],
                        dim=-1,
                    )
                )
            if idx_l == half_l:
                h = self._rosa_mid_canon_inject(h, length, clength)
                x_mid = rms_norm(h)
            if idx_l >= c.num_hidden_layers - half_l:
                skip_idx = c.num_hidden_layers - 1 - idx_l
                h = h + self.unet_scales[skip_idx].to(h.dtype) * enc_skips[skip_idx]

            ve_in = None
            if ve_vecs is not None:
                if idx_l < c.value_embeds:
                    ve_in = ve_vecs[idx_l]
                elif idx_l >= c.num_hidden_layers - c.value_embeds:
                    ve_in = ve_vecs[c.num_hidden_layers - 1 - idx_l]

            h, v0, bl, b_load = layer(
                h,
                start,
                cos,
                sin,
                v0,
                ve_in,
                attn_mask,
                doc,
                tok_bal_w,
                resid_drop,
                routed_drop,
                use_grouped_mm,
            )
            balance = balance + bl
            bal_loads.append(b_load)

            if idx_l in self.engram_layer_map:
                h = self.engrams[self.engram_layer_map[idx_l]](
                    h, ids, cid, doc, eos, drop_p=engram_drop
                )
            if idx_l < half_l:
                enc_skips.append(h)
            if idx_l in c.readout_layers:
                readout_states[idx_l] = h
            if idx_l == c.backout_layer:
                backout_h = h

        if c.engram_post:
            h = self.engrams[-1](h, ids, cid, doc, eos, drop_p=engram_drop)

        # ReadoutSkip + backout
        for ri, rl in enumerate(c.readout_layers):
            h = h + self.readout_scales[ri].to(h.dtype) * rms_norm(readout_states[rl])
        if backout_h is not None:
            h = h - self.backout_scale.to(h.dtype) * backout_h

        # CausalDeltaReadoutV2 before head/pointer
        next_ids_pad = F.pad(ids[:, 1:], (0, 1), value=eos)
        next_emb = rms_norm(F.embedding(next_ids_pad, tok_mat))
        h = self.delta_readout(h, ids, next_emb, strict_prev, eos)
        x_final = rms_norm(h)

        # 4-head Multi-layer Pointer (Heads 0..2 copy ids[j], Head 3 induction ids[j+1]!)
        pq, pbefore, pcurr = self.pointer(x_final).chunk(3, -1)
        non_eos = (ids != eos).unsqueeze(-1).to(pcurr.dtype)
        pkey = pcurr + F.pad(pbefore[:, :-1], (0, 0, 1, 0)) * non_eos
        pq_h = pq.view(b, t, 4, self.ptr_hd).transpose(1, 2)
        pk_h = pkey.view(b, t, 4, self.ptr_hd).transpose(1, 2)

        pq_m, pb_m, pc_m = self.pointer_mid(x_mid).chunk(3, -1)
        pk_m = pc_m + F.pad(pb_m[:, :-1], (0, 0, 1, 0)) * non_eos
        pq_mh = pq_m.view(b, t, 2, self.ptr_hd).transpose(1, 2)
        pk_mh = pk_m.view(b, t, 2, self.ptr_hd).transpose(1, 2)
        # Head 0: final->final copy | Head 1: mid->mid copy | Head 2: final->mid copy | Head 3: final->final induction!
        pq_h = torch.cat(
            (pq_h[:, 0:1], pq_mh[:, 0:1], pq_h[:, 2:3], pq_h[:, 3:4]), dim=1
        )
        pk_h = torch.cat(
            (pk_h[:, 0:1], pk_mh[:, 0:1], pk_mh[:, 1:2], pk_h[:, 3:4]), dim=1
        )

        temps = (c.pointer_scale / math.sqrt(self.ptr_hd)) * torch.exp(
            self.ptr_log_temp.float().clamp(-2.0, 2.0)
        )
        scores_h = (rms_norm(pq_h) @ rms_norm(pk_h).mT).float() * temps[
            None, :, None, None
        ]
        scores_h = scores_h + self.ptr_dist_bias[
            :, self.dist_buckets[:t, :t]
        ].float().unsqueeze(0)

        same_tok_causal = (ids[:, :, None] == ids[:, None, :]) & allowed
        tok_freq = torch.log1p(same_tok_causal.sum(dim=-1).float())
        scores_h = (
            scores_h
            + self.ptr_freq_scale.float()[None, :, None, None]
            * tok_freq[:, None, None, :]
        )

        # Per-head 1..3g causal continuation bonus (on copy heads shifted +1; on induction head 3 directly on j!)
        m1 = length >= 1
        m2 = length >= 2
        m3 = length >= 3
        m1_s = F.pad(m1[:, :, :-1], (1, 0), value=False) & allowed
        m2_s = F.pad(m2[:, :, :-1], (1, 0), value=False) & allowed
        m3_s = F.pad(m3[:, :, :-1], (1, 0), value=False) & allowed
        lb = self.ptr_lex_bias_h.float()
        bonus_copy = (
            lb[:3, 0][None, :, None, None] * m1_s[:, None].float()
            + lb[:3, 1][None, :, None, None] * m2_s[:, None].float()
            + lb[:3, 2][None, :, None, None] * m3_s[:, None].float()
        )
        bonus_ind = (
            lb[3:4, 0][None, :, None, None] * m1[:, None].float()
            + lb[3:4, 1][None, :, None, None] * m2[:, None].float()
            + lb[3:4, 2][None, :, None, None] * m3[:, None].float()
        )
        scores_h = scores_h + torch.cat((bonus_copy, bonus_ind), dim=1)

        # Masking: heads 0..2 use allowed (j<=t); head 3 (induction) uses strict_prev (j<t) & next_id != eos!
        ind_valid = strict_prev & (next_ids_pad != eos)[:, None, :]
        mask_4h = torch.cat(
            (allowed.unsqueeze(1).expand(-1, 3, -1, -1), ind_valid.unsqueeze(1)), dim=1
        )
        scores_h = scores_h.masked_fill(~mask_4h, float("-inf"))
        null_col = torch.zeros((b, 4, t, 1), device=ids.device, dtype=torch.float32)
        full_ptr = torch.cat((scores_h, null_col), dim=-1).softmax(dim=-1)
        ptr_w = full_ptr[..., :-1]  # [B, 4, T, T]
        ptr_null = full_ptr[..., -1]  # [B, 4, T]

        # 6 Suffix branches
        suf_w_list, suf_has_list, suf_stats, suf_confs = self._suffix_branches(
            ids, length, clength, strict_prev, allowed, eos
        )

        # CopyAbstain 11-branch MLP router
        ptr_confs = [ptr_w[:, hi].max(dim=-1).values.detach() for hi in range(4)]
        router_feats = torch.cat(
            [
                x_final.float(),
                suf_stats.float(),
                torch.stack(ptr_confs + suf_confs, dim=-1).float(),
            ],
            dim=-1,
        )
        r_logits = self.router_out(
            F.silu(self.router_in(router_feats.to(self.router_in.weight.dtype)))
        ).float()
        r_logits = r_logits + self.router_bias_init
        no_mask = torch.zeros((b, t), device=ids.device, dtype=torch.bool)
        ind_has = ind_valid.any(dim=-1)
        branch_mask = torch.stack(
            [no_mask, no_mask, no_mask, no_mask, ~ind_has]
            + [~hk for hk in suf_has_list],
            dim=-1,
        )
        r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
        mix_probs = r_logits.softmax(dim=-1)

        # MoS-Morph head weights (composed once per batch!)
        w_lm = self.head.weight + self.morph_to_head(morph_m)
        w_mos = self.mos_base + morph_m  # [V, mos_rank]
        mos_pi = self.mos_gate(x_final).float().softmax(dim=-1)  # [B, T, 2]
        mos_h = self.mos_q(x_final)  # [B, T, mos_rank]

        out_pkg = (
            x_final,
            w_lm,
            mos_h,
            w_mos,
            mos_pi,
            ptr_w,
            ptr_null,
            suf_w_list,
            cont_toks,
            mix_probs,
        )
        if aux:
            return out_pkg, balance / c.num_hidden_layers, torch.stack(bal_loads, dim=0)
        return out_pkg

    def _compute_gen_logprobs_chunk(
        self,
        x_c: torch.Tensor,
        w_lm: torch.Tensor,
        mos_h_c: torch.Tensor,
        w_mos: torch.Tensor,
        mos_pi_c: torch.Tensor,
    ):
        logits_1 = F.linear(x_c, w_lm).float()
        if self.config.logit_calib:
            logits_1 = logits_1 + F.logsigmoid(self.calib_a * logits_1 + self.calib_b)
        log_z1 = logits_1.logsumexp(dim=-1)
        logits_2 = F.linear(mos_h_c, w_mos).float()
        log_z2 = logits_2.logsumexp(dim=-1)
        return logits_1, log_z1, logits_2, log_z2

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        details=False,
        **_,
    ):
        # Distribución completa para las comparaciones de desarrollo.
        out_pkg = self.distributions(input_ids, aux=False, use_grouped_mm=False)
        (
            x_final,
            w_lm,
            mos_h,
            w_mos,
            mos_pi,
            ptr_w,
            ptr_null,
            suf_w_list,
            cont_toks,
            mix_probs,
        ) = out_pkg
        t = input_ids.size(1)

        l1, _, l2, _ = self._compute_gen_logprobs_chunk(
            x_final, w_lm, mos_h, w_mos, mos_pi
        )
        p_gen_vocab = mos_pi[..., 0:1] * l1.softmax(dim=-1) + mos_pi[
            ..., 1:2
        ] * l2.softmax(dim=-1)

        w_gen = mix_probs[..., 0:1]
        cpy_total = None
        for hi in range(3):
            w_h = mix_probs[..., 1 + hi : 2 + hi]
            w_gen = w_gen + w_h * ptr_null[:, hi].unsqueeze(-1)
            term = w_h * ptr_w[:, hi]
            cpy_total = term if cpy_total is None else (cpy_total + term)

        # Head 3 is induction (emits cont_toks = ids[j+1])
        w_ind = mix_probs[..., 4:5]
        w_gen = w_gen + w_ind * ptr_null[:, 3].unsqueeze(-1)
        cont_w_total = w_ind * ptr_w[:, 3]
        for idx_k, wk in enumerate(suf_w_list):
            cont_w_total = cont_w_total + mix_probs[..., 5 + idx_k : 6 + idx_k] * wk

        probs = w_gen * p_gen_vocab
        probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), cpy_total)
        probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), cont_w_total)
        logp = probs.clamp_min(1e-30).log()
        result = logp - logp.logsumexp(dim=-1, keepdim=True)
        if details:
            return result, x_final, mix_probs
        return result


def choose(scores, bias, k):
    ids = (scores + bias).topk(k, dim=-1).indices
    raw = scores.gather(-1, ids).sigmoid()
    return ids, raw / raw.sum(-1, keepdim=True).clamp_min(1e-6)


def grouped(block, x, ids, tile=64):
    """Ordenar asignaciones y multiplicar por experto, sin límites de capacidad.

    La ruta por bloques se puede probar también en CPU. Asignaciones de relleno
    solo calculan filas nulas. No se descarta ni comparte ninguna predicción.
    """
    k = ids.size(-1)
    flat = ids.reshape(-1)
    order = flat.argsort(stable=True)
    count = torch.zeros(block.moe_experts, device=x.device, dtype=torch.long)
    count.scatter_add_(0, flat, torch.ones_like(flat))
    if tile == 0:
        results = torch.empty((len(flat), x.size(1)), device=x.device, dtype=x.dtype)
        for expert, ix in enumerate(order.split(count.tolist())):
            if len(ix):
                h = F.linear(x.index_select(0, ix // k), block.w_up[expert])
                h = apply_spline_kan7(h, block.moe_spline_coeff)
                results.index_copy_(0, ix, F.linear(h, block.w_down[expert]))
        return results.view(len(x), k, -1)
    tiles = (count + tile - 1) // tile
    end = tiles.cumsum(0)
    base = (end - tiles) * tile - (count.cumsum(0) - count)
    slots = torch.arange(len(flat), device=x.device) + base[flat[order]]
    n = (len(flat) + tile - 1) // tile + block.moe_experts
    who = torch.searchsorted(
        end, torch.arange(n, device=x.device), right=True
    ).clamp_max(block.moe_experts - 1)
    src = x.new_zeros(n * tile, x.size(-1))
    src.index_copy_(0, slots, x.index_select(0, order // k))
    h = torch.bmm(src.view(n, tile, -1), block.w_up.index_select(0, who).mT)
    act = apply_spline_kan7(h, block.moe_spline_coeff)
    out = torch.bmm(act, block.w_down.index_select(0, who).mT)
    back = torch.empty_like(slots).index_copy_(0, order, slots)
    return out.flatten(0, 1).index_select(0, back).view(len(x), k, -1)


def direct(block, x, ids):
    """Referencia FP32 del autor con grupos de 32 posiciones para limitar memoria."""
    values = []
    for batch, idx in zip(x.split(32), ids.split(32), strict=True):
        h = torch.einsum("nd,nkhd->nkh", batch, block.w_up[idx])
        h = apply_spline_kan7(h, block.moe_spline_coeff)
        values.append(torch.einsum("nkh,nkdh->nkd", h, block.w_down[idx]))
    return torch.cat(values)


def route(block, z):
    x = z.flatten(0, 1).float()
    scores = F.linear(x, block.router.weight.float())
    ids, w = choose(scores, block.router_bias.float(), block.moe_topk)
    if block.dispatch == "direct":
        y = direct(block, x, ids)
    else:
        y = grouped(block, x, ids, 64 if block.dispatch == "blocks" else 0)
    return (w.unsqueeze(-1) * y).sum(1).view_as(z), x.new_zeros(()), None


def select(net, dispatch):
    for layer in net.layers:
        layer.dispatch = dispatch
    return net


# Claves compatibles con las tablas de pablosanchezcontento-afk, PR 246.
# Cálculo adaptado de ng_addon_w7.py (Apache 2.0). Avisos al final.
_NG_P = 0x9E3779B97F4A7C15 - (1 << 64)
_NG_M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_NG_M2 = 0x94D049BB133111EB - (1 << 64)
_NG_LOW = (1 << 14) - 1
_NG_SIGN = -(1 << 63)


def _ng_shr(x: torch.Tensor, k: int) -> torch.Tensor:
    return (x >> k) & ((1 << (64 - k)) - 1)


def context_key(ids: torch.Tensor, c: int) -> torch.Tensor:
    """Clave del contexto de c tokens que acaba en t (ids[t-c+1..t]); valida para t >= c-1."""
    x = ids.long() + 1
    t = x.size(1)
    xp = F.pad(x, (c - 1, 0))
    h = torch.full_like(x, c)
    for k in range(c):
        h = h * _NG_P + xp[:, k : k + t]
    h = h ^ _ng_shr(h, 30)
    h = h * _NG_M1
    h = h ^ _ng_shr(h, 27)
    h = h * _NG_M2
    h = h ^ _ng_shr(h, 31)
    return (h & ~_NG_LOW) ^ _NG_SIGN


def lookup(keys, query):
    idx = torch.searchsorted(keys, query.contiguous()).clamp_max(len(keys) - 1)
    return idx, keys[idx] == query


def ng_gate(tab, ids, lp, state, mix):
    # La compuerta solo recibe el prefijo, sin acceso a las etiquetas.
    ent = -(lp.exp() * lp).sum(-1)
    t = torch.arange(ids.size(-1), device=ids.device)[None, :]
    feats = [ent, lp.amax(-1), torch.log1p(t.float()).expand_as(ent)]
    allow = [torch.ones_like(ent, dtype=torch.bool)]
    contexts = []
    for o in range(3, 8):
        k = str(o)
        h = context_key(ids, o)
        row, hit = lookup(tab["ng_ck" + k], h)
        hit = hit & (t >= o - 1)
        n = torch.where(hit, tab["ng_cb" + k][row], 0).float().clamp_min(1)
        s = torch.minimum(torch.where(hit, tab["ng_cs" + k][row], 0).float(), n)
        ok = hit & (s > 0)
        feats.extend([ok.float(), ok.float() * n.log1p(), s / n])
        allow.append(ok)
        contexts.append((k, h, n, s))
    x = F.gelu(F.linear(torch.stack(feats, -1), tab["ng_g1.weight"], tab["ng_g1.bias"]))
    logits = F.linear(x, tab["ng_g2.weight"], tab["ng_g2.bias"])
    v = state.float()
    hs = torch.cat(
        [v * (v.square().mean(-1, keepdim=True) + 1e-6).rsqrt(), mix.float()], -1
    )
    logits = logits + F.linear(hs, tab["ng_gh.weight"])
    w = logits.masked_fill(~torch.stack(allow, -1), -torch.inf).softmax(-1)
    coeff = w[..., 0]
    terms = []
    for j, (k, h, n, s) in enumerate(contexts, 1):
        coeff = coeff + w[..., j] * (1 - s / n)
        terms.append((k, h, w[..., j] / n))
    return coeff, terms


def ng_full(tab, lp, coeff, terms):
    """Distribución completa, incluidas todas las continuaciones de la memoria."""
    out = lp.exp() * coeff[..., None]
    flat = out.flatten(0, 1)
    for k, h, factor in terms:
        keys = tab["ng_pk" + k]
        lo = torch.searchsorted(keys, h)
        hi = torch.searchsorted(keys, h | _NG_LOW, right=True)
        counts = (hi - lo).flatten()
        rows = torch.arange(flat.size(0), device=lp.device).repeat_interleave(counts)
        start = (counts.cumsum(0) - counts).repeat_interleave(counts)
        idx = lo.flatten()[rows] + torch.arange(rows.numel(), device=lp.device) - start
        val = tab["ng_pa" + k][idx].float() * factor.flatten()[rows]
        flat.index_put_((rows, keys[idx] & _NG_LOW), val, accumulate=True)
    return out


VOCAB = 16384
LENS = (4, 5, 7, 11, 19)
SHIFT = (24, 21, 18, 16, 14)
MASK = VOCAB - 1


def marks(x):
    """Una clave por sufijo, más 14 bits libres para guardar la continuación."""
    if x.ndim != 2 or not (x.shape[1] and np.all((0 <= x) & (x < VOCAB))):
        raise ValueError("Se necesita una matriz de tokens")
    x = x.astype(np.uint64)
    h = np.zeros_like(x)
    key = np.zeros_like(x)
    age = np.arange(x.shape[1])[None, :]
    age = age - np.maximum.accumulate(np.where(x <= 1, age, -1), axis=1)
    for i in range(1, LENS[-1] + 1):
        if i > x.shape[1]:
            break
        h[:, i - 1 :] = (
            h[:, i - 1 :] * np.uint64(1000003) + x[:, : x.shape[1] - i + 1] + 1
        )
        if i in LENS:
            j = LENS.index(i)
            z = (h ^ (h >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
            z ^= z >> 31
            w = (SHIFT[j - 1] if j else 64) - SHIFT[j]
            key |= np.where(age >= i, (z >> (64 - w)) << SHIFT[j], 0)
    return key, age


def match(table, x):
    """Obtiene el intervalo contiguo de mayor coincidencia. Los hashes pueden colisionar."""
    keys, age = marks(x)
    keys = keys.ravel()
    age = age.ravel()
    depth = np.zeros(len(keys), np.int32)
    lo = np.zeros(len(keys), np.int64)
    counts = np.zeros(len(keys), np.int64)
    active = age >= 4
    for j, (length, shift) in enumerate(zip(LENS, SHIFT, strict=True), 1):
        a = np.flatnonzero(active & (age >= length))
        if not len(a):
            break
        start = (keys[a] >> shift) << shift
        left = table.searchsorted(start)
        right = table.searchsorted(start | ((1 << shift) - 1), side="right")
        good = right > left
        active[a] = good
        rows = a[good]
        lo[rows] = left[good]
        counts[rows] = (right - left)[good]
        depth[rows] = j
    # Si hay miles de testigos, no se muestrea un subconjunto sesgado.
    counts[counts > 128] = 0
    depth[counts == 0] = 0
    where = np.repeat(np.arange(len(keys)), counts)
    ix = lo[where] + np.arange(len(where)) - (counts.cumsum() - counts)[where]
    ids = (table[ix] & MASK).astype(np.int64)
    return depth.reshape(x.shape), counts.reshape(x.shape), where, ids


def tracker(x, depth, counts, observed_base, observed_other, stay):
    """Filtro predictivo. observed_* contiene SOLO x[1:] y tiene longitud T-1."""
    batch, width = x.shape
    if observed_base.shape != (batch, width - 1) or observed_other.shape != (
        batch,
        width - 1,
    ):
        raise ValueError("No debe entrar el objetivo pendiente")
    if np.any((observed_base < 0) | (observed_other < 0)):
        raise ValueError("Probabilidad negativa")
    # Probabilidad de comenzar a citar. Un contexto frecuente aporta menos
    # evidencia de una coincidencia larga por la colisión de las firmas.
    start = np.array([0.0, 0.005, 0.014, 0.055, 0.17, 0.34])[depth]
    start = start / np.maximum(counts, 1) ** 0.25
    out = np.empty_like(start)
    state = np.zeros(batch)
    for t in range(width):
        w = np.where(
            depth[:, t] > 0, start[:, t] + stay * state * (1 - start[:, t]), 0.0
        )
        out[:, t] = w
        if t + 1 == width:
            break
        a = w * observed_other[:, t]
        b = (1 - w) * observed_base[:, t]
        state = np.where(x[:, t + 1] > 1, a / np.maximum(a + b, 1e-100), 0.0)
    return out


def bayes(x, observed, prior):
    """Posterior de expertos causales con reinicio explícito en BOS y EOS."""
    if observed.shape != (len(x), x.shape[1] - 1, len(prior)):
        raise ValueError("Forma incorrecta de la evidencia")
    ll = np.log(observed.clip(1e-100))
    ratios = (ll - ll[:, :, :1]) * (x[:, 1:] > 1)[:, :, None]
    accum = np.pad(ratios.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    pos = np.arange(x.shape[1])[None, :]
    resets = np.maximum.accumulate(np.where(x <= 1, pos, 0), axis=1)
    s = accum - accum[np.arange(len(x))[:, None], resets] + np.log(prior)
    z = np.exp(s - s.max(2, keepdims=True))
    return z / z.sum(2, keepdims=True)


V = 16384


class Continuations:
    """Un único bit de evidencia por candidato. Solo se consulta el prefijo."""

    def __init__(self, words):
        self.letters = np.array(
            [w.decode(errors="replace").removeprefix(" ").isalpha() for w in words]
        )
        self.more = self.letters & np.array([not w.startswith(b" ") for w in words])
        self.edges = np.empty(0, dtype=np.int64)

    def keys(self, x):
        # Un cuarto fragmento desactiva la corrección hasta el siguiente inicio.
        cur = np.where(self.letters[x], x, 0).astype(np.int64)
        key = cur
        for _ in range(3):
            prev = np.pad(key[:, :-1], ((0, 0), (1, 0)))
            key = np.where(self.more[x], prev * V + cur, cur)
        return np.where(key < V**3, key, 0)

    def locations(self, x):
        key = self.keys(x).ravel()
        start = np.searchsorted(self.edges, key * V)
        counts = np.searchsorted(self.edges, (key + 1) * V) - start
        row = np.repeat(np.arange(len(key)), counts)
        col = (
            self.edges[(start + counts - counts.cumsum())[row] + np.arange(len(row))]
            % V
        )
        stops = np.zeros(len(key), dtype=bool)
        stops[row[col == 0]] = True
        return stops, row[col > 0], col[col > 0]


def support_device(ids, x, lex):
    safe, apo, lexicon = lex
    device = ids.device
    ok = np.zeros_like(x, dtype=bool)
    ok[:, 2:] = ~(
        apo[x[:, :-2]] | apo[x[:, 1:-1]] | (x[:, :-2] <= 1) | (x[:, 1:-1] <= 1)
    )
    invalid = safe[ids] & torch.from_numpy(ok).to(device)[:, :, None]
    stops, row, col = lexicon.locations(x)
    seen = (
        torch.from_numpy(stops).to(device)[:, None]
        & torch.from_numpy(~lexicon.more).to(device)[None, :]
    )
    seen[torch.from_numpy(row).to(device), torch.from_numpy(col).to(device)] = True
    return invalid, seen.view_as(invalid)


def real_probs(p, ids, table, lex):
    # La salida de desarrollo real, sin los controles ni las ramas descartadas.
    x = ids.cpu().numpy()
    invalid, seen = support_device(ids, x, lex)
    q = torch.where(invalid, p * (1.0 / 256), p)
    q = q / q.sum(-1, keepdim=True)
    q = torch.where(seen, 1.65 * q, q)
    q = q / q.sum(-1, keepdim=True)
    del invalid, seen
    depth, n, where, candidates = match(table, x)
    mass = np.pad(x[:, 1:], ((0, 0), (0, 1))).ravel()
    hits = np.bincount(
        where, weights=(candidates == mass[where]).astype(float), minlength=x.size
    )
    follow = (hits.reshape(x.shape) / np.maximum(n, 1))[:, :-1]
    indx = torch.from_numpy(where * p.size(-1) + candidates).to(q.device)

    def mix(base, w):
        rate = torch.from_numpy(w).to(base.device, dtype=base.dtype)
        v = base * (1.0 - rate[:, :, None])
        add = (w / np.maximum(n, 1)).ravel()[where]
        v = v.contiguous()
        v.view(-1).scatter_add_(
            0, indx, torch.from_numpy(add).to(v.device, dtype=v.dtype)
        )
        return v

    # Cada prueba de verosimilitud usa la transición anterior, nunca la pendiente.
    actual = q[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1).double().cpu().numpy()
    rate = tracker(x, depth, n, actual, follow, 0.94)
    proposal = actual + rate[:, :-1] * (follow - actual)
    weights = bayes(x, np.stack([actual, proposal], -1), [0.5, 0.5])
    return mix(q, rate * weights[:, :, 1])


class BaciyelmoRealForCausalLM(Gen27W7ForCausalLM):
    config_class = Gen27W7Config

    def __init__(self, config):
        super().__init__(config)
        for k in ("3", "4", "5", "6", "7"):
            n, m = config.ngram_sizes[k]
            for col, count, typ in (
                ("ck", n, torch.long),
                ("cb", n, torch.int32),
                ("cs", n, torch.int32),
                ("pk", m, torch.long),
                ("pa", m, torch.int32),
            ):
                self.register_buffer("ng_" + col + k, torch.empty(count, dtype=typ))
        self.ng_g1 = nn.Linear(18, 64)
        self.ng_g2 = nn.Linear(64, 6)
        self.ng_gh = nn.Linear(config.hidden_size + 11, 6, bias=False)
        select(self, "blocks")
        v = config.vocab_size
        self.register_buffer(
            "br_index", torch.empty(config.br_records, dtype=torch.int64)
        )
        self.register_buffer(
            "br_edges", torch.empty(config.br_edges, dtype=torch.int64)
        )
        self.register_buffer(
            "br_bpe", torch.empty((v, (v + 7) // 8), dtype=torch.uint8)
        )
        self.register_buffer("br_flags", torch.empty((3, v), dtype=torch.uint8))
        self._readonly = None

    def get_input_embeddings(self):
        return self.tokens

    def get_output_embeddings(self):
        return self.head

    def tables(self):
        return {k: x for k, x in self.state_dict().items() if k.startswith("ng_")}

    def memory(self):
        # Solo se cachean copias de constantes del checkpoint. Nada del texto.
        if self._readonly is None or self._readonly[1][0].device != self.br_bpe.device:
            raw = np.unpackbits(
                self.br_bpe.cpu().numpy(), axis=1, count=self.config.vocab_size
            ).view(np.bool_)
            safe = torch.from_numpy(raw).to(self.br_bpe.device)
            apo, letters, more = self.br_flags.cpu().numpy().astype(bool)
            lex = Continuations.__new__(Continuations)
            lex.letters, lex.more = letters, more
            lex.edges = self.br_edges.cpu().numpy()
            table = self.br_index.cpu().numpy().view(np.uint64)
            self._readonly = (table, (safe, apo, lex))
        return self._readonly

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        if (
            input_ids is None
            or not 1 <= input_ids.size(1) <= self.config.max_position_embeddings
        ):
            raise ValueError("Se necesita una ventana de entrada válida")
        if (
            attention_mask is not None
            and (attention_mask[:, 1:] > attention_mask[:, :-1]).any()
        ):
            raise ValueError("Para el examen usa batch 1 sin relleno izquierdo")
        lp, state, mix = super().forward(input_ids, details=True)
        tab = self.tables()
        coeff, terms = ng_gate(tab, input_ids, lp, state, mix)

        probs = real_probs(ng_full(tab, lp, coeff, terms), input_ids, *self.memory())
        logits = probs.clamp_min(1e-30).log()
        logits = logits - logits.logsumexp(-1, keepdim=True)
        loss = None
        if labels is not None:
            loss = F.nll_loss(
                logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1)
            )
        return CausalLMOutput(logits=logits, loss=loss)


# NOTICE del componente externo de n-gramas. La adaptación de Astra usa
# la red de la PR 255 y añade memoria de frases y protección bayesiana.
# moe128-memoria: moe128-sobre-alberti-v4 con una memoria de conteos de n-gramas de las filas de entreno
# Copyright 2026 pablosanchezcontento-afk (Parámetro Minigolfo)
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use these files except in
# compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and limitations under the License.
#
# Esta obra deriva de software y pesos de terceros, también bajo Apache License 2.0:
#
# 1. moe128-sobre-alberti-v4, de Neorichi (PR #212 de cervanteslabs/parametro-golfo).
#    Código: https://github.com/Neorichi/parametro-golfo/commit/f8849b3991448825bb8951c474d7c38f4d86c2a2
#    Pesos: https://huggingface.co/neorichi/minigolfo-moe128-sobre-alberti-v4-s101 (revisión fdbdf506f8ce4bd636b2504227a42da4a38c6007)
# 2. alberti-v4 (Generación del 27, Wave 7), de Iznardo (PR #193), en la que se basa moe128.
#    https://github.com/Iznardo/parametro-golfo, commit f2c477a5346bbe77d010d7d870e1c80c0052278c
#
# Qué se ha cambiado:
# - Los pesos de la red de moe128 son los originales, sin tocar, en los cinco cortes.
# - modeling_w7ng.py = modeling_w7.py de moe128, byte a byte (SHA-256 0139150C9588…), seguido de ng_addon_w7.py, que es
#   código nuevo: la memoria de conteos y su compuerta.
# - model.safetensors de cada corte = tensores originales de moe128 + tablas de conteo (buffers ng_*) + compuerta
#   (ng_g1, ng_g2, ng_gh).

# Licencia del código de Alberti v4
#
#                                  Apache License
#                            Version 2.0, January 2004
#                         http://www.apache.org/licenses/
#
#    TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION
#
#    1. Definitions.
#
#       "License" shall mean the terms and conditions for use, reproduction,
#       and distribution as defined by Sections 1 through 9 of this document.
#
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
#
#       "Legal Entity" shall mean the union of the acting entity and all
#       other entities that control, are controlled by, or are under common
#       control with that entity. For the purposes of this definition,
#       "control" means (i) the power, direct or indirect, to cause the
#       direction or management of such entity, whether by contract or
#       otherwise, or (ii) ownership of fifty percent (50%) or more of the
#       outstanding shares, or (iii) beneficial ownership of such entity.
#
#       "You" (or "Your") shall mean an individual or Legal Entity
#       exercising permissions granted by this License.
#
#       "Source" form shall mean the preferred form for making modifications,
#       including but not limited to software source code, documentation
#       source, and configuration files.
#
#       "Object" form shall mean any form resulting from mechanical
#       transformation or translation of a Source form, including but
#       not limited to compiled object code, generated documentation,
#       and conversions to other media types.
#
#       "Work" shall mean the work of authorship, whether in Source or
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       (an example is provided in the Appendix below).
#
#       "Derivative Works" shall mean any work, whether in Source or Object
#       form, that is based on (or derived from) the Work and for which the
#       editorial revisions, annotations, elaborations, or other modifications
#       represent, as a whole, an original work of authorship. For the purposes
#       of this License, Derivative Works shall not include works that remain
#       separable from, or merely link (or bind by name) to the interfaces of,
#       the Work and Derivative Works thereof.
#
#       "Contribution" shall mean any work of authorship, including
#       the original version of the Work and any modifications or additions
#       to that Work or Derivative Works thereof, that is intentionally
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       or by an individual or Legal Entity authorized to submit on behalf of
#       the copyright owner. For the purposes of this definition, "submitted"
#       means any form of electronic, verbal, or written communication sent
#       to the Licensor or its representatives, including but not limited to
#       communication on electronic mailing lists, source code control systems,
#       and issue tracking systems that are managed by, or on behalf of, the
#       Licensor for the purpose of discussing and improving the Work, but
#       excluding communication that is conspicuously marked or otherwise
#       designated in writing by the copyright owner as "Not a Contribution."
#
#       "Contributor" shall mean Licensor and any individual or Legal Entity
#       on behalf of whom a Contribution has been received by Licensor and
#       subsequently incorporated within the Work.
#
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#       Work and such Derivative Works in Source or Object form.
#
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       (except as stated in this section) patent license to make, have made,
#       use, offer to sell, sell, import, and otherwise transfer the Work,
#       where such license applies only to those patent claims licensable
#       by such Contributor that are necessarily infringed by their
#       Contribution(s) alone or by combination of their Contribution(s)
#       with the Work to which such Contribution(s) was submitted. If You
#       institute patent litigation against any entity (including a
#       cross-claim or counterclaim in a lawsuit) alleging that the Work
#       or a Contribution incorporated within the Work constitutes direct
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#       as of the date such litigation is filed.
#
#    4. Redistribution. You may reproduce and distribute copies of the
#       Work or Derivative Works thereof in any medium, with or without
#       modifications, and in Source or Object form, provided that You
#       meet the following conditions:
#
#       (a) You must give any other recipients of the Work or
#           Derivative Works a copy of this License; and
#
#       (b) You must cause any modified files to carry prominent notices
#           stating that You changed the files; and
#
#       (c) You must retain, in the Source form of any Derivative Works
#           that You distribute, all copyright, patent, trademark, and
#           attribution notices from the Source form of the Work,
#           excluding those notices that do not pertain to any part of
#           the Derivative Works; and
#
#       (d) If the Work includes a "NOTICE" text file as part of its
#           distribution, then any Derivative Works that You distribute must
#           include a readable copy of the attribution notices contained
#           within such NOTICE file, excluding those notices that do not
#           pertain to any part of the Derivative Works, in at least one
#           of the following places: within a NOTICE text file distributed
#           as part of the Derivative Works; within the Source form or
#           documentation, if provided along with the Derivative Works; or,
#           within a display generated by the Derivative Works, if and
#           wherever such third-party notices normally appear. The contents
#           of the NOTICE file are for informational purposes only and
#           do not modify the License. You may add Your own attribution
#           notices within Derivative Works that You distribute, alongside
#           or as an addendum to the NOTICE text from the Work, provided
#           that such additional attribution notices cannot be construed
#           as modifying the License.
#
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       for use, reproduction, or distribution of Your modifications, or
#       for any such Derivative Works as a whole, provided Your use,
#       reproduction, and distribution of the Work otherwise complies with
#       the conditions stated in this License.
#
#    5. Submission of Contributions. Unless You explicitly state otherwise,
#       any Contribution intentionally submitted for inclusion in the Work
#       by You to the Licensor shall be under the terms and conditions of
#       this License, without any additional terms or conditions.
#       Notwithstanding the above, nothing herein shall supersede or modify
#       the terms of any separate license agreement you may have executed
#       with Licensor regarding such Contributions.
#
#    6. Trademarks. This License does not grant permission to use the trade
#       names, trademarks, service marks, or product names of the Licensor,
#       except as required for reasonable and customary use in describing the
#       origin of the Work and reproducing the content of the NOTICE file.
#
#    7. Disclaimer of Warranty. Unless required by applicable law or
#       agreed to in writing, Licensor provides the Work (and each
#       Contributor provides its Contributions) on an "AS IS" BASIS,
#       WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
#       implied, including, without limitation, any warranties or conditions
#       of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
#       PARTICULAR PURPOSE. You are solely responsible for determining the
#       appropriateness of using or redistributing the Work and assume any
#       risks associated with Your exercise of permissions under this License.
#
#    8. Limitation of Liability. In no event and under no legal theory,
#       whether in tort (including negligence), contract, or otherwise,
#       unless required by applicable law (such as deliberate and grossly
#       negligent acts) or agreed to in writing, shall any Contributor be
#       liable to You for damages, including any direct, indirect, special,
#       incidental, or consequential damages of any character arising as a
#       result of this License or out of the use or inability to use the
#       Work (including but not limited to damages for loss of goodwill,
#       work stoppage, computer failure or malfunction, or any and all
#       other commercial damages or losses), even if such Contributor
#       has been advised of the possibility of such damages.
#
#    9. Accepting Warranty or Additional Liability. While redistributing
#       the Work or Derivative Works thereof, You may choose to offer,
#       and charge a fee for, acceptance of support, warranty, indemnity,
#       or other liability obligations and/or rights consistent with this
#       License. However, in accepting such obligations, You may act only
#       on Your own behalf and on Your sole responsibility, not on behalf
#       of any other Contributor, and only if You agree to indemnify,
#       defend, and hold each Contributor harmless for any liability
#       incurred by, or claims asserted against, such Contributor by reason
#       of your accepting any such warranty or additional liability.
#
#    END OF TERMS AND CONDITIONS
#
#    APPENDIX: How to apply the Apache License to your work.
#
#       To apply the Apache License to your work, attach the following
#       boilerplate notice, with the fields enclosed by brackets "[]"
#       replaced with your own identifying information. (Don't include
#       the brackets!)  The text should be enclosed in the appropriate
#       comment syntax for the file format. We also recommend that a
#       file or class name and description of purpose be included on the
#       same "printed page" as the copyright notice for easier
#       identification within third-party archives.
#
#    Copyright [yyyy] [name of copyright owner]
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
