"""Mega-Fusion NS5, one self-contained causal LM for Parámetro Minigolfo.

The frozen W7 network and its state-aware count gate use the weights of #255.
The new residual gate reads token memories, compresses past retrieval evidence
with DPCNet and routes two latent subspaces. Only this gate is fitted. The
window-local posterior has no state shared across requests or documents.
Fixed lexical and phrase evidence comes from Baciyelmo v2 (#264, #265).
Adapted from #193, #211, #246, #248, #251, #253 and #255. See NOTICE.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

_NG_P = 0x9E3779B97F4A7C15 - (1 << 64)
_NG_LOW = (1 << 14) - 1
_NG_M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_NG_M2 = 0x94D049BB133111EB - (1 << 64)
_NG_SIGN = -(1 << 63)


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


class MegaFusionConfig(PretrainedConfig):
    model_type = "megafusion_ns5"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 512,
        num_hidden_layers: int = 18,
        attn_dim: int = 384,
        head_dim: int = 64,
        num_kv_heads: int = 2,
        # MoE
        moe_experts: int = 128,
        moe_topk: int = 6,
        moe_expert_dim: int = 160,
        moe_shared_dim: int = 576,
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
        value_embeds: int = 2,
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
        morph_vocab_size: int = 20334,
        morph_nnz: int = 249261,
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
        ngram_cmin: int = 3,
        ngram_cmax: int = 7,
        ngram_sizes: dict | None = None,
        ngram_gate_hidden: int = 64,
        ngram_gate_state: bool = True,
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
        if (ngram_cmin, ngram_cmax, ngram_gate_hidden, ngram_gate_state) != (3, 7, 64, True):
            raise ValueError("Mega-Fusion requires the state-aware NS5 gate for orders 3..7")
        if not intra_doc_mask or not (1 <= moe_topk <= moe_experts):
            raise ValueError("Invalid attention mask or expert configuration")
        self.ngram_cmin = ngram_cmin
        self.ngram_cmax = ngram_cmax
        self.ngram_gate_hidden = ngram_gate_hidden
        self.ngram_gate_state = ngram_gate_state
        self.ngram_sizes = ngram_sizes or {str(o): [0, 0] for o in range(3, 8)}


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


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


def _eval_experts(
    x: torch.Tensor,
    flat_idx: torch.Tensor,
    loads: torch.Tensor,
    top_w: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    spline: torch.Tensor,
) -> torch.Tensor:
    """Run FP32 GEMMs on fixed-size groups of assignments to the same expert.

    Gathering a whole pair of expert matrices per assignment costs 31.5 GB
    for just one layer at B=8, T=1000, K=6, D=512, H=160. The group size
    and the reduction over K are fixed independently of adjacent tokens,
    batch composition and expert load.
    """
    rows = 64
    counts = loads.long()
    groups = (counts + rows - 1) // rows
    if x.is_cuda:
        # A fixed number of blocks prevents a change in the future tokens
        # from changing the cuBLAS kernel. No host sync to read group sizes.
        n_groups = (flat_idx.numel() + len(loads) * (rows - 1)) // rows
        blocks = torch.arange(n_groups, device=x.device)
        experts = torch.searchsorted(groups.cumsum(0), blocks, right=True).clamp_max(len(loads) - 1)
    else:
        experts = torch.arange(len(loads), device=x.device).repeat_interleave(groups)
    padding = groups * rows - counts
    offset = padding.cumsum(0) - padding
    order = flat_idx.argsort(stable=True)
    packed_pos = torch.arange(order.numel(), device=x.device) + offset[flat_idx[order]]
    # Invert the permutation once. Each token/bank keeps its own K weights.
    dest = torch.empty_like(order).scatter_(0, order, packed_pos)
    inputs = x.float().new_zeros(experts.numel() * rows, x.size(-1))
    inputs.index_copy_(0, dest, x.float().repeat_interleave(top_w.size(1), dim=0))
    mid = torch.bmm(inputs.view(-1, rows, x.size(-1)), up.index_select(0, experts).float().mT)
    mid = apply_spline_kan7(mid, spline)
    out = torch.bmm(mid, down.index_select(0, experts).float().mT)
    out = out.flatten(0, 1).index_select(0, dest).view(*top_w.shape, x.size(-1))
    return (out * top_w.float().unsqueeze(-1)).sum(1).to(x.dtype)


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
    context-dot gate, causal conv k=4, frozen in this model).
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
    ) -> torch.Tensor:
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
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
                sgn = 1.0 - 2.0 * (((hv * 2654435761 + 17 * (idx_t + 1)) >> 16) & 1).to(e.dtype)
                e = e * sgn.unsqueeze(-1)
            parts.append(e)
        cat = torch.cat(parts, dim=-1)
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

    def __init__(self, d: int, delta_dim: int = 128, heads: int = 2, write_gate: bool = True):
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

        temps = (1.5 / math.sqrt(self.hd)) * torch.exp(self.log_temp.float().clamp(-2.0, 2.0))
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
        null_col = torch.zeros((b, self.heads, t, 1), device=h.device, dtype=torch.float32)
        attn = torch.cat((scores, null_col), dim=-1).softmax(dim=-1)[..., :-1]
        ret = (attn.to(err_h.dtype) @ err_h).transpose(1, 2).reshape(b, t, self.heads * self.hd)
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


class MegaFusionBlock(nn.Module):
    def __init__(self, c: MegaFusionConfig, layer_idx: int):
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
        self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated_attn else None
        if self.use_vres:
            self.v_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15))

        # Optional symmetric Value Embedding gate
        self.has_ve = c.value_embeds > 0 and (
            layer_idx < c.value_embeds or layer_idx >= c.num_hidden_layers - c.value_embeds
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

        attn_logits = (q.float() @ k_full.float().mT) * (1.0 / math.sqrt(self.head_dim))
        attn_logits = attn_logits.masked_fill(~attn_mask, float("-inf"))
        a = (attn_logits.softmax(dim=-1) @ v_full.float()).to(q.dtype)

        u = F.normalize(v_full.float(), dim=-1, eps=1e-6).to(a.dtype)
        if self.xsa_alpha is not None:
            alp = self.xsa_alpha.float().clamp(0.0, 1.5).to(a.dtype)
            a = a - alp * (a * u).sum(-1, keepdim=True) * u
        else:
            a = a - (a * u).sum(-1, keepdim=True) * u

        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., : self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2.0 * gate.sigmoid()).unsqueeze(-1)
        return self.proj(a.reshape(b, t, self.attn_dim)), v0_out

    def _route_moe(self, z: torch.Tensor):
        x = z.flatten(0, 1)
        scores = F.linear(x.float(), self.router.weight.float())
        chosen = (scores + self.router_bias.float()).topk(self.moe_topk, dim=-1).indices
        weights = scores.gather(-1, chosen).sigmoid()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        indices = chosen.flatten()
        loads = indices.new_zeros(self.moe_experts)
        loads.scatter_add_(0, indices, torch.ones_like(indices))
        return _eval_experts(
            x, indices, loads, weights, self.w_up, self.w_down, self.moe_spline_coeff
        ).view_as(z)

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
    ):
        x = x + self.mix.to(x.dtype) * start
        z = rms_norm(x)
        z = self.canon_a(z, doc_id)
        a_out, v0_out = self._attention(z, cos, sin, v0, ve_vec, attn_mask)
        x = x + a_out

        zn = rms_norm(x)
        zn = self.canon_c(zn, doc_id)
        sh_out = self.shared_ffn(zn) * (2.0 * torch.sigmoid(self.shared_gate(zn)))
        return x + sh_out + self._route_moe(zn), v0_out


def _build_log_dist_buckets(max_len: int, num_buckets: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.long)
    dist = (pos[:, None] - pos[None, :]).clamp_min(0)
    exact = min(8, num_buckets)
    if num_buckets <= exact:
        return dist.clamp(max=num_buckets - 1)
    log_buckets = num_buckets - exact
    max_d = max(exact + 1, max_len - 1)
    ratio = torch.log(dist.clamp_min(exact).float() / float(exact)) / math.log(float(max_d) / float(exact))
    bucket_far = exact + (ratio * (log_buckets - 1)).long()
    return torch.where(dist < exact, dist, bucket_far.clamp(max=num_buckets - 1))


class DPCNetLiteMixer(nn.Module):
    """EOS-isolated chunked DeltaProduct-R2 + AxisWrite mixer (PR #88/#100, compiled-safe).

    Strictly resets Conv4, rank-2 DeltaProduct recurrent state, and AxisWrite EMA at
    every `<eos>` document boundary (`doc_id`), ensuring 0.0 cross-doc & future leakage
    and full compatibility with `torch.compile`, `FlopCounterMode`, and FP32 eval.
    """

    def __init__(
        self,
        d: int,
        heads: int = 6,
        head_dim: int = 64,
        axis_dim: int = 128,
        axis_rank: int = 24,
        chunk_size: int = 32,
    ):
        super().__init__()
        assert heads * head_dim + axis_dim == d
        self.d = d
        self.heads = heads
        self.head_dim = head_dim
        self.delta_dim = heads * head_dim
        self.axis_dim = axis_dim
        self.chunk_size = chunk_size

        # DeltaProduct R2 projections: q, k1, v1, k2, v2 (5 * delta_dim)
        self.qkv_proj = nn.Linear(d, 5 * self.delta_dim, bias=False)
        self.conv_qkv = CausalCanonConv(5 * self.delta_dim, k=4)
        self.gate_proj = nn.Linear(d, 3 * heads, bias=True)
        # AxisWrite low-rank diagonal gated recurrence
        self.axis_down = nn.Linear(d, axis_rank, bias=False)
        self.axis_up = nn.Linear(axis_rank, 2 * axis_dim, bias=True)
        self.head_norm = nn.Parameter(torch.ones(head_dim))
        self.o_proj = nn.Linear(d, d, bias=False)
        self._init_dpc_params()

    def _init_dpc_params(self):
        # Log-spaced decay half-lives between 98 and 2 tokens for DeltaProduct heads
        half_lives = torch.exp(torch.linspace(math.log(98.0), math.log(2.0), self.heads))
        decays = torch.pow(0.5, 1.0 / half_lives).clamp(0.05, 0.995)
        a_bias = torch.log(decays / (1.0 - decays))
        nn.init.zeros_(self.gate_proj.weight)
        with torch.no_grad():
            self.gate_proj.bias[: self.heads].copy_(a_bias)
            self.gate_proj.bias[self.heads :].fill_(-1.0)
        nn.init.zeros_(self.axis_up.bias)
        with torch.no_grad():
            # First axis_dim are forget logits; slow/fast split
            self.axis_up.bias[: self.axis_dim].fill_(1.5)

    def _delta_r2_chunked(
        self,
        q: torch.Tensor,
        k1: torch.Tensor,
        v1: torch.Tensor,
        k2: torch.Tensor,
        v2: torch.Tensor,
        a: torch.Tensor,
        b1: torch.Tensor,
        b2: torch.Tensor,
        doc_id: torch.Tensor,
    ) -> torch.Tensor:
        """Exact EOS-isolated chunked WY rank-2 DeltaProduct recurrence (FP32 state, compile-safe).

        Computes all intra-chunk Householder/WY solves in parallel (`M = 2*C` block-triangular
        systems, block-diagonal across `<eos>` document boundaries) and loops only over
        `ceil(T / C)` chunks (`63` steps at `T=1000, C=16` instead of `1000`).
        """
        bsz, seqlen, h, dh = q.shape
        c_sz = max(2, int(self.chunk_size))
        m_sub = 2 * c_sz
        pad = (c_sz - (seqlen % c_sz)) % c_sz
        t_pad = seqlen + pad
        n_chunks = t_pad // c_sz

        qf, k1f, v1f, k2f, v2f = q.float(), k1.float(), v1.float(), k2.float(), v2.float()
        af, b1f, b2f = a.float(), b1.float(), b2.float()
        if pad > 0:
            qf = F.pad(qf, (0, 0, 0, 0, 0, pad))
            k1f = F.pad(k1f, (0, 0, 0, 0, 0, pad))
            v1f = F.pad(v1f, (0, 0, 0, 0, 0, pad))
            k2f = F.pad(k2f, (0, 0, 0, 0, 0, pad))
            v2f = F.pad(v2f, (0, 0, 0, 0, 0, pad))
            af = F.pad(af, (0, 0, 0, pad), value=0.5)
            b1f = F.pad(b1f, (0, 0, 0, pad), value=0.0)
            b2f = F.pad(b2f, (0, 0, 0, pad), value=0.0)
            doc_p = F.pad(doc_id, (0, pad), value=-999)
        else:
            doc_p = doc_id

        # Reshape into [B, N_c, C, ...] and interleave rank-1/rank-2 sub-steps -> [B, N_c, H, M, Dh]
        q_c = qf.view(bsz, n_chunks, c_sz, h, dh).transpose(2, 3)  # [B, N_c, H, C, Dh]
        k_c = torch.stack((k1f, k2f), dim=2).view(bsz, n_chunks, m_sub, h, dh).transpose(2, 3)
        v_c = torch.stack((v1f, v2f), dim=2).view(bsz, n_chunks, m_sub, h, dh).transpose(2, 3)
        beta_c = (
            torch.stack((b1f, b2f), dim=2).view(bsz, n_chunks, m_sub, h).transpose(2, 3)
        )  # [B, N_c, H, M]

        log_a = af.clamp(1e-4, 1.0).log()
        g_step = (
            torch.stack((log_a, torch.zeros_like(log_a)), dim=2).view(bsz, n_chunks, m_sub, h).transpose(2, 3)
        )

        doc_c = doc_p.view(bsz, n_chunks, c_sz)
        doc_u = doc_c.repeat_interleave(2, dim=-1)  # [B, N_c, M]
        prev_end_doc = F.pad(doc_c[:, :-1, -1], (1, 0), value=-1)  # [B, N_c]

        tril_m = torch.ones((m_sub, m_sub), device=q.device, dtype=torch.bool).tril()
        same_doc = (doc_u[..., :, None] == doc_u[..., None, :]).unsqueeze(2)  # [B, N_c, 1, M, M]
        # Exact document-local cumsum so prior documents never enter later documents' FP32 sum (0.0 EOS leak!)
        g_cum = torch.matmul((tril_m & same_doc).float(), g_step.unsqueeze(-1)).squeeze(-1)  # [B, N_c, H, M]
        diff_g = (g_cum[..., :, None] - g_cum[..., None, :]).clamp(max=0.0)
        d_intra = torch.where(tril_m & same_doc, diff_g.exp(), torch.zeros_like(diff_g))
        d_strict = d_intra.tril(diagonal=-1)

        same_prev = (doc_u == prev_end_doc.unsqueeze(-1)).unsqueeze(2)  # [B, N_c, 1, M]
        d_from_start = torch.where(same_prev, g_cum.exp(), torch.zeros_like(g_cum))

        same_end = (doc_u == doc_u[..., -1:]).unsqueeze(2)
        d_to_end = torch.where(
            same_end, (g_cum[..., -1:] - g_cum).clamp(max=0.0).exp(), torch.zeros_like(g_cum)
        )

        same_whole = (doc_u[..., -1] == prev_end_doc).unsqueeze(2)  # [B, N_c, 1]
        d_carry = torch.where(
            same_whole, g_cum[..., -1].exp(), torch.zeros_like(g_cum[..., -1])
        )  # [B, N_c, H]

        # Parallel chunked WY solve: A * [U_raw, W_raw] = [beta * V, beta * d_from_start * K]
        kk = torch.matmul(k_c, k_c.mT)  # [B, N_c, H, M, M]
        eye_m = torch.eye(m_sub, device=q.device, dtype=torch.float32)
        a_mat = eye_m + (beta_c.unsqueeze(-1) * d_strict) * kk
        rhs_uv = torch.cat(
            (beta_c.unsqueeze(-1) * v_c, (beta_c * d_from_start).unsqueeze(-1) * k_c),
            dim=-1,
        )  # [B, N_c, H, M, 2*Dh]
        sol = torch.linalg.solve_triangular(a_mat, rhs_uv, upper=False, unitriangular=True)
        u_raw, w_raw = sol.split(dh, dim=-1)  # each [B, N_c, H, M, Dh]

        # Precompute read/write projections in parallel outside the chunk loop
        qk_d = d_intra[:, :, :, 1::2, :] * torch.matmul(q_c, k_c.mT)  # [B, N_c, H, C, M]
        q_start = d_from_start[:, :, :, 1::2].unsqueeze(-1) * q_c  # [B, N_c, H, C, Dh]
        k_end_t = (d_to_end.unsqueeze(-1) * k_c).mT  # [B, N_c, H, Dh, M]

        state = qf.new_zeros((bsz, h, dh, dh))
        y_chunks: list[torch.Tensor] = []
        for ci in range(n_chunks):
            e_c = u_raw[:, ci] - torch.matmul(w_raw[:, ci], state)  # [B, H, M, Dh]
            y_c = torch.matmul(q_start[:, ci], state) + torch.matmul(qk_d[:, ci], e_c)  # [B, H, C, Dh]
            y_chunks.append(y_c.transpose(1, 2))  # [B, C, H, Dh]
            state = d_carry[:, ci, :, None, None] * state + torch.matmul(k_end_t[:, ci], e_c)

        out = torch.cat(y_chunks, dim=1)
        return out[:, :seqlen] if pad > 0 else out

    def _axis_write_eos(self, f_gate: torch.Tensor, val: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        """Exact EOS-isolated chunked Hillis-Steele parallel affine scan for AxisWrite."""
        bsz, seqlen, ad = val.shape
        c_sz = 32
        pad = (c_sz - (seqlen % c_sz)) % c_sz
        t_pad = seqlen + pad
        n_chunks = t_pad // c_sz

        prev_doc_all = F.pad(doc_id[:, :-1], (1, 0), value=-1)
        same_all = (doc_id == prev_doc_all).float().unsqueeze(-1)
        f_eff = f_gate.float() * same_all
        u_eff = (1.0 - f_eff.abs()) * val.float()

        if pad > 0:
            f_eff = F.pad(f_eff, (0, 0, 0, pad), value=0.0)
            u_eff = F.pad(u_eff, (0, 0, 0, pad), value=0.0)

        a_cur = f_eff.view(bsz, n_chunks, c_sz, ad)
        b_cur = u_eff.view(bsz, n_chunks, c_sz, ad)

        stride = 1
        while stride < c_sz:
            a_prev = a_cur[:, :, :-stride]
            b_prev = b_cur[:, :, :-stride]
            a_hi = a_cur[:, :, stride:]
            b_hi = b_cur[:, :, stride:]
            b_cur = torch.cat((b_cur[:, :, :stride], a_hi * b_prev + b_hi), dim=2)
            a_cur = torch.cat((a_cur[:, :, :stride], a_hi * a_prev), dim=2)
            stride *= 2

        state = u_eff.new_zeros((bsz, ad))
        y_chunks: list[torch.Tensor] = []
        for ci in range(n_chunks):
            y_c = a_cur[:, ci] * state.unsqueeze(1) + b_cur[:, ci]
            y_chunks.append(y_c)
            state = y_c[:, -1]

        out = torch.cat(y_chunks, dim=1)
        return out[:, :seqlen] if pad > 0 else out

    def forward(self, z: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        b, t, _ = z.shape
        raw = self.conv_qkv(self.qkv_proj(z), doc_id)
        q, k1, v1, k2, v2 = raw.split(self.delta_dim, dim=-1)
        q = F.normalize(F.silu(q).view(b, t, self.heads, self.head_dim).float(), dim=-1, eps=1e-6)
        k1 = F.normalize(F.silu(k1).view(b, t, self.heads, self.head_dim).float(), dim=-1, eps=1e-6)
        k2 = F.normalize(F.silu(k2).view(b, t, self.heads, self.head_dim).float(), dim=-1, eps=1e-6)
        v1 = torch.tanh(v1.view(b, t, self.heads, self.head_dim).float())
        v2 = torch.tanh(v2.view(b, t, self.heads, self.head_dim).float())

        gates = self.gate_proj(z).float()
        a_log, b1_log, b2_log = gates.split(self.heads, dim=-1)
        a = torch.sigmoid(a_log).clamp(0.01, 0.995)
        b1 = torch.sigmoid(b1_log)
        b2 = torch.sigmoid(b2_log)

        delta_y = self._delta_r2_chunked(q, k1, v1, k2, v2, a, b1, b2, doc_id)
        delta_y = rms_norm(delta_y) * self.head_norm.float()
        delta_y = delta_y.reshape(b, t, self.delta_dim)

        ax_raw = self.axis_up(self.axis_down(z)).float()
        f_raw, v_raw = ax_raw.split(self.axis_dim, dim=-1)
        f_gate = 1.0 - 2.0 * torch.sigmoid(f_raw)
        axis_y = self._axis_write_eos(f_gate, torch.tanh(v_raw), doc_id)

        merged = torch.cat((delta_y, axis_y), dim=-1).to(z.dtype)
        return self.o_proj(merged)


def _ng_shr(x: torch.Tensor, k: int) -> torch.Tensor:
    return (x >> k) & ((1 << (64 - k)) - 1)


def _ng_mix64(h: torch.Tensor) -> torch.Tensor:
    h = h ^ _ng_shr(h, 30)
    h = h * _NG_M1
    h = h ^ _ng_shr(h, 27)
    h = h * _NG_M2
    return h ^ _ng_shr(h, 31)


def _ng_hash_ctx(ids: torch.Tensor, order: int) -> torch.Tensor:
    """Compute exact 64-bit context hash (low 14 bits zeroed, sign-bit flipped for signed int64 order)."""
    x = ids.to(torch.int64) + 1
    t = x.size(1)
    xp = F.pad(x, (order - 1, 0), value=0)
    h = torch.full_like(x, order)
    for k in range(order):
        h = h * _NG_P + xp[:, k : k + t]
    return (_ng_mix64(h) & (~_NG_LOW)) ^ _NG_SIGN


def _ng_find(keys: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if keys.numel() == 0:
        z = torch.zeros_like(q, dtype=torch.long)
        return z, torch.zeros_like(q, dtype=torch.bool)
    i = torch.searchsorted(keys, q)
    ic = i.clamp(max=keys.numel() - 1)
    return ic, (i < keys.numel()) & (keys[ic] == q)


class MoMEValueReader(nn.Module):
    """One shared slot plus two of four routed value slots per token (#227)."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.memory = nn.Parameter(torch.empty(vocab_size, 5, 8))
        nn.init.normal_(self.memory, std=0.05)
        self.router = nn.Linear(32, 4)
        self.value_gate = nn.Linear(32, 1, bias=False)
        self.proj = nn.Linear(8, 32, bias=False)

    def forward(self, h: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        score, slot = self.router(h).float().sigmoid().topk(2, dim=-1)
        weight = score / score.sum(-1, keepdim=True).clamp_min(1e-8)
        chosen = F.embedding(ids[..., None] * 5 + slot, self.memory.flatten(0, 1))
        value = self.memory[ids, 4] + (chosen * weight.unsqueeze(-1)).sum(-2)
        return self.proj(value) * (2 * self.value_gate(h).sigmoid())


class DualLatentExperts(nn.Module):
    """Two interleaved latent banks with double RMSNorm and bounded radial gain.

    This adapts the stable subspaces of #236 to the memory gate. Each bank
    routes two of four experts. The routing decision depends only on the token.
    """

    def __init__(self):
        super().__init__()
        self.router = nn.Linear(32, 8, bias=False)
        self.down = nn.ModuleList(nn.Linear(16, 8, bias=False) for _ in range(2))
        self.up = nn.ModuleList(nn.Linear(8, 16, bias=False) for _ in range(2))
        self.w_in = nn.Parameter(torch.empty(8, 16, 8))
        self.w_out = nn.Parameter(torch.empty(8, 8, 16))
        nn.init.normal_(self.w_in, std=0.22)
        nn.init.normal_(self.w_out, std=0.15)
        self.spline = _init_spline7(16)
        self.rad_b = nn.Parameter(torch.zeros(2, 1))
        self.rad_t = nn.Parameter(torch.zeros(2, 1))
        self.rad_center = nn.Parameter(torch.full((2, 1), -1.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = self.router(x).float().unflatten(-1, (2, 4)).sigmoid()
        eligible = scores >= 1e-6
        blocked = ~eligible & (eligible.sum(-1, keepdim=True) >= 2)
        slots = scores.masked_fill(blocked, -torch.inf).topk(2, dim=-1).indices
        weights = scores.gather(-1, slots)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        idx = slots + torch.arange(2, device=x.device)[:, None] * 4
        low = torch.stack([proj(x[..., i::2]) for i, proj in enumerate(self.down)], dim=-2)
        latent = rms_norm(low).unsqueeze(-2).unsqueeze(-1)
        mid = (self.w_in[idx] @ latent).squeeze(-1)
        hidden = apply_spline_kan7(mid, self.spline)
        output = (self.w_out[idx] @ hidden.unsqueeze(-1)).squeeze(-1)
        mixed = (output * weights[..., None]).sum(-2)
        log_radius = 0.5 * (mixed.square().mean(-1, keepdim=True) + 1e-6).log()
        z = (log_radius - self.rad_center) / torch.exp2(self.rad_t.tanh())
        gain = 1.0 + 0.5 * self.rad_b.tanh() * z.tanh()
        norm = rms_norm(mixed) * gain
        return torch.stack([proj(norm[..., i, :]) for i, proj in enumerate(self.up)], -1).flatten(-2)


class MemoryConfidence(nn.Module):
    """Bounded correction of the five count masses, initialized to identity."""

    def __init__(self, vocab_size: int, eos: int = 1):
        super().__init__()
        self.eos = eos
        self.project = nn.Linear(41, 32)
        self.mome = MoMEValueReader(vocab_size)
        self.dpc = DPCNetLiteMixer(d=32, heads=2, head_dim=8, axis_dim=16, axis_rank=4, chunk_size=16)
        self.latent = DualLatentExperts()
        self.readout = nn.Linear(32, 5)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, ids: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        doc = (ids == self.eos).cumsum(-1)
        h = self.project(features)
        h = h + self.mome(rms_norm(h), ids)
        h = h + self.dpc(rms_norm(h), doc)
        h = h + self.latent(rms_norm(h))
        return math.log(4.0) * self.readout(rms_norm(h)).tanh()


def _base_mass(base, retained):
    """Singleton continuations fall back to the network as in #246."""
    return base[..., :1] + (base[..., 1:] * (1.0 - retained)).sum(-1, keepdim=True)


def corrected_mass(base, retained, log_factor):
    """Normalize network and count coefficients without allocating a dense vocabulary."""
    network = _base_mass(base, retained)
    counts = base[..., 1:] * log_factor.exp()
    norm = (network + (retained * counts).sum(-1, keepdim=True)).clamp_min(1e-30)
    return network / norm, counts / norm


def prefix_weights(ids, net_seen, q_seen, base, retained, log_factor, *, eos=1, bos=0):
    """Bayesian weighting of six fixed confidence levels (#253) and one adaptive level.

    net_seen[b,t] and q_seen[b,t] refer to the network and count probabilities
    of ids[b,t+1] at step t. Only their prefix through t-1 can affect step t.
    The half-prior on unmodified odds preserves a strong reference distribution.
    """
    base = base.double()
    retained = retained.double()
    fixed = base.new_tensor([0, 1, 2, 4, 8, 16]).reshape(1, 1, 6, 1).expand(*base.shape[:2], 6, 5)
    factors = torch.cat((fixed, log_factor.double().exp().unsqueeze(2)), dim=2)
    counts = base[..., None, 1:] * factors
    network = _base_mass(base, retained)
    norm = network + (counts * retained.unsqueeze(-2)).sum(-1)
    alpha = network / norm.clamp_min(1e-100)
    alpha[..., 0] = 1.0
    beta = counts / norm.clamp_min(1e-100).unsqueeze(-1)

    seen = ids[:, 1:]
    likelihood = alpha[:, :-1] * net_seen.double().unsqueeze(-1)
    likelihood = likelihood + (beta[:, :-1] * q_seen.double().unsqueeze(-2)).sum(-1)
    ll = likelihood.clamp_min(1e-100).log()
    # Subtract a common reference before accumulating. Restart at each EOS.
    rel = (ll - ll[..., 1:2]) * ((seen != bos) & (seen != eos)).unsqueeze(-1)
    history = F.pad(rel.cumsum(1), (0, 0, 1, 0))
    pos = torch.arange(ids.size(1), device=ids.device)
    reset = torch.where(ids == eos, pos, 0).cummax(dim=1).values
    history = history - history.gather(1, reset.unsqueeze(-1).expand_as(history))
    prior = base.new_tensor([0.08, 0.50, 0.08, 0.08, 0.08, 0.08, 0.10])
    weights = (history + prior.log()).softmax(-1)
    return (weights * alpha).sum(-1).float(), (weights.unsqueeze(-1) * beta).sum(-2).float()


_PHRASE_LENGTHS = (4, 5, 7, 11, 19)
_PHRASE_SHIFTS = (24, 21, 18, 16, 14)


def phrase_keys(ids):
    """Top 50 bits of the unsigned Baciyelmo v2 key, held in signed int64."""
    at = torch.arange(ids.size(1), device=ids.device)
    age = at - torch.where(ids <= 1, at, -1).cummax(1).values
    h = torch.zeros_like(ids)
    keys = torch.zeros_like(ids)
    high = 64
    # Hash backwards from the current token. Never inspect positions to its right.
    for size in range(1, min(ids.size(1), _PHRASE_LENGTHS[-1]) + 1):
        x = F.pad(ids[:, : ids.size(1) - size + 1], (size - 1, 0))
        h = h * 1_000_003 + x + 1
        if size in _PHRASE_LENGTHS:
            low = _PHRASE_SHIFTS[_PHRASE_LENGTHS.index(size)]
            field = _ng_shr(_ng_mix64(h), 64 - (high - low)) << low
            keys |= torch.where(age >= size, field, 0)
            high = low
    return keys, age


def _intervals(starts, counts):
    """Enumerate indices in disjoint output rows, including zero-length rows."""
    counts = counts.reshape(-1)
    rows = torch.arange(counts.numel(), device=counts.device).repeat_interleave(counts)
    index = (starts.reshape(-1) + counts - counts.cumsum(0))[rows]
    return rows, index + torch.arange(rows.numel(), device=rows.device)


def phrase_matches(ids, table, pivot):
    """Search the longest suffix and coalesce repeated continuations before scatter."""
    keys, age = phrase_keys(ids)
    masks = ids.new_tensor([(1 << shift) - 1 for shift in _PHRASE_SHIFTS])
    lo, hi = keys[..., None] & ~masks, keys[..., None] | masks

    def locate(values, right):
        # Unsigned sorted data has two signed sorted runs, both searched in
        # place. No per-query copy or sign flip of the four-gigabyte index.
        first = torch.searchsorted(table[:pivot], values, right=right)
        last = torch.searchsorted(table[pivot:], values, right=right)
        return torch.where(values < 0, last + pivot, first)

    starts = locate(lo, False)
    sizes = locate(hi, True) - starts
    hit = (sizes > 0) & (age[..., None] >= ids.new_tensor(_PHRASE_LENGTHS))
    depth = (hit.long() * ids.new_tensor([1, 2, 3, 4, 5])).amax(-1)
    col = (depth - 1).clamp_min(0).unsqueeze(-1)
    counts = sizes.gather(-1, col).squeeze(-1)
    # Skip ambiguous contexts entirely. Truncating a sorted list biases it.
    counts = torch.where((depth > 0) & (counts <= 128), counts, 0)
    depth = torch.where(counts > 0, depth, 0)
    rows, ix = _intervals(starts.gather(-1, col).squeeze(-1), counts)
    pairs = (rows << 14) | (table[ix] & _NG_LOW)
    pairs, freq = torch.unique(pairs, return_counts=True)
    return depth, counts, pairs >> 14, pairs & _NG_LOW, freq


def lexical_probs(probs, ids, edges, flags, bpe):
    """Apply the BPE mask and the frozen continuation dictionary of #264."""
    vocab = probs.size(-1)
    apostrophe, letters, more = flags.bool()
    safe = (ids > 1) & ~apostrophe[ids]
    allowed = torch.zeros_like(safe)
    allowed[:, 2:] = safe[:, :-2] & safe[:, 1:-1] & (ids[:, 2:] > 1)
    # Unpack only the rows for the current window, MSB first.
    bits = bpe.new_tensor([128, 64, 32, 16, 8, 4, 2, 1])
    blocked = (bpe[ids].unsqueeze(-1) & bits).flatten(2)[..., :vocab].bool()
    q = torch.where(blocked & allowed.unsqueeze(-1), probs / 256, probs)

    cur = torch.where(letters[ids], ids, 0)
    key = cur
    for _ in range(3):
        prev = F.pad(key[:, :-1], (1, 0))
        key = torch.where(more[ids], (prev << 14) + cur, cur)
    # As in the original dictionary, disable continuations after three pieces.
    key = torch.where(key < (1 << 42), key, 0).flatten()
    start = torch.searchsorted(edges, key << 14)
    end = torch.searchsorted(edges, (key + 1) << 14)
    row, index = _intervals(start, end - start)
    tokens = edges[index] & _NG_LOW
    stops = torch.zeros_like(key, dtype=torch.bool)
    stops[row[tokens == 0]] = True
    seen = stops[:, None] & ~more[None, :]
    continuing = tokens > 0
    seen[row[continuing], tokens[continuing]] = True
    q = torch.where(seen.view_as(q), 1.65 * q, q)
    return q / q.sum(-1, keepdim=True)


def quote_weights(ids, depth, counts, observed, hits):
    """Probability of following a phrase, marginalized over two causal hypotheses.

    Both vectors of outcomes contain T-1 entries. A single small host transfer
    avoids one CUDA synchronization per step of the scalar FP64 filter.
    """
    if observed.shape != ids[:, 1:].shape or hits.shape != observed.shape:
        raise ValueError("Expected exactly the visible transitions")
    start = (0.0, 0.005, 0.014, 0.055, 0.17, 0.34)
    events = torch.stack((ids, depth, counts, F.pad(observed.double(), (0, 1)), F.pad(hits, (0, 1))), -1)
    result = []
    for sequence in events.detach().tolist():
        state = log_odds = 0.0
        row = []
        for t, (token, level, n, prob, count) in enumerate(sequence):
            if token <= 1:
                state = log_odds = 0.0
            onset = start[int(level)] / max(n, 1) ** 0.25
            rate = onset + 0.94 * (1 - onset) * state if n else 0.0
            z = math.exp(-abs(log_odds))
            posterior = (1.0 if log_odds >= 0 else z) / (1.0 + z)
            row.append(rate * posterior)
            # Only AFTER emitting the rate at t may we observe x[t+1].
            if t + 1 < len(sequence) and sequence[t + 1][0] > 1:
                mass = rate * count / max(n, 1)
                proposal = max(mass + (1 - rate) * prob, 1e-100)
                state = mass / proposal
                log_odds += math.log(proposal / max(prob, 1e-100))
        result.append(row)
    return observed.new_tensor(result, dtype=torch.float64)


def phrase_probs(probs, ids, table, pivot, edges, flags, bpe):
    q = lexical_probs(probs, ids, edges, flags, bpe)
    depth, counts, rows, tokens, freq = phrase_matches(ids, table, pivot)
    observed = q[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
    seen = F.pad(ids[:, 1:], (0, 1)).reshape(-1)[rows] == tokens
    hits = torch.zeros_like(ids).flatten()
    hits[rows[seen]] = freq[seen]
    rate = quote_weights(ids, depth, counts, observed, hits.view_as(ids)[:, :-1])
    out = q * (1 - rate).to(q.dtype).unsqueeze(-1)
    flat = out.view(-1, q.size(-1))
    # Unique (position, token) pairs make the update independent of atomic ordering.
    add = rate.flatten()[rows] * freq / counts.flatten()[rows]
    flat[rows, tokens] = flat[rows, tokens] + add.to(flat.dtype)
    return out


class MegaFusionForCausalLM(PreTrainedModel):
    config_class = MegaFusionConfig
    _supports_sdpa = True

    def __init__(self, config: MegaFusionConfig):
        super().__init__(config)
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
        self.register_buffer("morph_indices", torch.zeros(c.morph_nnz, dtype=torch.long), persistent=True)
        self.register_buffer(
            "morph_offsets", torch.zeros(c.vocab_size + 1, dtype=torch.long), persistent=True
        )
        # Precomputed row indices for scatter_add (no CSR backward quirk under compile)
        self.register_buffer("morph_tok_ids", torch.zeros(c.morph_nnz, dtype=torch.long), persistent=True)
        self.register_buffer(
            "morph_inv_cnt", torch.ones(c.vocab_size, 1, dtype=torch.float32), persistent=True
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
        self.layers = nn.ModuleList(MegaFusionBlock(c, i) for i in range(c.num_hidden_layers))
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
            nn.Linear(d, c.lex_ple_rank, bias=False) for _ in range(c.num_hidden_layers - 1)
        )
        self.lex_ple_ups = nn.ModuleList(
            nn.Linear(c.lex_ple_rank, d, bias=False) for _ in range(c.num_hidden_layers - 1)
        )
        self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("suffix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("prefix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("suffix4_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)

        # Independent 3-depth Engram modules (layers 5, 12 + post_backbone)
        self.engram_layer_map = {int(li): idx for idx, li in enumerate(c.engram_layers)}
        n_eng = len(c.engram_layers) + (1 if c.engram_post else 0)
        self.engrams = nn.ModuleList(
            EngramModule(d, c.engram_tables, c.engram_buckets, c.engram_dim, c.engram_signed, salt=i)
            for i in range(n_eng)
        )

        # 2-depth ROSA
        self.rosa_scale = nn.Parameter(torch.zeros(d))
        self.rosa_gate = nn.Linear(d, 1, bias=False)
        self.rosa_mid_scale = nn.Parameter(torch.zeros(d))
        self.rosa_mid_gate = nn.Linear(d, 1, bias=False)

        # CausalDeltaReadoutV2
        self.delta_readout = CausalDeltaReadoutV2(d, c.delta_dim, c.delta_heads, c.delta_write_gate)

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
        self.ng_orders = tuple(range(3, 8))
        for order in self.ng_orders:
            n_ctx, n_pairs = c.ngram_sizes[str(order)]
            for key, size, dtype in (
                ("ck", n_ctx, torch.int64),
                ("cb", n_ctx, torch.int32),
                ("cs", n_ctx, torch.int32),
                ("pk", n_pairs, torch.int64),
                ("pa", n_pairs, torch.int32),
            ):
                self.register_buffer(f"ng_{key}{order}", torch.zeros(size, dtype=dtype))
        self.ng_g1 = nn.Linear(18, 64)
        self.ng_g2 = nn.Linear(64, 6)
        self.ng_gh = nn.Linear(d + self.n_branches, 6, bias=False)
        self.register_buffer("br_index", torch.zeros(getattr(c, "br_records", 0), dtype=torch.long))
        self.register_buffer("br_edges", torch.zeros(getattr(c, "br_edges", 0), dtype=torch.long))
        self.register_buffer("br_bpe", torch.zeros(c.vocab_size, (c.vocab_size + 7) // 8, dtype=torch.uint8))
        self.register_buffer("br_flags", torch.zeros(3, c.vocab_size, dtype=torch.uint8))
        self.reset_position_buffers()
        self.reset_parameters()
        self.requires_grad_(False)
        self.confidence = MemoryConfidence(c.vocab_size, c.eos_token_id)

    def reset_position_buffers(self):
        """Recreate non-persistent tensors after loading the frozen trunk on meta."""
        c = self.config
        # Non-persistent buffers
        max_len = c.max_position_embeddings
        pos = torch.arange(max_len, dtype=torch.float32)
        half = c.head_dim // 2
        phase = pos[:, None] * (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half))
        self.register_buffer("cos", phase.cos()[None, None], persistent=False)
        self.register_buffer("sin", phase.sin()[None, None], persistent=False)
        self.register_buffer("tri", torch.ones(max_len, max_len, dtype=torch.bool).tril(), persistent=False)
        self.register_buffer(
            "dist_buckets", _build_log_dist_buckets(max_len, c.pointer_dist_buckets), persistent=False
        )
        init_b = [0.0, -2.0, -2.0, -2.0, -2.0, -3.2, -2.6, -2.2, -1.8, -1.6, -2.4]
        self.register_buffer("router_bias_init", torch.tensor(init_b, dtype=torch.float32), persistent=False)

    def load_tokenizer_tables(self, tables: dict[str, torch.Tensor]):
        device = self.canon_table.device
        self.canon_table.copy_(tables["canon_table"].to(device))
        self.suffix_table.copy_(tables["suffix_table"].to(device))
        self.prefix_table.copy_(tables["prefix_table"].to(device))
        self.suffix4_table.copy_(tables["suffix4_table"].to(device))
        m_idx = tables["morph_indices"].to(device)
        m_off = tables["morph_offsets"].to(device)
        assert m_idx.numel() == self.morph_indices.numel(), (
            f"morph_nnz mismatch: {m_idx.numel()} vs {self.morph_indices.numel()}"
        )
        self.morph_indices.copy_(m_idx)
        self.morph_offsets.copy_(m_off)
        counts = (m_off[1:] - m_off[:-1]).clamp_min(1)
        tok_ids = torch.repeat_interleave(
            torch.arange(self.config.vocab_size, device=device, dtype=torch.long), counts
        )
        self.morph_tok_ids.copy_(tok_ids)
        self.morph_inv_cnt.copy_(1.0 / counts.float().unsqueeze(-1))

    def get_input_embeddings(self):
        return self.tokens

    def set_input_embeddings(self, value):
        self.tokens = value

    def get_output_embeddings(self):
        return self.head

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
                torch.tensor([0.0, -2.0], device=self.mos_gate.bias.device, dtype=self.mos_gate.bias.dtype)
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
        return F.embedding_bag(
            self.morph_indices,
            self.morph_emb.weight,
            self.morph_offsets[:-1],
            mode="mean",
        )

    def _doubling_suffix_lengths(
        self, seq_ids: torch.Tensor, strict_prev: torch.Tensor, eos: int
    ) -> torch.Tensor:
        """Quijote V5 O(4*T^2) exact longest matching suffix length up to 16 tokens (strictly causal, EOS-reset)."""
        t = seq_ids.size(1)
        length = (
            strict_prev & (seq_ids[:, :, None] == seq_ids[:, None, :]) & (seq_ids[:, :, None] != eos)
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
            pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.int32)[None, None, :]
            stride = t + 2
            l_clamped = length.clamp(max=16)
            prio = torch.where(
                l_clamped >= 2, (l_clamped - 1) * stride + pos_idx, torch.zeros_like(l_clamped)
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
            pos_idx = torch.arange(1, t + 1, device=h.device, dtype=torch.int32)[None, None, :]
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
                            torch.where(can_ord >= 2, pos_idx, torch.zeros_like(raw_ord)),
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
            same_prev = strict_prev & F.pad(allowed[:, :-1, :-1], (1, 0, 1, 0), value=False)
            same_prev2 = same_prev & F.pad(same_prev[:, :-1, :-1], (1, 0, 1, 0), value=False)
            m1_shift2 = F.pad(m1[:, :-2, :-2], (2, 0, 2, 0), value=False) if t > 2 else torch.zeros_like(m1)
            m_skip = m1 & m1_shift2 & same_prev2

        pos = torch.arange(t, device=ids.device, dtype=torch.float32)
        dist_norm = (pos[:, None] - pos[None, :]).clamp_min(0.0) / float(self.config.max_position_embeddings)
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
                inc_j = ord_j * torch.log(ord_j.clamp_min(1.0)) - (ord_j - 1.0) * torch.log(om1)
                sum_clogc = (mk.float() * inc_j[:, None, :]).sum(dim=-1)
                h_k = (torch.log(cnt_k.clamp_min(1.0)) - sum_clogc / cnt_k.clamp_min(1.0)).clamp_min(0.0)
                div_list.append(div_k)
                ent_list.append(h_k)
            raw_masks.append(mk.float() * (1.0 - discounts[idx_k] * first_j[:, None, :].float()))

        # Branch 5: Long suffixes 5..16g (Quijote V5 exponential weighting) + 1-skip fallback
        with torch.no_grad():
            dist_raw = (pos[:, None] - pos[None, :]).clamp_min(0.0)
            l_over = (length - 5).clamp(0, 11).float()
            w_long_base = torch.where(
                m5, torch.pow(2.5, l_over) / torch.sqrt(1.0 + dist_raw / 8.0), torch.zeros_like(l_over)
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
            w_canon = cm1.float() + 7.0 * cm2.float() + 56.0 * cm3.float() + 448.0 * cm4.float()
        raw_masks.append(w_canon)

        w_list: list[torch.Tensor] = []
        has_list: list[torch.Tensor] = []
        conf_list: list[torch.Tensor] = []
        for idx_k, wk in enumerate(raw_masks):
            wk = wk * torch.exp(-decays[idx_k] * dist_norm)
            denom = wk.sum(dim=-1, keepdim=True)
            has_k = denom.squeeze(-1) > 0.0
            wk = torch.where(denom > 0.0, wk / denom.clamp_min(1e-12), torch.zeros_like(wk))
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
                [c1, c2, c3, c4, c5_16, max_len_feat, c_canon, max_can] + div_list + ent_list,
                dim=-1,
            )  # [B, T, 16]
        return w_list, has_list, stats, conf_list

    def distributions(self, ids: torch.Tensor):
        c = self.config
        b, t = ids.shape
        eos = c.eos_token_id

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
        prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        cid = self.canon_table[ids]
        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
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
        suf4_prev1 = F.pad(suf4_id[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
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
            (cprev4 * 262139 + cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % mods[8],
            (suf4_prev1 * 65599 + suf4_id) % mods[9],
        ]
        lex_parts = [rms_norm(tbl(ix)) for tbl, ix in zip(self.lex_embs, all_idxs)]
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
        ve_vecs = [ve(ids) for ve in self.value_emb_tables] if self.value_emb_tables is not None else None

        h = x
        v0 = None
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
                    torch.cat([p_k * g_mid[..., k : k + 1] for k, p_k in enumerate(lex_parts)], dim=-1)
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

            h, v0 = layer(h, start, cos, sin, v0, ve_in, attn_mask, doc)

            if idx_l in self.engram_layer_map:
                h = self.engrams[self.engram_layer_map[idx_l]](h, ids, cid, doc, eos)
            if idx_l < half_l:
                enc_skips.append(h)
            if idx_l in c.readout_layers:
                readout_states[idx_l] = h
            if idx_l == c.backout_layer:
                backout_h = h

        if c.engram_post:
            h = self.engrams[-1](h, ids, cid, doc, eos)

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
        pq_h = torch.cat((pq_h[:, 0:1], pq_mh[:, 0:1], pq_h[:, 2:3], pq_h[:, 3:4]), dim=1)
        pk_h = torch.cat((pk_h[:, 0:1], pk_mh[:, 0:1], pk_mh[:, 1:2], pk_h[:, 3:4]), dim=1)

        temps = (c.pointer_scale / math.sqrt(self.ptr_hd)) * torch.exp(
            self.ptr_log_temp.float().clamp(-2.0, 2.0)
        )
        scores_h = (rms_norm(pq_h) @ rms_norm(pk_h).mT).float() * temps[None, :, None, None]
        scores_h = scores_h + self.ptr_dist_bias[:, self.dist_buckets[:t, :t]].float().unsqueeze(0)

        same_tok_causal = (ids[:, :, None] == ids[:, None, :]) & allowed
        tok_freq = torch.log1p(same_tok_causal.sum(dim=-1).float())
        scores_h = scores_h + self.ptr_freq_scale.float()[None, :, None, None] * tok_freq[:, None, None, :]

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
        mask_4h = torch.cat((allowed.unsqueeze(1).expand(-1, 3, -1, -1), ind_valid.unsqueeze(1)), dim=1)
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
            [x_final.float(), suf_stats.float(), torch.stack(ptr_confs + suf_confs, dim=-1).float()],
            dim=-1,
        )
        r_logits = self.router_out(
            F.silu(self.router_in(router_feats.to(self.router_in.weight.dtype)))
        ).float()
        r_logits = r_logits + self.router_bias_init
        no_mask = torch.zeros((b, t), device=ids.device, dtype=torch.bool)
        ind_has = ind_valid.any(dim=-1)
        branch_mask = torch.stack(
            [no_mask, no_mask, no_mask, no_mask, ~ind_has] + [~hk for hk in suf_has_list],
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

    def ng_context(self, ids: torch.Tensor):
        t = ids.size(1)
        pos = torch.arange(t, device=ids.device)
        starts = torch.where(ids == self.config.eos_token_id, pos, 0).cummax(1).values
        res = []
        for o in self.ng_orders:
            h = _ng_hash_ctx(ids, o)
            ic, f = _ng_find(getattr(self, f"ng_ck{o}"), h)
            f = f & (pos - starts >= o - 1)
            if not getattr(self, f"ng_ck{o}").numel():
                res.append(
                    (h, f, torch.ones_like(h, dtype=torch.float32), torch.zeros_like(h, dtype=torch.float32))
                )
                continue
            B = torch.where(f, getattr(self, f"ng_cb{o}")[ic], 0).float()
            S = torch.where(f, getattr(self, f"ng_cs{o}")[ic], 0).float()
            f = f & (S > 0)
            res.append((h, f, B.clamp_min(1.0), torch.minimum(S, B)))
        return res

    def ng_target(self, ctxs, y: torch.Tensor) -> torch.Tensor:
        out = []
        for o, (h, f, B, _S) in zip(self.ng_orders, ctxs):
            if not getattr(self, f"ng_pk{o}").numel():
                out.append(torch.zeros_like(B))
                continue
            q = h | (y.to(torch.int64) & _NG_LOW)
            ip, fp = _ng_find(getattr(self, f"ng_pk{o}"), q)
            pa = torch.where(f & fp, getattr(self, f"ng_pa{o}")[ip], 0).float()
            out.append(pa / B)
        return torch.stack(out, dim=-1)

    def confidence_inputs(self, ids, logp, hidden, mix):
        """Construct features from the current input and its visible history only."""
        ctxs = self.ng_context(ids)
        ent = -(logp.exp() * logp).sum(-1)
        lmax = logp.amax(-1)
        pos = torch.arange(ids.size(1), device=ids.device, dtype=torch.float32)
        age = pos.log1p()[None].expand_as(ent)
        original = [ent, lmax, age]
        scaled = [ent / 5, lmax / 5, age / 7]
        masks, mass = [], []
        for _h, f, total, kept in ctxs:
            present = f.float()
            freq = present * torch.log1p(total)
            retention = present * kept / total
            original.extend([present, freq, retention])
            scaled.extend([present, freq / 12, retention])
            masks.append(f)
            mass.append(retention)
        retained = torch.stack(mass, dim=-1)
        state = torch.cat([rms_norm(hidden.float()), mix.float()], dim=-1)
        lg = self.ng_g2(F.gelu(self.ng_g1(torch.stack(original, -1)))) + self.ng_gh(state)
        allowed = torch.stack([torch.ones_like(masks[0])] + masks, dim=-1)
        base = lg.masked_fill(~allowed, -torch.inf).softmax(-1)

        # The target for feature t is the token we have just read. There is
        # deliberately no argument with next-token labels in this method.
        seen = ids[:, 1:]
        past = [tuple(x[:, :-1] for x in ctx) for ctx in ctxs]
        q_seen = self.ng_target(past, seen)
        lp_seen = logp[:, :-1].gather(-1, seen.unsqueeze(-1))
        net_seen = lp_seen.exp().squeeze(-1)
        ratio = (q_seen.clamp_min(1e-30).log() - lp_seen).clamp(-8, 8) / 8
        ratio = torch.where(q_seen > 0, ratio, 0)
        anchor = _base_mass(base, retained)[:, :-1] * net_seen.unsqueeze(-1)
        anchor = anchor + (base[:, :-1, 1:] * q_seen).sum(-1, keepdim=True)
        advantage = (anchor.clamp_min(1e-30).log() - lp_seen).clamp(-8, 8) / 8
        history = torch.cat([lp_seen.clamp_min(-16) / 16, ratio, advantage], dim=-1)
        fresh = (seen == self.config.eos_token_id) | (seen == self.config.bos_token_id)
        history = F.pad(history.masked_fill(fresh.unsqueeze(-1), 0.0), (0, 0, 1, 0))
        features = torch.cat([torch.stack(scaled, -1), base[..., 1:].sqrt(), mix, history], -1)
        return ctxs, features, base, retained, net_seen, q_seen

    def _ngram_mix(self, ids, logp, hidden, mix):
        b, t, vocab = logp.shape
        ctxs, features, base, retained, net_seen, q_seen = self.confidence_inputs(ids, logp, hidden, mix)
        correction = self.confidence(ids, features)
        net_scale, count_scale = prefix_weights(
            ids,
            net_seen,
            q_seen,
            base,
            retained,
            correction,
            eos=self.config.eos_token_id,
            bos=self.config.bos_token_id,
        )
        out = logp.exp() * net_scale[..., None]
        flat = out.view(b * t, vocab)
        for i, (o, (h, active, total, _kept)) in enumerate(zip(self.ng_orders, ctxs)):
            pk, pa = getattr(self, f"ng_pk{o}"), getattr(self, f"ng_pa{o}")
            lo = torch.searchsorted(pk, h)
            hi = torch.searchsorted(pk, h | _NG_LOW, right=True)
            n = torch.where(active, hi - lo, 0).flatten()
            size = int(n.sum())
            if not size:
                continue
            rows = torch.repeat_interleave(torch.arange(b * t, device=ids.device), n, output_size=size)
            start = torch.repeat_interleave(n.cumsum(0) - n, n, output_size=size)
            idx = lo.flatten()[rows] + (torch.arange(size, device=ids.device) - start)
            tok = pk[idx] & _NG_LOW
            val = pa[idx].float() * (count_scale[..., i] / total).flatten()[rows]
            # Each key is unique within one order. Apply orders in a fixed sequence.
            flat[rows, tok] = flat[rows, tok] + val
        return out

    def forward_with_state(self, input_ids: torch.Tensor):
        """Deterministic FP32 eval forward returning (logprobs, x_final, mix_probs)."""
        out_pkg = self.distributions(input_ids)
        x_final, w_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg
        t = input_ids.size(1)

        l1, _, l2, _ = self._compute_gen_logprobs_chunk(x_final, w_lm, mos_h, w_mos, mos_pi)
        p_gen_vocab = mos_pi[..., 0:1] * l1.softmax(dim=-1) + mos_pi[..., 1:2] * l2.softmax(dim=-1)

        w_gen = mix_probs[..., 0:1]
        cpy_total = None
        for hi in range(3):
            w_h = mix_probs[..., 1 + hi : 2 + hi]
            w_gen = w_gen + w_h * ptr_null[:, hi].unsqueeze(-1)
            term = w_h * ptr_w[:, hi]
            cpy_total = term if cpy_total is None else (cpy_total + term)

        w_ind = mix_probs[..., 4:5]
        w_gen = w_gen + w_ind * ptr_null[:, 3].unsqueeze(-1)
        cont_w_total = w_ind * ptr_w[:, 3]
        for idx_k, wk in enumerate(suf_w_list):
            cont_w_total = cont_w_total + mix_probs[..., 5 + idx_k : 6 + idx_k] * wk

        probs = w_gen * p_gen_vocab
        # Repeated token IDs can collide in CUDA atomics. Accumulate in
        # double precision there and round only once to the model dtype.
        if probs.is_cuda:
            probs = probs.double()
        probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), cpy_total.to(probs.dtype))
        probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), cont_w_total.to(probs.dtype))

        logprobs = probs.float().clamp_min(1e-30).log()
        logprobs = logprobs - logprobs.logsumexp(dim=-1, keepdim=True)
        return logprobs, x_final, mix_probs

    def _predict(self, input_ids: torch.Tensor) -> torch.Tensor:
        logp, hidden, mix = self.forward_with_state(input_ids)
        probs = self._ngram_mix(input_ids, logp, hidden, mix)
        probs = phrase_probs(
            probs,
            input_ids,
            self.br_index,
            getattr(self.config, "br_pivot", 0),
            self.br_edges,
            self.br_flags,
            self.br_bpe,
        )
        logp = probs.clamp_min(1e-30).log()
        return logp - logp.logsumexp(dim=-1, keepdim=True)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        length = input_ids.size(1)
        window = self.config.max_position_embeddings
        if not 0 < length <= window:
            raise ValueError(f"Expected 1..{window} input tokens, got {length}")
        if self.training:
            logprobs = self._predict(input_ids)
        else:
            # Keep GEMM/reduction shapes fixed, including for a short last
            # window. Otherwise FP32 roundoff can affect close top-k ties.
            rows = []
            for row in input_ids.split(1):
                if length < window:
                    row = F.pad(row, (0, window - length), value=self.config.eos_token_id)
                rows.append(self._predict(row.contiguous())[:, :length])
            logprobs = rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)
        loss = None
        if labels is not None:
            loss = F.nll_loss(
                logprobs[:, :-1].reshape(-1, logprobs.size(-1)),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutput(loss=loss, logits=logprobs)


MegaFusionConfig.register_for_auto_class()
MegaFusionForCausalLM.register_for_auto_class("AutoModelForCausalLM")
