"""GolfoMoEForCausalLM: arquitectura MoE custom autocontenida (trust_remote_code=True).

Combina escalado Chinchilla-MoE (14L, d=512, expertos finos ReLU² con F.grouped_mm) con las piezas
de mayor ganancia verificadas en Parámetro Golfo:
1. Memoria léxica de entrada con corte estricto en <eos>: SmearGate del token anterior + tabla hash
   de pares (BigramHash 65.536 × 64) con puerta aprendida.
2. Canon Causal Conv1d depthwise (k=4, residual zero-init) aislada estrictamente por documento (<eos>).
3. Atención GQA con QK-Norm, ganancia de query por cabeza, máscara causal por documento (docmask),
   XSA (Exclusive Self-Attention), Value Residuals (ResFormer), Gated Attention y saltos U-Net + x0.
4. MoE ReLU² dropless (2 matrices -> 1,5x más ancho a iguales FLOPs) con balanceo DeepSeek-V3
   (sigmoid FP32 + e_score_correction_bias) + router z-loss + pérdida auxiliar opcional.
5. Puntero causal de copia multicabeza (4 × 32) restringido al documento actual con NLL exacta de
   mezcla vocabulario + copia y chunked linear cross-entropy con logit soft-capping (0 pérdida de
   calidad y ~4,7 GiB menos VRAM).

Atribuciones (Apache-2.0):
- Memoria léxica (BigramHash + SmearGate), puntero causal de copia multicabeza y EMA: inspirados en
  Cauce Léxico (@EduardGilM, PR #48) y Cauce-MoE (@maarcoscuesta18, PR #108), y en
  openai/parameter-golf (BigramHash, SmearGate, XSA, EMA).
- Máscara causal por documento en el tronco (docmask): inspirada en R5 (@LManuXx, PR #92).
- Value Residuals, saltos U-Net, Canon Conv1d y balanceo sin pérdida auxiliar: inspirados en
  KellerJordan/modded-nanogpt, ResFormer y DeepSeek-V3.

100 % autocontenido para leaderboard/verificar.py --codigo-revisado (sin imports fuera de torch/transformers).
"""
from __future__ import annotations

import math
import shutil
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
    from .configuration_golfo_moe import GolfoMoEConfig
except ImportError:
    from configuration_golfo_moe import GolfoMoEConfig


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
    """Identificador de documento por posición: <eos> abre el documento siguiente (igual que prefix_token_id=1)."""
    return input_ids.eq(eos_token_id).cumsum(dim=-1)


def same_doc_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Máscara booleana (B, T, T): posición j <= i perteneciente al mismo documento."""
    return (doc_ids[:, :, None] == doc_ids[:, None, :]).tril()


class GolfoRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * out.to(dtype)


class CausalDepthwiseConv1d(nn.Module):
    """Convolución causal depthwise residual (kernel=k) estrictamente aislada por documento (<eos>)."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.zeros(kernel_size, dim))

    def forward(self, x: torch.Tensor, doc_masks: list[torch.Tensor]) -> torch.Tensor:
        # x: (B, T, D); doc_masks[o - 1] tiene forma (B, T - o, 1)
        w = self.weight.to(x.dtype)
        acc = x * w[0]
        t = x.size(1)
        for o in range(1, self.kernel_size):
            if o < t:
                shifted = F.pad(x[:, :-o] * doc_masks[o - 1].to(x.dtype), (0, 0, o, 0))
                acc = acc + shifted * w[o]
        return x + acc


class ReLU2MLP(nn.Module):
    """MLP de 2 matrices con activación ReLU²: 1,5x más ancho que SwiGLU a igualdad de FLOPs."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.up_proj(x))
        return self.down_proj(h * h)


class GolfoAttention(nn.Module):
    def __init__(self, config: GolfoMoEConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.use_qk_norm = config.use_qk_norm
        self.use_xsa = config.use_xsa
        self.use_gated_attention = config.use_gated_attention
        self.use_value_residual = config.use_value_residual and (layer_idx > 0)

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

        if self.use_qk_norm:
            self.q_norm = GolfoRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = GolfoRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.q_gain = nn.Parameter(torch.full((1, self.num_heads, 1, 1), 1.5))

        if self.use_gated_attention:
            self.attn_gate = nn.Linear(config.hidden_size, self.num_heads, bias=True)

        if self.use_value_residual:
            # Mezcla aprendible por cabeza KV: sigmoid(-1.5) ≈ 0.18 inicial
            self.v_res_logit = nn.Parameter(torch.full((1, 1, self.num_kv_heads, 1), -1.5))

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
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        if self.use_qk_norm:
            q = q * self.q_gain.to(q.dtype)

        repeat = self.num_heads // self.num_kv_heads
        if attn_mask is None:
            if repeat > 1 and (q.dtype == torch.float32 or not q.is_cuda):
                k_a, v_a = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)
                out = F.scaled_dot_product_attention(q, k_a, v_a, is_causal=True)
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(repeat > 1))
        elif flex_attention is not None and isinstance(attn_mask, BlockMask):
            out = flex_attention(q, k, v, block_mask=attn_mask, enable_gqa=(repeat > 1))
        else:
            # Máscara booleana (B, T, T): repetir KV garantiza compatibilidad en SDPA eficiente y CPU FP32
            k_a = k.repeat_interleave(repeat, dim=1) if repeat > 1 else k
            v_a = v.repeat_interleave(repeat, dim=1) if repeat > 1 else v
            out = F.scaled_dot_product_attention(q, k_a, v_a, attn_mask=attn_mask[:, None])

        if self.use_xsa:
            v_xsa = v.repeat_interleave(repeat, dim=1) if repeat > 1 else v
            u = F.normalize(v_xsa.float(), dim=-1, eps=1e-6)
            out_f = out.float()
            out = (out_f - (out_f * u).sum(dim=-1, keepdim=True) * u).to(out.dtype)

        out = out.transpose(1, 2)  # (B, T, H, Dh)

        if self.use_gated_attention:
            # 2 * sigmoid(0) = 1.0 (identidad exacta al inicio; puede atenuar o amplificar hasta 2x)
            gate = (2.0 * torch.sigmoid(self.attn_gate(x))).unsqueeze(-1).to(out.dtype)
            out = out * gate

        out = out.reshape(b, t, self.num_heads * self.head_dim)
        return self.o_proj(out), v_raw


class GolfoTopkRouter(nn.Module):
    def __init__(self, config: GolfoMoEConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor

        self.weight = nn.Parameter(torch.empty(self.n_routed_experts, config.hidden_size))
        self.register_buffer(
            "e_score_correction_bias",
            torch.zeros(self.n_routed_experts, dtype=torch.float32),
        )

    def forward(self, x_flat: torch.Tensor):
        with torch.amp.autocast(device_type=x_flat.device.type, enabled=False):
            logits = F.linear(x_flat.float(), self.weight.float())
            z_loss = logits.square().mean()
            scores = logits.sigmoid()
            with torch.no_grad():
                scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)
                topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
            topk_weights = scores.gather(1, topk_indices)
            if self.norm_topk_prob:
                topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
            if self.routed_scaling_factor != 1.0:
                topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights, scores.detach(), logits, z_loss


class GolfoSparseMoE(nn.Module):
    """MoE ReLU² dropless con pesos 3D (E, out, in): solo 2 F.grouped_mm por capa (up -> relu² -> down)."""

    def __init__(self, config: GolfoMoEConfig, moe_backend: str = "auto"):
        super().__init__()
        self.n_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.moe_intermediate_size = config.moe_intermediate_size
        self.moe_backend = moe_backend

        self.gate = GolfoTopkRouter(config)
        self.w_up = nn.Parameter(torch.empty(self.n_experts, self.moe_intermediate_size, self.hidden_size))
        self.w_down = nn.Parameter(torch.empty(self.n_experts, self.hidden_size, self.moe_intermediate_size))
        self.shared_experts = ReLU2MLP(config.hidden_size, config.shared_intermediate_size)

        self.register_buffer("_load_accum", torch.zeros(self.n_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("_entropy_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_entropy_steps", torch.zeros((), dtype=torch.float32), persistent=False)

    def _compute_dtype(self, x_flat: torch.Tensor) -> torch.dtype:
        if x_flat.is_cuda and torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
        return x_flat.dtype

    def _use_grouped_mm(self, x_flat: torch.Tensor) -> tuple[bool, torch.dtype]:
        compute_dtype = self._compute_dtype(x_flat)
        if self.moe_backend == "loop":
            return False, compute_dtype
        has_gmm = hasattr(F, "grouped_mm")
        can_gmm = has_gmm and x_flat.is_cuda and compute_dtype in (torch.bfloat16, torch.float16)
        if self.moe_backend == "grouped_mm":
            if not can_gmm:
                raise RuntimeError(f"grouped_mm requiere CUDA+BF16/FP16 (cuda={x_flat.is_cuda}, dtype={compute_dtype})")
            return True, compute_dtype
        return can_gmm, compute_dtype

    def _routed_grouped_mm(self, x_sorted: torch.Tensor, counts: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        offs = counts.cumsum(0, dtype=torch.int32)
        x_in = x_sorted.to(dtype)
        h = F.relu(F.grouped_mm(x_in, self.w_up.to(dtype).transpose(1, 2), offs=offs))
        hidden = (h * h).to(dtype)
        return F.grouped_mm(hidden, self.w_down.to(dtype).transpose(1, 2), offs=offs)

    @torch.compiler.disable
    def _routed_loop(self, x_sorted: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        counts_list = counts.tolist()
        chunks = x_sorted.split(counts_list, dim=0)
        outs = []
        for e, chunk in enumerate(chunks):
            if chunk.shape[0] == 0:
                continue
            h = F.relu(F.linear(chunk, self.w_up[e])).square()
            outs.append(F.linear(h, self.w_down[e]))
        return torch.cat(outs, dim=0) if outs else x_sorted.new_empty(0, self.hidden_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        x_flat = x.reshape(-1, d)
        topk_indices, topk_weights, scores, logits, z_loss = self.gate(x_flat)

        flat_experts = topk_indices.reshape(-1)
        flat_weights = topk_weights.reshape(-1)
        counts = torch.zeros(self.n_experts, device=flat_experts.device, dtype=torch.int32)
        counts.scatter_add_(0, flat_experts, torch.ones_like(flat_experts, dtype=torch.int32))

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            probs_sm = logits.softmax(dim=-1).mean(dim=0)
            frac = counts.float() / max(flat_experts.numel(), 1)
            aux_loss = self.n_experts * (frac * probs_sm).sum()

        if self.training:
            with torch.no_grad():
                self._load_accum.add_(counts.float())
                probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-12)
                ent = -(probs * (probs + 1e-12).log()).sum(dim=-1).mean()
                self._entropy_sum.add_(ent)
                self._entropy_steps.add_(1.0)

        order = torch.argsort(flat_experts)
        token_idx = torch.div(order, self.top_k, rounding_mode="floor")
        x_sorted = x_flat.index_select(0, token_idx)
        w_sorted = flat_weights.index_select(0, order).unsqueeze(-1)

        use_gmm, compute_dtype = self._use_grouped_mm(x_sorted)
        if use_gmm:
            y_sorted = self._routed_grouped_mm(x_sorted, counts, compute_dtype)
        else:
            y_sorted = self._routed_loop(x_sorted, counts)

        routed_out = torch.zeros_like(x_flat, dtype=torch.float32)
        routed_out.index_add_(0, token_idx, y_sorted.float() * w_sorted)
        shared_out = self.shared_experts(x_flat)
        return (routed_out.to(x.dtype) + shared_out).view(b, t, d), z_loss, aux_loss


class GolfoBlock(nn.Module):
    def __init__(self, config: GolfoMoEConfig, layer_idx: int, moe_backend: str = "auto"):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = layer_idx >= config.first_k_dense_replace
        self.use_conv = config.conv_kernel_size > 1

        self.input_layernorm = GolfoRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.use_conv:
            self.conv_attn = CausalDepthwiseConv1d(config.hidden_size, config.conv_kernel_size)
        self.self_attn = GolfoAttention(config, layer_idx)

        self.post_attention_layernorm = GolfoRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.use_conv:
            self.conv_mlp = CausalDepthwiseConv1d(config.hidden_size, config.conv_kernel_size)
        self.mlp: nn.Module = (
            GolfoSparseMoE(config, moe_backend=moe_backend)
            if self.is_moe
            else ReLU2MLP(config.hidden_size, config.intermediate_size)
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        doc_masks: list[torch.Tensor],
        v0: Optional[torch.Tensor] = None,
        attn_mask=None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        h_attn = self.input_layernorm(x)
        if self.use_conv:
            h_attn = self.conv_attn(h_attn, doc_masks)
        attn_out, v_raw = self.self_attn(h_attn, cos, sin, v0=v0, attn_mask=attn_mask)
        x = x + attn_out

        h_mlp = self.post_attention_layernorm(x)
        if self.use_conv:
            h_mlp = self.conv_mlp(h_mlp, doc_masks)
        if self.is_moe:
            mlp_out, z_loss, aux_loss = self.mlp(h_mlp)
            return x + mlp_out, v_raw, z_loss, aux_loss
        return x + self.mlp(h_mlp), v_raw, None, None


class GolfoMoEModel(nn.Module):
    def __init__(self, config: GolfoMoEConfig, moe_backend: str = "auto"):
        super().__init__()
        self.config = config
        d = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, d)
        if config.use_smear:
            self.smear_lag = nn.Parameter(torch.zeros(d))
        if config.bigram_vocab_size > 0:
            self.bigram_embed = nn.Embedding(config.bigram_vocab_size, config.bigram_dim)
            self.bigram_proj = nn.Linear(config.bigram_dim, d, bias=False)
            self.bigram_gate = nn.Linear(d, 1, bias=False)

        self.layers = nn.ModuleList(
            [GolfoBlock(config, i, moe_backend=moe_backend) for i in range(config.num_hidden_layers)]
        )
        self.norm = GolfoRMSNorm(d, eps=config.rms_norm_eps)

        self.half_layers = config.num_hidden_layers // 2
        if config.use_unet_skips and self.half_layers > 0:
            self.unet_scales = nn.Parameter(torch.zeros(self.half_layers, d))
        if config.use_x0_residual and config.num_hidden_layers > 1:
            self.x0_lambdas = nn.Parameter(torch.zeros(config.num_hidden_layers - 1, d))

        if config.pointer_heads > 0:
            ptr_total = config.pointer_heads * config.pointer_dim
            self.pointer_proj = nn.Linear(d, 3 * ptr_total, bias=False)
            self.pointer_temp = nn.Parameter(torch.full((1, config.pointer_heads, 1, 1), float(config.pointer_init_temp)))
            self.pointer_mix = nn.Linear(d, config.pointer_heads, bias=False)
            self.copy_gate = nn.Linear(d, 1, bias=False)

        cos, sin = _rope_cache(config.max_position_embeddings, config.head_dim, device="cpu", base=config.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attn_mask=None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        b, t = input_ids.shape
        eos_id = self.config.eos_token_id
        doc_ids = compute_doc_ids(input_ids, eos_id)
        doc_causal: Optional[torch.Tensor] = None
        if (attn_mask is None and self.config.use_doc_mask) or self.config.pointer_heads > 0:
            doc_causal = same_doc_causal_mask(doc_ids)

        if attn_mask is None and self.config.use_doc_mask:
            attn_mask = doc_causal

        doc_masks: list[torch.Tensor] = []
        if self.config.conv_kernel_size > 1:
            for o in range(1, self.config.conv_kernel_size):
                if o < t:
                    doc_masks.append((doc_ids[:, o:] == doc_ids[:, :-o]).unsqueeze(-1))

        if t > self.cos.shape[0]:
            cos, sin = _rope_cache(t, self.config.head_dim, device=input_ids.device, base=self.config.rope_theta)
        else:
            cos, sin = self.cos[:t], self.sin[:t]

        x = self.embed_tokens(input_ids)
        if x.device.type != "meta" and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = _rms_norm(x, self.config.rms_norm_eps)

        not_eos = input_ids.ne(eos_id).unsqueeze(-1)
        if self.config.use_smear:
            prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
            x = x + self.smear_lag.to(x.dtype) * prev_x * not_eos.to(x.dtype)

        if self.config.bigram_vocab_size > 0:
            prev_ids = F.pad(input_ids[:, :-1], (1, 0), value=eos_id).masked_fill(input_ids.eq(eos_id), eos_id)
            pair_idx = ((prev_ids * 64513) ^ (input_ids * 92821)) % self.config.bigram_vocab_size
            pair_emb = _rms_norm(self.bigram_embed(pair_idx).to(x.dtype), self.config.rms_norm_eps)
            extra = _rms_norm(self.bigram_proj(pair_emb), self.config.rms_norm_eps)
            gate = torch.sigmoid(self.bigram_gate(x).float() - 1.5).to(x.dtype)
            x = x + extra * gate * not_eos.to(x.dtype)

        x0 = x
        v0: Optional[torch.Tensor] = None
        skips: list[torch.Tensor] = []
        z_loss_sum: Optional[torch.Tensor] = None
        aux_loss_sum: Optional[torch.Tensor] = None
        n_moe = 0
        n_layers = self.config.num_hidden_layers

        for i, layer in enumerate(self.layers):
            if self.config.use_unet_skips and i >= (n_layers - self.half_layers) and skips:
                skip_h = skips.pop()
                dec_idx = i - (n_layers - self.half_layers)
                x = x + self.unet_scales[dec_idx].to(x.dtype) * skip_h
            if self.config.use_x0_residual and i > 0:
                x = x + self.x0_lambdas[i - 1].to(x.dtype) * x0

            x, v_raw, z_loss, aux_loss = layer(x, cos, sin, doc_masks, v0=v0, attn_mask=attn_mask)
            if i == 0:
                v0 = v_raw
            if self.config.use_unet_skips and i < self.half_layers:
                skips.append(x)
            if z_loss is not None:
                z_loss_sum = z_loss if z_loss_sum is None else (z_loss_sum + z_loss)
                aux_loss_sum = aux_loss if aux_loss_sum is None else (aux_loss_sum + aux_loss)
                n_moe += 1

        h = self.norm(x)
        z_mean = (
            (z_loss_sum / n_moe)
            if (z_loss_sum is not None and n_moe > 0)
            else h.new_zeros((), dtype=torch.float32)
        )
        aux_mean = (
            (aux_loss_sum / n_moe)
            if (aux_loss_sum is not None and n_moe > 0)
            else h.new_zeros((), dtype=torch.float32)
        )

        copy_dist: Optional[torch.Tensor] = None
        copy_gate: Optional[torch.Tensor] = None
        if self.config.pointer_heads > 0:
            hp, dp = self.config.pointer_heads, self.config.pointer_dim
            q_p, before_p, curr_p = self.pointer_proj(h).chunk(3, dim=-1)
            # Clave en j = estado en j + estado previo a j (aislado en <eos> para no cruzar documentos)
            before_prev = F.pad(before_p[:, :-1], (0, 0, 1, 0)) * not_eos.to(h.dtype)
            key_p = curr_p + before_prev
            q_p = _rms_norm(q_p.view(b, t, hp, dp).transpose(1, 2), self.config.rms_norm_eps)
            key_p = _rms_norm(key_p.view(b, t, hp, dp).transpose(1, 2), self.config.rms_norm_eps)
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                score = (q_p.float() @ key_p.float().transpose(-2, -1)) * (dp ** -0.5) * self.pointer_temp.float()
                allowed = doc_causal.unsqueeze(1)
                copy_heads = score.masked_fill(~allowed, float("-inf")).softmax(dim=-1)
                mix = self.pointer_mix(h).float().softmax(dim=-1)  # (B, T, hp)
                copy_dist = (copy_heads * mix.transpose(1, 2).unsqueeze(-1)).sum(dim=1)  # (B, T, T)
                copy_gate = self.copy_gate(h).squeeze(-1).float() - 2.0  # (B, T)

        return h, copy_dist, copy_gate, z_mean, aux_mean


class _ChunkedLinearCEPerToken(torch.autograd.Function):
    """Cross-entropy lineal por bloques devolviendo pérdida por token (B, T) con softcap exacto.

    Compatible con mezcla exacta de puntero de copia sin materializar logits (B, T, V) en VRAM.
    """

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
        softcap: float,
    ) -> torch.Tensor:
        h_2d = h.reshape(-1, h.shape[-1])
        t_1d = targets.reshape(-1)
        n_tokens = t_1d.numel()
        compute_dtype = h_2d.dtype
        w_cast = weight.to(compute_dtype)

        ce_out = torch.empty(n_tokens, device=h.device, dtype=torch.float32)
        for i in range(0, n_tokens, chunk_size):
            j = min(i + chunk_size, n_tokens)
            logits_i = F.linear(h_2d[i:j], w_cast).float()
            if softcap > 0.0:
                logits_i = softcap * torch.tanh(logits_i / softcap)
            ce_out[i:j] = F.cross_entropy(logits_i, t_1d[i:j], reduction="none")

        ctx.save_for_backward(h, weight, targets)
        ctx.chunk_size = chunk_size
        ctx.softcap = softcap
        return ce_out.view(targets.shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        h, weight, targets = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        softcap = ctx.softcap
        h_2d = h.reshape(-1, h.shape[-1])
        t_1d = targets.reshape(-1)
        go_1d = grad_output.reshape(-1).float()
        n_tokens = t_1d.numel()
        compute_dtype = h_2d.dtype
        w_cast = weight.to(compute_dtype)

        grad_h = torch.empty_like(h_2d)
        grad_w = torch.zeros_like(weight, dtype=torch.float32)

        for i in range(0, n_tokens, chunk_size):
            j = min(i + chunk_size, n_tokens)
            h_i = h_2d[i:j]
            t_i = t_1d[i:j]
            raw_logits_i = F.linear(h_i, w_cast).float()
            if softcap > 0.0:
                th = torch.tanh(raw_logits_i / softcap)
                logits_i = softcap * th
            else:
                th = None
                logits_i = raw_logits_i
            probs_i = torch.softmax(logits_i, dim=-1)
            probs_i.scatter_add_(1, t_i.unsqueeze(1), probs_i.new_full((j - i, 1), -1.0))
            dlogits_f = probs_i * go_1d[i:j].unsqueeze(1)
            if th is not None:
                dlogits_f = dlogits_f * (1.0 - th * th)
            dlogits_i = dlogits_f.to(compute_dtype)
            grad_h[i:j] = dlogits_i @ w_cast
            grad_w.add_((dlogits_i.t() @ h_i).float())

        return grad_h.view_as(h), grad_w.to(weight.dtype), None, None, None


def chunked_linear_ce_per_token(
    h: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 4096,
    softcap: float = 0.0,
) -> torch.Tensor:
    if h.is_cuda and torch.is_autocast_enabled("cuda"):
        h = h.to(torch.get_autocast_dtype("cuda"))
    return _ChunkedLinearCEPerToken.apply(h, weight, targets, chunk_size, float(softcap))


def chunked_linear_cross_entropy(
    h: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 4096,
    softcap: float = 0.0,
) -> torch.Tensor:
    return chunked_linear_ce_per_token(h, weight, targets, chunk_size=chunk_size, softcap=softcap).mean()


def compute_mixture_nll(
    h: torch.Tensor,
    lm_head_weight: torch.Tensor,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    copy_dist: Optional[torch.Tensor],
    copy_gate: Optional[torch.Tensor],
    chunk_size: int = 4096,
    softcap: float = 0.0,
) -> torch.Tensor:
    """NLL exacta de la mezcla (1 - g) * P_vocab + g * P_copy sin materializar (B, T, V)."""
    if chunk_size > 0:
        ce = chunked_linear_ce_per_token(h, lm_head_weight, targets, chunk_size=chunk_size, softcap=softcap)
    else:
        logits = F.linear(h, lm_head_weight.to(h.dtype)).float()
        if softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").view_as(targets)

    if copy_dist is None or copy_gate is None:
        return ce.mean()

    hit = (copy_dist * (input_ids[:, None, :] == targets[:, :, None])).sum(dim=-1)
    nll = -torch.logaddexp(
        F.logsigmoid(-copy_gate) - ce,
        F.logsigmoid(copy_gate) + hit.clamp_min(1e-30).log(),
    )
    return nll.mean()


class GolfoMoEForCausalLM(PreTrainedModel):
    config_class = GolfoMoEConfig
    _supports_sdpa = True

    def __init__(self, config: GolfoMoEConfig, moe_backend: str = "auto"):
        if config.tie_word_embeddings:
            self._tied_weights_keys = ["lm_head.weight"]
        else:
            self._tied_weights_keys = []
        super().__init__(config)
        self.model = GolfoMoEModel(config, moe_backend=moe_backend)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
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
        if not self.config.tie_word_embeddings:
            nn.init.normal_(self.lm_head.weight, 0.0, 0.007)
        if hasattr(self.model, "smear_lag"):
            nn.init.zeros_(self.model.smear_lag)
        if hasattr(self.model, "bigram_embed"):
            nn.init.normal_(self.model.bigram_embed.weight, 0.0, std)
            nn.init.normal_(self.model.bigram_proj.weight, 0.0, std)
            nn.init.zeros_(self.model.bigram_gate.weight)
        if hasattr(self.model, "unet_scales"):
            nn.init.zeros_(self.model.unet_scales)
        if hasattr(self.model, "x0_lambdas"):
            nn.init.zeros_(self.model.x0_lambdas)
        if hasattr(self.model, "pointer_proj"):
            nn.init.normal_(self.model.pointer_proj.weight, 0.0, std)
            nn.init.constant_(self.model.pointer_temp, float(self.config.pointer_init_temp))
            nn.init.zeros_(self.model.pointer_mix.weight)
            nn.init.zeros_(self.model.copy_gate.weight)

        for layer in self.model.layers:
            if layer.use_conv:
                nn.init.zeros_(layer.conv_attn.weight)
                nn.init.zeros_(layer.conv_mlp.weight)
            for p in (layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight):
                nn.init.normal_(p, 0.0, std)
            nn.init.normal_(layer.self_attn.o_proj.weight, 0.0, res_std)
            if layer.self_attn.use_qk_norm:
                nn.init.constant_(layer.self_attn.q_gain, 1.5)
            if layer.self_attn.use_gated_attention:
                nn.init.zeros_(layer.self_attn.attn_gate.weight)
                nn.init.zeros_(layer.self_attn.attn_gate.bias)  # 2 * sigmoid(0) = 1.0
            if layer.self_attn.use_value_residual:
                nn.init.constant_(layer.self_attn.v_res_logit, -1.5)

            if isinstance(layer.mlp, GolfoSparseMoE):
                nn.init.normal_(layer.mlp.gate.weight, 0.0, 0.002)
                layer.mlp.gate.e_score_correction_bias.zero_()
                nn.init.normal_(layer.mlp.w_up, 0.0, std)
                nn.init.normal_(layer.mlp.w_down, 0.0, res_std)
                nn.init.normal_(layer.mlp.shared_experts.up_proj.weight, 0.0, std)
                nn.init.normal_(layer.mlp.shared_experts.down_proj.weight, 0.0, res_std)
            else:
                nn.init.normal_(layer.mlp.up_proj.weight, 0.0, std)
                nn.init.normal_(layer.mlp.down_proj.weight, 0.0, res_std)
        if self.config.tie_word_embeddings:
            self.tie_weights()

    def set_moe_backend(self, backend: str) -> None:
        for layer in self.model.layers:
            if isinstance(layer.mlp, GolfoSparseMoE):
                layer.mlp.moe_backend = backend

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = True,
        **kwargs,
    ):
        if attention_mask is not None and not bool(attention_mask[:, 0].all()):
            raise ValueError("GolfoMoEForCausalLM requiere relleno a la derecha (right padding).")

        h, copy_dist, copy_gate, _, _ = self.model(input_ids)
        logits = self.lm_head(h).float()
        cap = float(self.config.final_logit_softcap or 0.0)
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)

        if copy_dist is not None and copy_gate is not None:
            prob = logits.softmax(dim=-1) * torch.sigmoid(-copy_gate).unsqueeze(-1)
            prob.scatter_add_(
                -1,
                input_ids[:, None, :].expand_as(copy_dist),
                copy_dist * torch.sigmoid(copy_gate).unsqueeze(-1),
            )
            out_logits = prob.clamp_min(1e-38).log()
        else:
            out_logits = logits

        loss = None
        if labels is not None:
            if copy_dist is not None:
                loss = F.nll_loss(out_logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
            else:
                loss = F.cross_entropy(out_logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())

        if not return_dict:
            return (loss, out_logits) if loss is not None else (out_logits,)
        return CausalLMOutputWithPast(loss=loss, logits=out_logits)

    @torch.no_grad()
    def update_expert_biases(self, gamma: float, ddp_world_size: int = 1) -> dict[str, float]:
        max_ratios, min_ratios, entropies, dead_total, bias_max = [], [], [], 0, 0.0
        for layer in self.model.layers:
            if not isinstance(layer.mlp, GolfoSparseMoE):
                continue
            moe = layer.mlp
            load = moe._load_accum.clone()
            if ddp_world_size > 1 and torch.distributed.is_initialized():
                torch.distributed.all_reduce(load)

            total = load.sum().item()
            if total > 0:
                mean_load = load.mean()
                if gamma > 0.0:
                    err = mean_load - load
                    moe.gate.e_score_correction_bias.add_(gamma * torch.sign(err))
                    moe.gate.e_score_correction_bias.sub_(moe.gate.e_score_correction_bias.mean())
                ratios = load / (mean_load + 1e-9)
                max_ratios.append(ratios.max().item())
                min_ratios.append(ratios.min().item())
                dead_total += int((ratios < 0.05).sum().item())
                bias_max = max(bias_max, moe.gate.e_score_correction_bias.abs().max().item())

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


def count_params(model: GolfoMoEForCausalLM) -> dict[str, int]:
    """Cuenta parámetros únicos (respetando tying), activos por token y solo-matmul (sin lookups)."""
    cfg = model.config
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()

    inactive_routed = 0
    for layer in model.model.layers:
        if isinstance(layer.mlp, GolfoSparseMoE):
            per_expert = 2 * cfg.hidden_size * cfg.moe_intermediate_size
            inactive_routed += (cfg.n_routed_experts - cfg.num_experts_per_tok) * per_expert

    active = total - inactive_routed
    lookup_params = cfg.vocab_size * cfg.hidden_size if not cfg.tie_word_embeddings else 0
    if cfg.bigram_vocab_size > 0:
        lookup_params += cfg.bigram_vocab_size * cfg.bigram_dim
    active_matmul = active - lookup_params
    return {
        "totales": total,
        "activos": active,
        "activos_matmul": active_matmul,
        "inactivos_enrutados": inactive_routed,
        "tablas_lookup": lookup_params,
    }


def estimate_flops(
    cfg: GolfoMoEConfig,
    params: dict[str, int],
    tokens: int,
    steps: int = 0,
    optim_step_flops: int = 0,
) -> dict[str, int]:
    """Estima FLOPs estándar (6ND) y auditoría conservadora detallada (estilo PR #48/#108)."""
    t = cfg.max_position_embeddings
    d = cfg.hidden_size
    L = cfg.num_hidden_layers
    n_act = params["activos"]
    n_mm = params["activos_matmul"]

    flops_6nd = 6 * n_act * tokens
    flops_proyecciones = 6 * n_mm * tokens
    # Atención causal 6*(T+1)*d*L + recomputación Flash/SDPA 1*(T+1)*d*L
    attn_causal = 6 * (t + 1) * d * L * tokens
    attn_recompute = (t + 1) * d * L * tokens
    # Puntero causal de copia: producto QK^T en 4 cabezas × 32 (6 * T * hp * dp por token)
    ptr_flops = 6 * t * (cfg.pointer_heads * cfg.pointer_dim) * tokens if cfg.pointer_heads > 0 else 0
    # Reserva conservadora de operaciones escalares, normas, puertas, softmax, índices y EMA
    overhead = (256 * d * L + 64 * cfg.vocab_size + 32 * max(cfg.pointer_heads, 1) * t) * tokens
    optim_total = optim_step_flops * steps
    flops_detallados = flops_proyecciones + attn_causal + attn_recompute + ptr_flops + overhead + optim_total

    return {
        "flops_6nd": flops_6nd,
        "flops_proyecciones_activas": flops_proyecciones,
        "flops_atencion_causal": attn_causal,
        "flops_recomp_atencion": attn_recompute,
        "flops_puntero": ptr_flops,
        "flops_optimizador": optim_total,
        "flops_overhead_escalar": overhead,
        "flops_analiticos_causal": flops_6nd + attn_causal,
        "flops_detallados_estrictos": flops_detallados,
    }


def save_checkpoint(
    model: GolfoMoEForCausalLM,
    out_dir: Path,
    tokenizer_json: Path,
    dtype: torch.dtype | None = torch.bfloat16,
) -> None:
    """Guarda un checkpoint 100 % autocontenido en safetensors + código auto_map + tokenizador oficial."""
    from transformers import PreTrainedTokenizerFast

    out_dir.mkdir(parents=True, exist_ok=True)
    copy_model = GolfoMoEForCausalLM(model.config, moe_backend="auto")
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    copy_model.load_state_dict(sd, strict=True)
    if copy_model.config.tie_word_embeddings:
        copy_model.tie_weights()

    if dtype is not None:
        copy_model = copy_model.to(dtype=dtype)
        for layer in copy_model.model.layers:
            if isinstance(layer.mlp, GolfoSparseMoE):
                layer.mlp.gate.e_score_correction_bias.data = layer.mlp.gate.e_score_correction_bias.data.float()

    copy_model.save_pretrained(out_dir, safe_serialization=True)

    src_dir = Path(__file__).resolve().parent
    for fname in ("configuration_golfo_moe.py", "modeling_golfo_moe.py"):
        shutil.copyfile(src_dir / fname, out_dir / fname)

    PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_json),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out_dir)


GolfoMoEConfig.register_for_auto_class()
GolfoMoEForCausalLM.register_for_auto_class("AutoModelForCausalLM")
