"""Arquitectura MoE compacta con 6 variantes de router (R0, R1, R2, R3a, R3b, R4).

Diseñada para:
- Máxima velocidad en GPU NVIDIA A100 (SM80) mediante dispatch vectorizado con torch.bmm BF16.
- Causalidad estricta (PR #149): future_diff == 0.0, aislamiento intra-documento en <eos>,
  e independencia entre filas del lote.
- Compatibilidad directa con Hugging Face (AutoModelForCausalLM, trust_remote_code=True) y lm_eval.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_moe_router import MoERouterConfig
except ImportError:
    from configuration_moe_router import MoERouterConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * self.weight


def compute_doc_ids_and_pos(
    input_ids: torch.Tensor, eos_token_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calcula doc_id y posición local reiniciada tras cada <eos> de forma 100% causal.

    El token <eos> cierra el documento actual; el token inmediatamente posterior inicia un nuevo
    documento con pos = 0. Esto evita fugas entre documentos empaquetados en la misma fila.
    """
    bsz, seqlen = input_ids.shape
    device = input_ids.device
    is_eos = input_ids == eos_token_id
    # El documento cambia en la posición t+1 después de un <eos> en t.
    new_doc = torch.zeros_like(is_eos)
    if seqlen > 1:
        new_doc[:, 1:] = is_eos[:, :-1]
    doc_ids = new_doc.to(torch.int64).cumsum(dim=1)  # [B, T]
    # Posición local dentro de cada documento (100% vectorizado y causal)
    t_idx = torch.arange(seqlen, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
    # Donde empieza un documento nuevo, el inicio es t_idx; en el resto, propagamos con cummax
    doc_start = torch.where(new_doc | (t_idx == 0), t_idx, torch.zeros_like(t_idx))
    doc_start = doc_start.cummax(dim=1).values
    local_pos = t_idx - doc_start
    return doc_ids, local_pos


def build_rope_freqs(
    max_len: int, head_dim: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [B, 1, T, D]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


class CausalGQAAttention(nn.Module):
    def __init__(self, config: MoERouterConfig):
        super().__init__()
        self.d = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv = config.num_key_value_heads
        self.head_dim = self.d // self.n_heads
        assert self.d % self.n_heads == 0 and self.n_heads % self.n_kv == 0
        self.n_rep = self.n_heads // self.n_kv

        self.q_proj = nn.Linear(self.d, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.n_kv, self.head_dim).transpose(1, 2)

        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d)
        return self.o_proj(out)


def _ternary_absmean_ste(
    w: torch.Tensor,
    tequila_lambda: float = 1e-2,
    qapt_lambda: float = 1.0,
    training: bool = True,
    return_zero_frac: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, float]:
    """Cuantización ternaria BitNet b1.58 {-α, 0, +α} + Continual QAPT + Tequila (receta H1 #171)."""
    if qapt_lambda <= 0.0:
        return w, None, 0.0
    w_f = w.float()
    gamma = w_f.abs().mean(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
    q_int = (w_f / gamma).round().clamp(-1.0, 1.0)
    w_q = q_int * gamma
    if (not training) and qapt_lambda >= 1.0 - 1e-6:
        # Sin cancelación flotante w + (w_q - w): estrictamente {-α, 0, +α} en eval/export
        w_ste = w_q.to(w.dtype)
    else:
        w_target = w_q if qapt_lambda >= 1.0 - 1e-6 else ((1.0 - qapt_lambda) * w_f + qapt_lambda * w_q)
        w_ste = (w_f + (w_target - w_f).detach()).to(w.dtype)
    dead_mask = (q_int == 0.0).to(w_f.dtype)
    teq_bias = (
        (qapt_lambda * tequila_lambda) * (w_f * dead_mask).sum(dim=1)
        if tequila_lambda > 0.0
        else None
    )
    zero_frac = float(dead_mask.mean().item()) if return_zero_frac else 0.0
    return w_ste, teq_bias, zero_frac


def _dispatch_experts_grouped_mm(
    x_flat: torch.Tensor,
    token_idx: torch.Tensor,
    expert_idx: torch.Tensor,
    weights: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    bias_up: torch.Tensor | None = None,
    bias_down: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch cero-padding con F.grouped_mm en BF16 (nativo y ultrarrápido en A100 PyTorch 2.14+)."""
    num_tokens, d = x_flat.shape
    num_experts = w_up.shape[0]
    if token_idx.numel() == 0:
        return torch.zeros_like(x_flat)

    order = torch.argsort(expert_idx, stable=True)
    e_sorted = expert_idx[order]
    t_sorted = token_idx[order]
    w_sorted = weights[order].to(torch.bfloat16)

    counts = torch.bincount(e_sorted, minlength=num_experts)
    offs = counts.cumsum(0, dtype=torch.int32)

    x_sorted = x_flat[t_sorted].to(torch.bfloat16).contiguous()
    h = F.grouped_mm(x_sorted, w_up.to(torch.bfloat16), offs=offs)
    if bias_up is not None:
        h = h + bias_up.to(torch.bfloat16)[e_sorted]
    h = F.relu(h)
    h = h * h
    y_sorted = F.grouped_mm(h, w_down.to(torch.bfloat16), offs=offs)
    if bias_down is not None:
        y_sorted = y_sorted + bias_down.to(torch.bfloat16)[e_sorted]
    y_sorted = (y_sorted * w_sorted.unsqueeze(-1)).float()

    out = torch.zeros((num_tokens, d), device=x_flat.device, dtype=torch.float32)
    out.index_add_(0, t_sorted, y_sorted)
    return out.to(x_flat.dtype)


def _dispatch_experts_bmm(
    x_flat: torch.Tensor,
    token_idx: torch.Tensor,
    expert_idx: torch.Tensor,
    weights: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    bias_up: torch.Tensor | None = None,
    bias_down: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ejecuta todos los expertos en paralelo con dos torch.bmm (SM80-friendly, sin bucle Python).

    x_flat: [N, D]
    token_idx, expert_idx: [M] (long)
    weights: [M] (float32 o dtype de x_flat)
    w_up: [E, D, D_exp], w_down: [E, D_exp, D]
    """
    num_tokens, d = x_flat.shape
    num_experts = w_up.shape[0]
    dtype = x_flat.dtype
    device = x_flat.device

    if token_idx.numel() == 0:
        return torch.zeros_like(x_flat)

    # Ordenamos asignaciones por experto
    order = torch.argsort(expert_idx, stable=True)
    e_sorted = expert_idx[order]
    t_sorted = token_idx[order]
    w_sorted = weights[order].to(dtype)

    counts = torch.bincount(e_sorted, minlength=num_experts)
    c_max = int(counts.max().item())
    if c_max == 0:
        return torch.zeros_like(x_flat)

    # Posición intra-experto de cada elemento ordenado (0 .. counts[e]-1)
    starts = counts.cumsum(0) - counts
    pos_in_exp = torch.arange(e_sorted.numel(), device=device, dtype=torch.long) - starts[e_sorted]

    # Empaquetado en [E, c_max, D]
    x_buf = torch.zeros((num_experts, c_max, d), device=device, dtype=dtype)
    x_buf[e_sorted, pos_in_exp] = x_flat[t_sorted]

    # Dos BMMs fusionados sobre todos los expertos a la vez (ReLU^2)
    h = torch.bmm(x_buf, w_up.to(dtype))
    if bias_up is not None:
        h = h + bias_up.to(dtype).unsqueeze(1)
    h = F.relu(h)
    h = h * h
    y_buf = torch.bmm(h, w_down.to(dtype))
    if bias_down is not None:
        y_buf = y_buf + bias_down.to(dtype).unsqueeze(1)

    # Recogemos y ponderamos solo las entradas reales (las rellenas con 0 no se tocan)
    y_sorted = y_buf[e_sorted, pos_in_exp] * w_sorted.unsqueeze(-1)

    out = torch.zeros((num_tokens, d), device=device, dtype=torch.float32)
    out.index_add_(0, t_sorted, y_sorted.float())
    return out.to(dtype)


def _dispatch_experts_exact_fp32(
    x_flat: torch.Tensor,
    token_idx: torch.Tensor,
    expert_idx: torch.Tensor,
    weights: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    bias_up: torch.Tensor | None = None,
    bias_down: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ruta determinista FP32 por experto (garantiza batch_diff ~ 0 en eval / PR #149)."""
    num_tokens, d = x_flat.shape
    num_experts = w_up.shape[0]
    out = torch.zeros((num_tokens, d), device=x_flat.device, dtype=torch.float32)
    if token_idx.numel() == 0:
        return out.to(x_flat.dtype)

    x_f = x_flat.float()
    w_up_f = w_up.float()
    w_down_f = w_down.float()
    w_f = weights.float()
    b_up_f = bias_up.float() if bias_up is not None else None
    b_down_f = bias_down.float() if bias_down is not None else None

    # Agrupación por experto sin padding variable dependiente del lote
    order = torch.argsort(expert_idx, stable=True)
    e_sorted = expert_idx[order]
    t_sorted = token_idx[order]
    w_sorted = w_f[order]
    counts = torch.bincount(e_sorted, minlength=num_experts).tolist()
    offset = 0
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        ts = t_sorted[offset : offset + cnt]
        ws = w_sorted[offset : offset + cnt]
        pre = x_f[ts] @ w_up_f[e]
        if b_up_f is not None:
            pre = pre + b_up_f[e]
        h = F.relu(pre)
        y = (h * h) @ w_down_f[e]
        if b_down_f is not None:
            y = y + b_down_f[e]
        out.index_add_(0, ts, y * ws.unsqueeze(-1))
        offset += cnt
    return out.to(x_flat.dtype)


class MoERouterLayer(nn.Module):
    """Capa FFN MoE con 1 experto compartido + E expertos enrutados + router configurable."""

    def __init__(self, config: MoERouterConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.d = config.hidden_size
        self.E = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.d_exp = config.expert_intermediate_size
        self.d_sh = config.shared_intermediate_size
        self.router_type = config.router_type
        self.bias_update_rate = config.bias_update_rate
        self.aux_loss_coef = config.aux_loss_coef

        # Experto compartido (ReLU^2)
        self.shared_up = nn.Linear(self.d, self.d_sh, bias=False)
        self.shared_down = nn.Linear(self.d_sh, self.d, bias=False)

        # Banco de E expertos enrutados (tensores 3D para NorMuon 3D + BMM/grouped_mm)
        # En r7_overlap_null: 2*E bloques de anchura d_exp//2 con solapamiento circular del 50 % (mismos params exactos)
        self.is_overlap = self.router_type == "r7_overlap_null"
        self.is_ternary_experts = self.router_type == "r9_ternary_experts_null"
        self.tequila_lambda = config.tequila_lambda
        self.qapt_lambda: float = 1.0  # 1.0 por defecto -> eval/from_pretrained siempre 100% ternario puro
        if self.is_overlap:
            assert self.d_exp % 2 == 0, "expert_intermediate_size debe ser par para r7_overlap_null"
            self.E_eff = 2 * self.E
            self.w_up = nn.Parameter(torch.empty(self.E_eff, self.d, self.d_exp // 2))
            self.w_down = nn.Parameter(torch.empty(self.E_eff, self.d_exp // 2, self.d))
        else:
            self.E_eff = self.E
            self.w_up = nn.Parameter(torch.empty(self.E, self.d, self.d_exp))
            self.w_down = nn.Parameter(torch.empty(self.E, self.d_exp, self.d))

        # Sesgo de balanceo aux-loss-free (DeepSeek-V3), mantenido en FP32
        self.register_buffer("expert_bias", torch.zeros(self.E_eff, dtype=torch.float32))

        # --- Componentes específicos del router ---
        if self.router_type == "r0_baseline":
            self.router = nn.Linear(self.d, self.E, bias=False)

        elif self.router_type == "r1_recurrent":
            rdim = config.recurrent_dim
            self.r1_in = nn.Linear(self.d, rdim, bias=False)
            self.r1_gru = nn.GRUCell(rdim, rdim)
            self.r1_out = nn.Linear(rdim, self.E, bias=False)
            self.r1_res_alpha = nn.Parameter(torch.tensor(-2.0))  # sigmoid(-2) ~ 0.12

        elif self.router_type == "r2_cosine":
            pdim = config.cosine_proj_dim
            self.r2_proj = nn.Linear(self.d, pdim, bias=False)
            self.r2_prototypes = nn.Parameter(torch.empty(self.E, pdim))
            self.r2_log_temp = nn.Parameter(torch.tensor(math.log(config.cosine_init_temp)))
            self.r2_max_log_temp = math.log(config.cosine_max_temp)
            self.r2_ortho_coef = config.cosine_ortho_coef

        elif self.router_type == "r3a_remoe":
            self.router = nn.Linear(self.d, self.E, bias=True)
            self.remoe_init_bias = config.remoe_init_bias
            self.remoe_l1_alpha = config.remoe_l1_alpha
            self.remoe_k_cap = config.remoe_k_cap
            self.register_buffer("remoe_lambda", torch.tensor(config.remoe_l1_init, dtype=torch.float32))

        elif self.router_type in (
            "r3b_null",
            "r5a_null_wide",
            "r5b_null_conv",
            "r5c_null_reslogit",
            "r5d_null_cosine",
            "r6a_global_null_top7",
            "r6b_global_null_top8",
            "r7_overlap_null",
            "r8_bayes_null",
            "r9_ternary_experts_null",
        ):
            if self.router_type == "r5a_null_wide":
                self.E_null = config.wide_num_null_experts
                self.null_top_k = config.wide_null_top_k
            elif self.router_type == "r7_overlap_null":
                self.E_null = 2 * config.num_null_experts
                self.null_top_k = config.global_null_top_k_8
            elif self.router_type in ("r6b_global_null_top8", "r8_bayes_null", "r9_ternary_experts_null"):
                self.E_null = config.num_null_experts
                self.null_top_k = config.global_null_top_k_8
            else:
                self.E_null = config.num_null_experts
                self.null_top_k = config.null_top_k
            self.is_global_null = self.router_type in (
                "r6a_global_null_top7",
                "r6b_global_null_top8",
                "r7_overlap_null",
                "r8_bayes_null",
                "r9_ternary_experts_null",
            )
            self.null_bias_lr = config.null_bias_lr
            self.router = nn.Linear(self.d, self.E_eff + self.E_null, bias=False)
            self.register_buffer("null_bias", torch.tensor(0.0, dtype=torch.float32))

            if self.router_type == "r5b_null_conv" and self.layer_idx >= 1:
                cdim = config.context_dim
                kconv = config.context_conv_kernel
                self.r5_down = nn.Linear(self.d, cdim, bias=False)
                self.r5_conv_w = nn.Parameter(torch.empty(cdim, kconv))
                self.r5_gamma = nn.Parameter(torch.tensor(0.1))
                self.r5_ctx_out = nn.Linear(cdim, self.E_eff + self.E_null, bias=False)
                self.r5_kconv = kconv
            elif self.router_type == "r5c_null_reslogit" and self.layer_idx >= 1:
                self.r5_res_alpha = nn.Parameter(torch.tensor(0.0))
            elif self.router_type == "r5d_null_cosine":
                self.r5_log_temp = nn.Parameter(torch.tensor(math.log(config.full_cosine_init_temp)))
                self.r5_max_log_temp = math.log(config.full_cosine_max_temp)
                self.r5_ortho_coef = config.full_cosine_ortho_coef
            elif self.router_type == "r8_bayes_null":
                # Cabeza de precisión epistémica + factor de persistencia bayesiana cross-layer
                self.r8_log_prec = nn.Linear(self.d, self.E_eff + self.E_null, bias=True)
                self.r8_ts_scale = config.bayes_ts_scale
                self.r8_kl_coef = config.bayes_kl_coef
                if self.layer_idx >= 1:
                    self.r8_decay_logit = nn.Parameter(torch.tensor(-1.5))  # sigmoid(-1.5) ~ 0.18

        elif self.router_type == "r4_context":
            cdim = config.context_dim
            kconv = config.context_conv_kernel
            self.router = nn.Linear(self.d, self.E, bias=False)
            self.r4_down = nn.Linear(self.d, cdim, bias=False)
            self.r4_conv_w = nn.Parameter(torch.empty(cdim, kconv))  # depthwise causal conv manual sin fuga <eos>
            self.r4_ema_logit = nn.Parameter(torch.full((cdim,), 2.2))  # sigmoid(2.2) ~ 0.90
            self.r4_gamma_conv = nn.Parameter(torch.tensor(0.1))
            self.r4_gamma_ema = nn.Parameter(torch.tensor(0.1))
            self.r4_ctx_out = nn.Linear(cdim, self.E, bias=False)
            self.r4_kconv = kconv
        else:
            raise ValueError(f"router_type desconocido: {self.router_type}")

        # Últimas métricas de diagnóstico (solo se capturan cuando capture_diag=True para 0 syncs en train)
        self.capture_diag: bool = False
        self.last_diag: dict[str, float] = {}
        self._reset_parameters(config.num_hidden_layers)

    def _reset_parameters(self, num_layers: int) -> None:
        std = 0.02
        down_std = std / math.sqrt(2.0 * num_layers)
        nn.init.normal_(self.shared_up.weight, 0.0, std)
        nn.init.normal_(self.shared_down.weight, 0.0, down_std)
        nn.init.normal_(self.w_up, 0.0, std)
        nn.init.normal_(self.w_down, 0.0, down_std)

        if hasattr(self, "router"):
            if self.router_type == "r3a_remoe":
                # Escala invariante a d: z ~ N(b0, 0.1^2); con p = k/E, b0 fija k_inicial ~ top_k
                r_std = 0.1 / math.sqrt(self.d)
                nn.init.normal_(self.router.weight, 0.0, r_std)
                # Cuantil normal aproximado para p = top_k / E
                p_act = max(0.01, min(0.49, self.top_k / float(self.E)))
                # Aproximación Beasley-Springer / normal inversa (exacta a ~0.01)
                t_val = math.sqrt(-2.0 * math.log(p_act))
                z_q = t_val - (2.515517 + 0.802853 * t_val + 0.010328 * t_val * t_val) / (
                    1.0 + 1.432788 * t_val + 0.189269 * t_val * t_val + 0.001308 * t_val**3
                )
                nn.init.constant_(self.router.bias, -0.1 * z_q)
            else:
                nn.init.normal_(self.router.weight, 0.0, std)
                if self.router.bias is not None:
                    nn.init.zeros_(self.router.bias)
        if self.router_type == "r1_recurrent":
            nn.init.normal_(self.r1_in.weight, 0.0, std)
            nn.init.normal_(self.r1_out.weight, 0.0, std)
            for name, p in self.r1_gru.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(p, gain=0.5)
                elif "bias" in name:
                    nn.init.zeros_(p)
        elif self.router_type == "r2_cosine":
            nn.init.normal_(self.r2_proj.weight, 0.0, std)
            # Inicialización casi ortogonal para aprovechar S^(d_p-1) desde el paso 0
            nn.init.orthogonal_(self.r2_prototypes)
        elif self.router_type == "r4_context":
            nn.init.normal_(self.r4_down.weight, 0.0, std)
            nn.init.normal_(self.r4_conv_w, 0.0, 0.05)
            nn.init.zeros_(self.r4_ctx_out.weight)  # empieza exactamente en R0 y abre señal gradualmente
        elif self.router_type == "r5b_null_conv" and self.layer_idx >= 1:
            nn.init.normal_(self.r5_down.weight, 0.0, std)
            nn.init.normal_(self.r5_conv_w, 0.0, 0.05)
            nn.init.zeros_(self.r5_ctx_out.weight)  # arranca suavemente desde R3b
        elif self.router_type == "r5d_null_cosine":
            # Inicialización ortogonal para los E expertos reales sobre S^(d-1)
            nn.init.orthogonal_(self.router.weight[: self.E])
            nn.init.normal_(self.router.weight[self.E :], 0.0, 1.0 / math.sqrt(self.d))
        elif self.router_type == "r8_bayes_null":
            nn.init.normal_(self.r8_log_prec.weight, 0.0, 0.01)
            nn.init.zeros_(self.r8_log_prec.bias)

    def _compute_r4_context(self, x_f: torch.Tensor, doc_ids: torch.Tensor) -> torch.Tensor:
        """CausalConv_k + DocEMA estrictamente reiniciados en fronteras <eos> (doc_ids)."""
        bsz, seqlen, _ = x_f.shape
        u = F.linear(x_f, self.r4_down.weight.float())  # [B, T, C]

        # 1) Depthwise Causal Conv1d fuera de lugar (100% autograd/compile safe) con máscara de documento
        w_conv = self.r4_conv_w.float()  # [C, K]
        conv_out = u * w_conv[:, 0].view(1, 1, -1)
        for lag in range(1, self.r4_kconv):
            if lag < seqlen:
                same_doc = (doc_ids[:, lag:] == doc_ids[:, :-lag]).unsqueeze(-1).float()
                shifted = F.pad(u[:, :-lag] * same_doc, (0, 0, lag, 0))
                conv_out = conv_out + shifted * w_conv[:, lag].view(1, 1, -1)

        # 2) DocEMA causal paralelo por documento vía matriz triangular inferior [B, T, T]
        # Decay medio aprendido por canal -> para paralelismo ultrarrápido usamos 4 cabezas o decay escalar
        # Promedio por grupos de canales (4 escalas de memoria: corta a larga)
        betas = torch.sigmoid(self.r4_ema_logit.float()).clamp(0.5, 0.995)  # [C]
        # Reducimos a 4 grupos de escala (C/4 canales cada uno) -> solo 4 matmuls [B, T, T] @ [B, T, C/4]
        n_groups = 4
        c_per = u.shape[-1] // n_groups
        group_betas = betas.view(n_groups, c_per).mean(dim=-1)  # [4]

        t_idx = torch.arange(seqlen, device=x_f.device)
        diff = t_idx.unsqueeze(1) - t_idx.unsqueeze(0)  # [T, T], diff[t, s] = t - s
        causal_mask = diff >= 0  # [T, T]
        same_doc_mat = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, T, T]
        valid = same_doc_mat & causal_mask.unsqueeze(0)  # [B, T, T]
        diff_clamped = diff.clamp(min=0).float()  # [T, T]

        u_groups = u.view(bsz, seqlen, n_groups, c_per)
        compute_dtype = torch.bfloat16 if (torch.is_autocast_enabled() and x_f.is_cuda) else torch.float32
        u_groups_c = u_groups.to(compute_dtype)
        ema_parts = []
        for g_idx in range(n_groups):
            b_val = group_betas[g_idx]
            log_b = torch.log(b_val)
            weights_mat = torch.exp(diff_clamped * log_b).unsqueeze(0) * valid.float()  # [B, T, T]
            denom = weights_mat.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            weights_mat = (weights_mat / denom).to(compute_dtype)
            ema_g = torch.bmm(weights_mat, u_groups_c[:, :, g_idx, :]).float()  # [B, T, c_per]
            ema_parts.append(ema_g)
        ema_out = torch.cat(ema_parts, dim=-1)  # [B, T, C]

        ctx = self.r4_gamma_conv.float() * conv_out + self.r4_gamma_ema.float() * ema_out
        return F.linear(ctx, self.r4_ctx_out.weight.float())

    def _update_expert_bias(self, load_frac: torch.Tensor) -> None:
        if not self.training or self.bias_update_rate <= 0.0:
            return
        with torch.no_grad():
            target = 1.0 / self.E_eff
            err = target - load_frac
            self.expert_bias.add_(self.bias_update_rate * err.sign())
            # Centrado a media cero (lección crítica de PR #245)
            self.expert_bias.sub_(self.expert_bias.mean())

    def _record_diag(
        self,
        probs_e: torch.Tensor,
        counts_e: torch.Tensor,
        k_per_token: torch.Tensor,
        router_weight: torch.Tensor,
        extra: dict[str, float] | None = None,
    ) -> None:
        if not self.capture_diag:
            return
        with torch.no_grad():
            total_assign = counts_e.sum().clamp(min=1.0)
            load_frac = counts_e / total_assign
            target = 1.0 / self.E_eff
            load_cv = (load_frac.std() / target).item()
            dead = float((load_frac < 0.05 * target).sum().item())

            p_norm = probs_e / probs_e.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            ent = -(p_norm * p_norm.clamp(min=1e-8).log()).sum(dim=-1).mean() / math.log(self.E_eff)

            diag = {
                "entropy": float(ent.item()),
                "load_cv": float(load_cv),
                "dead_experts": dead,
                "k_mean": float(k_per_token.float().mean().item()),
                "k_std": float(k_per_token.float().std().item()),
                "max_w": float(router_weight.detach().abs().max().item()),
            }
            if extra:
                diag.update(extra)
            self.last_diag = diag

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor,
        r_state: torch.Tensor | None = None,
        prev_logits: torch.Tensor | None = None,
        global_null_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Devuelve (y, aux_loss, new_r_state, new_logits, topk_mask_for_jaccard)."""
        bsz, seqlen, d = x.shape
        n_tok = bsz * seqlen
        x_flat = x.reshape(n_tok, d)
        x_f = x.float()
        x_flat_f = x_flat.float()

        # 1) Experto compartido (siempre activo)
        sh_h = F.relu(self.shared_up(x))
        y_shared = self.shared_down(sh_h * sh_h)

        aux_loss = x_flat_f.new_zeros(())
        new_r_state = r_state
        new_logits = prev_logits

        # 2) Enrutamiento según router_type
        if self.router_type in ("r0_baseline", "r1_recurrent", "r2_cosine", "r4_context"):
            if self.router_type == "r0_baseline":
                logits = F.linear(x_flat_f, self.router.weight.float())
                rw = self.router.weight
            elif self.router_type == "r1_recurrent":
                r_in = F.linear(x_flat_f, self.r1_in.weight.float())
                if r_state is None:
                    r_state = torch.zeros_like(r_in)
                new_r_state = self.r1_gru(r_in, r_state)
                logits = F.linear(new_r_state, self.r1_out.weight.float())
                if prev_logits is not None:
                    alpha = torch.sigmoid(self.r1_res_alpha.float())
                    logits = logits + alpha * prev_logits
                new_logits = logits
                rw = self.r1_out.weight
            elif self.router_type == "r2_cosine":
                u = F.linear(x_flat_f, self.r2_proj.weight.float())  # [N, P]
                e_mat = self.r2_prototypes.float()  # [E, P]
                # Perturbed Cosine Router: ruido pequeño positivo en la norma durante entreno
                if self.training:
                    eps_u = torch.empty((u.shape[0], 1), device=u.device, dtype=torch.float32).uniform_(1e-3, 1e-2)
                    eps_e = torch.empty((e_mat.shape[0], 1), device=e_mat.device, dtype=torch.float32).uniform_(1e-3, 1e-2)
                else:
                    eps_u = 1e-6
                    eps_e = 1e-6
                u_norm = u / torch.sqrt(u.pow(2).sum(dim=-1, keepdim=True) + eps_u)
                e_norm = e_mat / torch.sqrt(e_mat.pow(2).sum(dim=-1, keepdim=True) + eps_e)
                temp = torch.exp(self.r2_log_temp.float().clamp(min=0.0, max=self.r2_max_log_temp))
                logits = temp * (u_norm @ e_norm.t())
                # Penalización suave de ortogonalidad entre prototipos de expertos
                gram = e_norm @ e_norm.t()
                eye = torch.eye(self.E, device=gram.device, dtype=gram.dtype)
                aux_loss = aux_loss + self.r2_ortho_coef * (gram - eye).pow(2).sum() / self.E
                rw = self.r2_prototypes
            else:  # r4_context
                base_logits = F.linear(x_flat_f, self.router.weight.float())
                ctx_logits = self._compute_r4_context(x_f, doc_ids).reshape(n_tok, self.E)
                logits = base_logits + ctx_logits
                rw = self.router.weight

            probs = torch.sigmoid(logits)
            scores = probs + self.expert_bias.unsqueeze(0)
            topk_idx = scores.topk(self.top_k, dim=-1).indices  # [N, K]
            topk_w = probs.gather(-1, topk_idx)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            # Balanceo aux-loss-free + aux suave
            counts_e = torch.bincount(topk_idx.reshape(-1), minlength=self.E).float()
            load_frac = counts_e / counts_e.sum().clamp(min=1.0)
            self._update_expert_bias(load_frac)
            if self.aux_loss_coef > 0.0:
                p_mean = (probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)).mean(dim=0)
                aux_loss = aux_loss + self.aux_loss_coef * self.E * (load_frac.detach() * p_mean).sum()

            tok_idx = torch.arange(n_tok, device=x.device, dtype=torch.long).unsqueeze(1).expand(-1, self.top_k).reshape(-1)
            exp_idx = topk_idx.reshape(-1)
            flat_w = topk_w.reshape(-1)

            k_per_tok = torch.full((n_tok,), self.top_k, device=x.device, dtype=torch.float32)
            extra = {}
            if self.capture_diag:
                if self.router_type == "r1_recurrent":
                    extra["res_alpha"] = float(torch.sigmoid(self.r1_res_alpha).item())
                elif self.router_type == "r2_cosine":
                    extra["temp"] = float(torch.exp(self.r2_log_temp.clamp(min=0.0, max=self.r2_max_log_temp)).item())
                elif self.router_type == "r4_context":
                    extra["gamma_conv"] = float(self.r4_gamma_conv.item())
                    extra["gamma_ema"] = float(self.r4_gamma_ema.item())
            self._record_diag(probs, counts_e, k_per_tok, rw, extra)

            sel_mask = None
            if self.capture_diag:
                sel_mask = torch.zeros((n_tok, self.E), device=x.device, dtype=torch.bool)
                sel_mask.scatter_(1, topk_idx, True)

        elif self.router_type == "r3a_remoe":
            # ReMoE (ICLR 2025): ReLU routing 100% diferenciable + L1 ponderado por carga
            logits = F.linear(x_flat_f, self.router.weight.float(), self.router.bias.float())
            gates = F.relu(logits)  # [N, E]
            active_mask = gates > 0.0

            # Seguridad: si un token en pasos tempranos activa > k_cap expertos, recortamos a top-k_cap
            # conservando exactamente los valores ReLU (en régimen normal cap_hit ~ 0%)
            k_raw = active_mask.sum(dim=-1)  # [N]
            cap_hit = float((k_raw > self.remoe_k_cap).float().mean().item())
            if int(k_raw.max().item()) > self.remoe_k_cap:
                top_vals, top_idx = gates.topk(self.remoe_k_cap, dim=-1)
                capped = torch.zeros_like(gates)
                capped.scatter_(1, top_idx, top_vals)
                gates_used = capped
                active_used = gates_used > 0.0
            else:
                gates_used = gates
                active_used = active_mask

            # Normalización suave anti-explosión: g / (sum(g) + 0.5) -> si k=0, salida exacta 0
            denom = gates_used.sum(dim=-1, keepdim=True) + 0.5
            gates_norm = gates_used / denom

            nz = active_used.nonzero(as_tuple=False)  # [M, 2] -> (token, expert)
            tok_idx = nz[:, 0]
            exp_idx = nz[:, 1]
            flat_w = gates_norm[tok_idx, exp_idx]

            # Regularización L1 ponderada por carga (ReMoE eq. 6): controla k_medio y balanceo a la vez
            counts_e = active_used.sum(dim=0).float()  # [E]
            k_per_tok = active_used.sum(dim=-1).float()  # [N]
            k_mean = k_per_tok.mean()
            f_e = counts_e / float(n_tok)  # fracción de tokens que activan e
            # Ponderación por carga relativa (E / k_target) * f_e
            load_weight = (self.E / float(self.top_k)) * f_e.detach().clamp(min=0.1 * self.top_k / self.E)
            g_mean = gates.mean(dim=0)
            lam = self.remoe_lambda.clone()
            aux_loss = aux_loss + lam * (load_weight * g_mean).sum()

            # Controlador multiplicativo online de lambda_l1 (100% en GPU sin .item() sync)
            if self.training:
                with torch.no_grad():
                    up = torch.tensor(1.0 + self.remoe_l1_alpha, device=self.remoe_lambda.device)
                    dn = torch.tensor(1.0 - self.remoe_l1_alpha, device=self.remoe_lambda.device)
                    factor = torch.where(k_mean > float(self.top_k), up, dn)
                    self.remoe_lambda.mul_(factor).clamp_(1e-5, 2.0)

            extra = (
                {"remoe_lambda": float(self.remoe_lambda.item()), "cap_hit": cap_hit}
                if self.capture_diag
                else None
            )
            self._record_diag(
                gates.clamp(min=0.0) + 1e-8,
                counts_e,
                k_per_tok,
                self.router.weight,
                extra,
            )
            sel_mask = active_used if self.capture_diag else None

        else:  # r3b_null, Wave 2 (r5*), Global Null (r6*), Overlap (r7), Bayes (r8), Ternary Experts (r9)
            bayes_var_post = None
            if self.router_type == "r5d_null_cosine":
                w_all = self.router.weight.float()  # [E_eff + E_null, D]
                if self.training:
                    eps_u = torch.empty((x_flat_f.shape[0], 1), device=x_flat_f.device, dtype=torch.float32).uniform_(1e-3, 1e-2)
                    eps_w = torch.empty((w_all.shape[0], 1), device=w_all.device, dtype=torch.float32).uniform_(1e-3, 1e-2)
                else:
                    eps_u = 1e-6
                    eps_w = 1e-6
                u_norm = x_flat_f / torch.sqrt(x_flat_f.pow(2).sum(dim=-1, keepdim=True) + eps_u)
                w_norm = w_all / torch.sqrt(w_all.pow(2).sum(dim=-1, keepdim=True) + eps_w)
                temp = torch.exp(self.r5_log_temp.float().clamp(min=math.log(2.0), max=self.r5_max_log_temp))
                logits = temp * (u_norm @ w_norm.t())
                # Ortogonalidad suave SOLO entre los E expertos reales (los nulos quedan libres)
                w_real = w_norm[: self.E_eff]
                gram = w_real @ w_real.t()
                eye = torch.eye(self.E_eff, device=gram.device, dtype=gram.dtype)
                aux_loss = aux_loss + self.r5_ortho_coef * (gram - eye).pow(2).sum() / self.E_eff
                probs = torch.sigmoid(logits)
            elif self.router_type == "r8_bayes_null":
                # Actualización bayesiana conjugada (filtro de Kalman en parámetros naturales) + marginalización de MacKay
                mu_lik = F.linear(x_flat_f, self.router.weight.float())  # [N, E + E_null]
                raw_lp = F.linear(
                    x_flat_f, self.r8_log_prec.weight.float(), self.r8_log_prec.bias.float()
                ).clamp(-4.0, 4.0)
                tau_lik = F.softplus(raw_lp) + 0.25  # precisión estrictamente positiva en [0.27, 4.27]
                if r_state is not None and self.layer_idx >= 1:
                    prev_eta, prev_lam = r_state
                    decay = torch.sigmoid(self.r8_decay_logit.float())
                    lam_post = decay * prev_lam + tau_lik
                    eta_post = decay * prev_eta + tau_lik * mu_lik
                else:
                    lam_post = tau_lik
                    eta_post = tau_lik * mu_lik
                new_r_state = (eta_post, lam_post)
                mu_post = eta_post / lam_post.clamp(min=1e-4)
                bayes_var_post = 1.0 / lam_post.clamp(min=1e-4)
                # Integral predictiva bayesiana cerrada de MacKay: E[sigmoid(z)] ≈ sigmoid(mu / sqrt(1 + pi/8 * var))
                kappa = torch.rsqrt(1.0 + (math.pi / 8.0) * bayes_var_post)
                probs = torch.sigmoid(mu_post * kappa)
                if self.r8_kl_coef > 0.0:
                    aux_loss = aux_loss + self.r8_kl_coef * raw_lp.pow(2).mean()
            else:
                logits = F.linear(x_flat_f, self.router.weight.float())  # [N, E_eff + E_null]
                if self.router_type == "r5b_null_conv" and self.layer_idx >= 1:
                    u = F.linear(x_f, self.r5_down.weight.float())  # [B, T, C]
                    w_conv = self.r5_conv_w.float()
                    conv_out = u * w_conv[:, 0].view(1, 1, -1)
                    for lag in range(1, self.r5_kconv):
                        if lag < seqlen:
                            same_doc = (doc_ids[:, lag:] == doc_ids[:, :-lag]).unsqueeze(-1).float()
                            shifted = F.pad(u[:, :-lag] * same_doc, (0, 0, lag, 0))
                            conv_out = conv_out + shifted * w_conv[:, lag].view(1, 1, -1)
                    ctx_logits = F.linear(self.r5_gamma.float() * conv_out, self.r5_ctx_out.weight.float())
                    logits = logits + ctx_logits.reshape(n_tok, self.E_eff + self.E_null)
                elif self.router_type == "r5c_null_reslogit":
                    if prev_logits is not None and self.layer_idx >= 1:
                        inv_rms = torch.rsqrt(prev_logits.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                        logits = logits + torch.tanh(self.r5_res_alpha.float()) * (prev_logits * inv_rms)
                    new_logits = logits
                probs = torch.sigmoid(logits)

            active_null_bias = global_null_bias if (self.is_global_null and global_null_bias is not None) else self.null_bias
            bias_full = torch.cat(
                [self.expert_bias, active_null_bias.expand(self.E_null)], dim=0
            )
            scores = probs + bias_full.unsqueeze(0)
            if self.router_type == "r8_bayes_null" and self.training and self.r8_ts_scale > 0.0 and bayes_var_post is not None:
                # Exploración epistémica Thompson Sampling solo durante entreno (0 ruido en eval / PR #149)
                scores = scores + self.r8_ts_scale * torch.sqrt(bayes_var_post).detach() * torch.randn_like(scores)
            topk_idx = scores.topk(self.null_top_k, dim=-1).indices  # [N, k_sel]
            topk_w = probs.gather(-1, topk_idx)
            # Normalización sobre TODOS los slots (reales + nulos): los nulos absorben masa limpiamente
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            is_real = topk_idx < self.E_eff  # [N, k_sel]
            k_real_per_tok = is_real.sum(dim=-1).float()  # [N]
            self._last_k_real_mean = k_real_per_tok.mean().detach()

            # Filtramos solo asignaciones a expertos reales para el grouped_mm (0 FLOPs en nulos)
            tok_grid = torch.arange(n_tok, device=x.device, dtype=torch.long).unsqueeze(1).expand(-1, self.null_top_k)
            tok_idx = tok_grid[is_real]
            exp_idx = topk_idx[is_real]
            flat_w = topk_w[is_real]

            counts_e = torch.bincount(exp_idx, minlength=self.E_eff).float()
            load_frac = counts_e / counts_e.sum().clamp(min=1.0)
            self._update_expert_bias(load_frac)

            # Controlador escalar por capa (desactivado en R6/R7/R8/R9 donde se actualiza globalmente entre las L capas)
            if self.training and not self.is_global_null:
                with torch.no_grad():
                    k_err = (k_real_per_tok.mean() - float(self.top_k)).clamp(-1.0, 1.0)
                    self.null_bias.add_(self.null_bias_lr * k_err).clamp_(-2.0, 2.0)

            if self.aux_loss_coef > 0.0:
                probs_real = probs[:, : self.E_eff]
                p_mean = (probs_real / probs_real.sum(dim=-1, keepdim=True).clamp(min=1e-6)).mean(dim=0)
                aux_loss = aux_loss + self.aux_loss_coef * self.E_eff * (load_frac.detach() * p_mean).sum()

            extra = None
            if self.capture_diag:
                extra = {"null_bias": float(active_null_bias.item())}
                if self.router_type == "r5b_null_conv" and self.layer_idx >= 1:
                    extra["gamma_conv"] = float(self.r5_gamma.item())
                elif self.router_type == "r5c_null_reslogit" and self.layer_idx >= 1:
                    extra["res_alpha"] = float(torch.tanh(self.r5_res_alpha).item())
                elif self.router_type == "r5d_null_cosine":
                    extra["temp"] = float(torch.exp(self.r5_log_temp.clamp(min=math.log(2.0), max=self.r5_max_log_temp)).item())
                elif self.router_type == "r8_bayes_null" and bayes_var_post is not None:
                    extra["bayes_var"] = float(bayes_var_post.mean().item())
                    if self.layer_idx >= 1:
                        extra["bayes_decay"] = float(torch.sigmoid(self.r8_decay_logit).item())
            self._record_diag(
                probs[:, : self.E_eff],
                counts_e,
                k_real_per_tok,
                self.router.weight,
                extra,
            )
            sel_mask = None
            if self.capture_diag:
                sel_mask = torch.zeros((n_tok, self.E_eff), device=x.device, dtype=torch.bool)
                if tok_idx.numel() > 0:
                    sel_mask[tok_idx, exp_idx] = True

        # 3) Preparación de pesos de expertos (solapamiento circular R7 o ternario 1.58-bit + Tequila R9)
        bias_up = None
        bias_down = None
        if self.is_overlap:
            w_up_eff = torch.cat([self.w_up, torch.roll(self.w_up, shifts=-1, dims=0)], dim=-1)
            w_down_eff = torch.cat([self.w_down, torch.roll(self.w_down, shifts=-1, dims=0)], dim=-2)
        elif self.is_ternary_experts:
            lam_q = self.qapt_lambda if self.training else 1.0
            w_up_eff, bias_up, z_up = _ternary_absmean_ste(
                self.w_up, self.tequila_lambda, lam_q, self.training, self.capture_diag
            )
            w_down_eff, bias_down, z_down = _ternary_absmean_ste(
                self.w_down, self.tequila_lambda, lam_q, self.training, self.capture_diag
            )
            if self.capture_diag and self.last_diag:
                self.last_diag["ternary_zero_frac"] = round(0.5 * (z_up + z_down), 5)
                self.last_diag["qapt_lambda"] = round(lam_q, 4)
        else:
            w_up_eff = self.w_up
            w_down_eff = self.w_down

        # 4) Ejecución de expertos enrutados
        if self.training and x.is_cuda:
            if hasattr(F, "grouped_mm") and (x.dtype == torch.bfloat16 or torch.is_autocast_enabled()):
                y_routed = _dispatch_experts_grouped_mm(
                    x_flat, tok_idx, exp_idx, flat_w, w_up_eff, w_down_eff, bias_up, bias_down
                )
            else:
                y_routed = _dispatch_experts_bmm(
                    x_flat, tok_idx, exp_idx, flat_w, w_up_eff, w_down_eff, bias_up, bias_down
                )
        else:
            y_routed = _dispatch_experts_exact_fp32(
                x_flat, tok_idx, exp_idx, flat_w, w_up_eff, w_down_eff, bias_up, bias_down
            )

        y = y_shared + y_routed.view(bsz, seqlen, d)
        return y, aux_loss, new_r_state, new_logits, sel_mask


class TransformerMoEBlock(nn.Module):
    def __init__(self, config: MoERouterConfig, layer_idx: int):
        super().__init__()
        self.ln1 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = CausalGQAAttention(config)
        self.ln2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = MoERouterLayer(config, layer_idx)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        doc_ids: torch.Tensor,
        r_state: torch.Tensor | None,
        prev_logits: torch.Tensor | None,
        global_null_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        x = x + self.attn(self.ln1(x), cos, sin, attn_mask)
        y_moe, aux, r_state, prev_logits, sel_mask = self.moe(
            self.ln2(x), doc_ids, r_state, prev_logits, global_null_bias=global_null_bias
        )
        x = x + y_moe
        return x, aux, r_state, prev_logits, sel_mask


class MoERouterForCausalLM(PreTrainedModel):
    config_class = MoERouterConfig

    def __init__(self, config: MoERouterConfig):
        super().__init__(config)
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerMoEBlock(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        head_dim = config.hidden_size // config.num_attention_heads
        cos, sin = build_rope_freqs(config.max_position_embeddings, head_dim, config.rope_theta, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        # Controlador global cross-layer de null_bias para R6 (reasigna FLOPs ahorrados en L0 a capas altas)
        self.register_buffer("global_null_bias", torch.tensor(0.0, dtype=torch.float32))
        self.use_global_null = config.router_type in (
            "r6a_global_null_top7",
            "r6b_global_null_top8",
            "r7_overlap_null",
            "r8_bayes_null",
            "r9_ternary_experts_null",
        )

        self._init_all_weights()
        if config.tie_word_embeddings:
            self.tie_weights()
        self.last_aux_loss = torch.tensor(0.0)
        self.last_layer_jaccard = 0.0

    def _init_weights(self, module: nn.Module) -> None:
        # Requerido por PreTrainedModel.from_pretrained; nuestros pesos ya se inicializan en _init_all_weights
        return

    def _init_all_weights(self) -> None:
        nn.init.normal_(self.embed_tokens.weight, 0.0, 0.02)
        nn.init.normal_(self.lm_head.weight, 0.0, 0.02)
        down_std = 0.02 / math.sqrt(2.0 * self.config.num_hidden_layers)
        for blk in self.layers:
            nn.init.normal_(blk.attn.q_proj.weight, 0.0, 0.02)
            nn.init.normal_(blk.attn.k_proj.weight, 0.0, 0.02)
            nn.init.normal_(blk.attn.v_proj.weight, 0.0, 0.02)
            nn.init.normal_(blk.attn.o_proj.weight, 0.0, down_std)

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        bsz, seqlen = input_ids.shape
        device = input_ids.device

        # Asegurar tabla RoPE suficientemente larga (por si alguna prueba pasa > max_pos)
        if seqlen > self.rope_cos.shape[0]:
            head_dim = self.config.hidden_size // self.config.num_attention_heads
            cos_all, sin_all = build_rope_freqs(seqlen, head_dim, self.config.rope_theta, device)
        else:
            cos_all = self.rope_cos.to(device=device)
            sin_all = self.rope_sin.to(device=device)

        doc_ids, local_pos = compute_doc_ids_and_pos(input_ids, self.config.eos_token_id)

        if self.config.doc_mask:
            cos = cos_all[local_pos].unsqueeze(1)  # [B, 1, T, D]
            sin = sin_all[local_pos].unsqueeze(1)
            t_idx = torch.arange(seqlen, device=device)
            causal = t_idx.unsqueeze(1) >= t_idx.unsqueeze(0)  # [T, T]
            same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, T, T]
            attn_mask = (same_doc & causal.unsqueeze(0)).unsqueeze(1)  # [B, 1, T, T] bool
        else:
            cos = cos_all[:seqlen].unsqueeze(0).unsqueeze(0)
            sin = sin_all[:seqlen].unsqueeze(0).unsqueeze(0)
            attn_mask = None

        if attention_mask is not None:
            # Respetar máscara de padding si lm-eval la pasa; diagonal siempre True para evitar softmax(-inf)=NaN
            key_ok = attention_mask.to(torch.bool).view(bsz, 1, 1, seqlen)
            diag = torch.eye(seqlen, device=device, dtype=torch.bool).view(1, 1, seqlen, seqlen)
            if attn_mask is None:
                t_idx = torch.arange(seqlen, device=device)
                causal = (t_idx.unsqueeze(1) >= t_idx.unsqueeze(0)).view(1, 1, seqlen, seqlen)
                attn_mask = (causal & key_ok) | diag
            else:
                attn_mask = (attn_mask & key_ok) | diag

        x = self.embed_tokens(input_ids)
        total_aux = x.new_zeros((), dtype=torch.float32)
        r_state = None
        prev_logits = None
        prev_sel = None
        jacc_sum = 0.0
        jacc_cnt = 0

        gnb = self.global_null_bias.detach().clone() if self.use_global_null else None
        for blk in self.layers:
            x, aux, r_state, prev_logits, sel_mask = blk(
                x, cos, sin, attn_mask, doc_ids, r_state, prev_logits, global_null_bias=gnb
            )
            total_aux = total_aux + aux
            if prev_sel is not None and sel_mask is not None:
                with torch.no_grad():
                    inter = (prev_sel & sel_mask).sum(dim=-1).float()
                    union = (prev_sel | sel_mask).sum(dim=-1).float().clamp(min=1.0)
                    jacc_sum += float((inter / union).mean().item())
                    jacc_cnt += 1
            prev_sel = sel_mask

        # Actualización global cross-layer de null_bias (mantiene media de las L capas exactamente en top_k)
        if self.training and self.use_global_null:
            with torch.no_grad():
                k_layers = torch.stack([blk.moe._last_k_real_mean for blk in self.layers])
                k_global_err = (k_layers.mean() - float(self.config.num_experts_per_tok)).clamp(-1.0, 1.0)
                self.global_null_bias.add_(self.config.null_bias_lr * k_global_err).clamp_(-3.0, 3.0)

        self.last_aux_loss = total_aux / len(self.layers)
        if jacc_cnt > 0:
            self.last_layer_jaccard = jacc_sum / jacc_cnt

        logits = self.lm_head(self.norm(x))

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            ce = F.cross_entropy(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1))
            loss = ce + self.last_aux_loss
            if self.config.z_loss_coef > 0.0:
                lse = torch.logsumexp(shift_logits, dim=-1)
                loss = loss + self.config.z_loss_coef * lse.pow(2).mean()

        return CausalLMOutputWithPast(loss=loss, logits=logits)

    def set_capture_diag(self, flag: bool) -> None:
        for blk in self.layers:
            blk.moe.capture_diag = flag

    def set_qapt_lambda(self, val: float) -> None:
        v = max(0.0, min(1.0, float(val)))
        for blk in self.layers:
            blk.moe.qapt_lambda = v

    def collect_router_diagnostics(self) -> dict[str, Any]:
        layers = [blk.moe.last_diag for blk in self.layers if blk.moe.last_diag]
        if not layers:
            return {}
        all_keys = []
        for d in layers:
            for k in d:
                if k not in all_keys:
                    all_keys.append(k)
        agg = {}
        for k in all_keys:
            vals = [d[k] for d in layers if k in d]
            agg[f"mean_{k}"] = round(sum(vals) / len(vals), 5)
        agg["max_w_global"] = round(max(d["max_w"] for d in layers), 5)
        agg["total_dead_experts"] = int(sum(d["dead_experts"] for d in layers))
        agg["layer_jaccard"] = round(self.last_layer_jaccard, 5)
        agg["per_layer_k_mean"] = [round(d["k_mean"], 3) for d in layers]
        agg["per_layer_load_cv"] = [round(d["load_cv"], 3) for d in layers]
        return agg


def count_parameters(model: MoERouterForCausalLM) -> dict[str, int]:
    """Cuenta parámetros totales y activos por token (incluyendo router, embeddings, shared y top-k)."""
    cfg = model.config
    total = sum(p.numel() for p in model.parameters())
    # Los bancos de expertos w_up/w_down tienen E expertos; por token se activan top_k
    expert_bank_total = sum(
        blk.moe.w_up.numel() + blk.moe.w_down.numel() for blk in model.layers
    )
    inactive_frac = max(0.0, (cfg.num_experts - cfg.num_experts_per_tok) / float(cfg.num_experts))
    active = int(round(total - expert_bank_total * inactive_frac))
    router_params = sum(
        p.numel()
        for name, p in model.named_parameters()
        if any(k in name for k in ("router", "r1_", "r2_", "r4_", "r5_", "r7_", "r8_", "r9_"))
    )
    return {
        "total": total,
        "active": active,
        "expert_bank_total": expert_bank_total,
        "router_params": router_params,
    }
