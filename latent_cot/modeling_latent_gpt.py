"""LatentCoTGPT v3: Pretraining Continuous Latent-Space Reasoning with Adaptive Core + Dense Coda.

Key design principles (informed by Pilot v1 & v2 forensics):
1. Modern Transformer primitives (RMSNorm, QK-Norm, GQA 12/6, SwiGLU, RoPE, tied 16k embeddings).
2. Structure: [Dense Prelude] -> [Shared Adaptive Horizontal-Latent Core] -> [Dense Coda].
   - Every token runs Prelude + Core Pass 0 (producing base_kv across core layers).
   - Hard tokens open 1 or 2 continuous latent thought steps BEFORE vocabulary collapse:
       z_k = x_acc[active] + thought_emb[k]  (direct residual continuation — NO 0.02 reset,
       NO outer ReZero gate starvation!)
     and run through the shared Core blocks with step-specific RMSNorm weights, APPENDING
     new causal horizontal latent (K, V) entries at every core layer!
   - All T tokens then pass through the Dense Coda, allowing subsequent real tokens to attend
     causally to earlier tokens' refined latent thoughts.
3. Collapse-proof learned opening & closing without discrete <think> tokens:
   - Small-init (std=0.01) bias-free linear router on detached RMSNorm(x_acc) in FP32.
   - Single pure LM cross-entropy loss on the backbone (zero deep-supervision BF16 perturbation).
   - 10% K=0 dropout rows keep the early-exit K=0 pathway genuinely strong & calibrated.
   - Detached no_grad coda+head probes on `probe_rows` (2/32 rows) measure exact end-to-end
     marginal thinking gain Delta_t^k = l(coda(x^(k-1))) - l(coda(x^(k))) to train the router
     with zero interference into backbone weights or gradient clipping.
   - Strictly frozen causal threshold tau_k across every microbatch; updated post-step via
     fast quantile tracking, with chronological per-row capacity caps for a hard FLOP ceiling.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_latent_gpt import LatentGPTConfig
except ImportError:
    from configuration_latent_gpt import LatentGPTConfig


def rope_cache(length: int, head_dim: int, device: torch.device | str, base: float = 10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos(), ang.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], dim=-1) * sin


def _inv_norm_cdf(p: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.sqrt(2.0) * float(torch.erfinv(torch.tensor(2.0 * p - 1.0)).item())


def _noaff_rmsnorm(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def _deterministic_pos_uniform(
    b: int, t: int, step_idx: int, seed: int, device: torch.device, row_offset: int = 0
) -> torch.Tensor:
    """Strictly causal, sequence-length-invariant per-position U(0, 1) hash for eval random control."""
    b_ids = (torch.arange(b, device=device, dtype=torch.int64) + int(row_offset)).unsqueeze(1)
    t_ids = torch.arange(t, device=device, dtype=torch.int64).unsqueeze(0)
    mask32 = 0xFFFFFFFF
    h = (
        t_ids * 0x27D4EB2D
        + b_ids * 0x165667B1
        + int(step_idx + 1) * 0x2C1B3C6D
        + int(seed) * 0x297A2D39
    ) & mask32
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & mask32
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & mask32
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).float() / float(1 << 24)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class Block(nn.Module):
    """Modern GQA + QK-Norm + SwiGLU + RMSNorm Transformer block with step-conditioned latent norms."""

    def __init__(
        self,
        width: int,
        n_q_heads: int,
        n_kv_heads: int,
        mlp: int,
        eps: float = 1e-6,
        n_latent_steps: int = 0,
    ):
        super().__init__()
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = width // n_q_heads
        self.n_rep = n_q_heads // n_kv_heads

        self.rms1 = RMSNorm(width, eps=eps)
        self.rms2 = RMSNorm(width, eps=eps)
        self.q_norm = RMSNorm(self.head_dim, eps=eps)
        self.k_norm = RMSNorm(self.head_dim, eps=eps)

        # Separate Q, K, V, O and SwiGLU W1, W3, W2 for clean NorMuon orthogonalization
        self.q_proj = nn.Linear(width, n_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(width, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)
        self.w1 = nn.Linear(width, mlp, bias=False)
        self.w3 = nn.Linear(width, mlp, bias=False)
        self.w2 = nn.Linear(mlp, width, bias=False)

        if n_latent_steps > 0:
            self.latent_rms1 = nn.ModuleList(RMSNorm(width, eps=eps) for _ in range(n_latent_steps))
            self.latent_rms2 = nn.ModuleList(RMSNorm(width, eps=eps) for _ in range(n_latent_steps))
        else:
            self.latent_rms1 = None
            self.latent_rms2 = None

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        b, n_kv, s, hd = x.shape
        return x.unsqueeze(2).expand(b, n_kv, self.n_rep, s, hd).reshape(b, n_kv * self.n_rep, s, hd)

    def forward_base(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        return_kv: bool = False,
    ):
        b, t, c = x.shape
        h = self.rms1(x)
        q = self.q_proj(h).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = rotate(self.q_norm(q), cos, sin).to(v.dtype)
        k = rotate(self.k_norm(k), cos, sin).to(v.dtype)

        k_exp = self._repeat_kv(k)
        v_exp = self._repeat_kv(v)
        a = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(b, t, c))
        h2 = self.rms2(x)
        x = x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        if return_kv:
            return x, k, v
        return x

    def forward_latent(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        base_kv: tuple[torch.Tensor, torch.Tensor],
        prev_latent_kv: list[tuple[torch.Tensor, torch.Tensor]],
        attn_mask: torch.Tensor,
        step_idx: int,
    ):
        """Run one continuous latent thought step on active slots (B, M, C).

        Appends new latent (k, v) to the horizontal scratchpad and attends causally to
        base_kv (real tokens 0..t) + all prior/current latent KVs (positions <= t).
        """
        b, m, c = x.shape
        rms1 = self.latent_rms1[step_idx] if self.latent_rms1 is not None else self.rms1
        rms2 = self.latent_rms2[step_idx] if self.latent_rms2 is not None else self.rms2

        h = rms1(x)
        q = self.q_proj(h).view(b, m, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, m, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, m, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = rotate(self.q_norm(q), cos, sin).to(v.dtype)
        k = rotate(self.k_norm(k), cos, sin).to(v.dtype)

        k_list = [base_kv[0]]
        v_list = [base_kv[1]]
        for pk, pv in prev_latent_kv:
            k_list.append(pk)
            v_list.append(pv)
        k_list.append(k)
        v_list.append(v)

        k_all = self._repeat_kv(torch.cat(k_list, dim=2))
        v_all = self._repeat_kv(torch.cat(v_list, dim=2))

        a = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, is_causal=False)
        x = x + self.o_proj(a.transpose(1, 2).reshape(b, m, c))
        h2 = rms2(x)
        x = x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        return x, k, v


class LatentGPTForCausalLM(PreTrainedModel):
    config_class = LatentGPTConfig
    base_model_prefix = "model"
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: LatentGPTConfig):
        super().__init__(config)
        self.config = config
        d = config.hidden_size
        n_pre = config.num_prelude_layers
        n_core = config.num_core_layers
        n_coda = config.num_coda_layers
        n_tot = config.num_hidden_layers
        k_max = config.max_latent_steps

        self.emb = nn.Embedding(config.vocab_size, d)
        self.blocks = nn.ModuleList(
            Block(
                width=d,
                n_q_heads=config.num_attention_heads,
                n_kv_heads=config.num_key_value_heads,
                mlp=config.intermediate_size,
                eps=config.rms_norm_eps,
                n_latent_steps=(k_max if (k_max > 0 and n_pre <= i < n_pre + n_core) else 0),
            )
            for i in range(n_tot)
        )
        self.ln = RMSNorm(d, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)

        rope_len = config.max_position_embeddings + max(k_max, 4) * max(config.rope_thought_offset, 1) + 16
        cos, sin = rope_cache(rope_len, d // config.num_attention_heads, "cpu", base=config.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        # Initialize backbone FIRST before constructing any latent-only nn.Linear modules
        # so adding/removing latent modules NEVER shifts the backbone RNG stream!
        self._init_backbone_weights()

        if k_max > 0:
            self.thought_emb = nn.Parameter(torch.zeros(k_max, d))
            self.router_proj = nn.ModuleList(nn.Linear(d, 1, bias=False) for _ in range(k_max))

            init_taus = []
            prev_rate = 1.0
            for rate in config.target_latent_rates:
                cond_rate = min(max(rate / max(prev_rate, 1e-6), 1e-4), 1.0)
                init_taus.append(-1e4 if cond_rate >= 1.0 else _inv_norm_cdf(1.0 - cond_rate))
                prev_rate = max(rate, 1e-6)
            self.register_buffer("tau", torch.tensor(init_taus, dtype=torch.float32))
            self.register_buffer("score_std", torch.full((k_max,), max(config.router_init_std * math.sqrt(d), 0.1), dtype=torch.float32))
            self.register_buffer("tau_updates", torch.zeros(k_max, dtype=torch.long))
            self.register_buffer("target_mean", torch.zeros(k_max, dtype=torch.float32))
            self.register_buffer("target_std", torch.ones(k_max, dtype=torch.float32))
            self.register_buffer("target_stat_updates", torch.zeros(k_max, dtype=torch.long))
            self._init_latent_weights()
        else:
            self.thought_emb = None
            self.router_proj = None
            self.register_buffer("tau", torch.zeros(0, dtype=torch.float32))
            self.register_buffer("score_std", torch.zeros(0, dtype=torch.float32))
            self.register_buffer("tau_updates", torch.zeros(0, dtype=torch.long))
            self.register_buffer("target_mean", torch.zeros(0, dtype=torch.float32))
            self.register_buffer("target_std", torch.zeros(0, dtype=torch.float32))
            self.register_buffer("target_stat_updates", torch.zeros(0, dtype=torch.long))

        self._explore_prob: float = 0.0
        self._pending_router_scores: list[list[torch.Tensor]] = [[] for _ in range(k_max)]
        self._pending_router_targets: list[list[torch.Tensor]] = [[] for _ in range(k_max)]
        self._last_stats: dict[str, Any] = {}
        self._last_router_loss: torch.Tensor | None = None

        self.tie_weights()

    def _init_backbone_weights(self):
        cfg = self.config
        eff_depth = cfg.num_prelude_layers + cfg.num_core_layers * (1 + cfg.max_latent_steps) + cfg.num_coda_layers
        resid_std = 0.02 / math.sqrt(2.0 * max(eff_depth, 1))

        nn.init.normal_(self.emb.weight, 0.0, 0.02)
        for blk in self.blocks:
            nn.init.ones_(blk.rms1.weight)
            nn.init.ones_(blk.rms2.weight)
            nn.init.ones_(blk.q_norm.weight)
            nn.init.ones_(blk.k_norm.weight)
            nn.init.normal_(blk.q_proj.weight, 0.0, 0.02)
            nn.init.normal_(blk.k_proj.weight, 0.0, 0.02)
            nn.init.normal_(blk.v_proj.weight, 0.0, 0.02)
            nn.init.normal_(blk.o_proj.weight, 0.0, resid_std)
            nn.init.normal_(blk.w1.weight, 0.0, 0.02)
            nn.init.normal_(blk.w3.weight, 0.0, 0.02)
            nn.init.normal_(blk.w2.weight, 0.0, resid_std)
            if blk.latent_rms1 is not None:
                for rn in blk.latent_rms1:
                    nn.init.ones_(rn.weight)
                for rn in blk.latent_rms2:
                    nn.init.ones_(rn.weight)
        nn.init.ones_(self.ln.weight)

    def _init_latent_weights(self):
        cfg = self.config
        gen = torch.Generator(device="cpu").manual_seed(1337)
        with torch.no_grad():
            self.thought_emb.copy_(
                torch.empty_like(self.thought_emb, device="cpu")
                .normal_(0.0, cfg.thought_emb_init_std, generator=gen)
                .to(self.thought_emb.device)
            )
            for proj in self.router_proj:
                proj.weight.copy_(
                    torch.empty_like(proj.weight, device="cpu")
                    .normal_(0.0, cfg.router_init_std, generator=gen)
                    .to(proj.weight.device)
                )

    def get_input_embeddings(self):
        return self.emb

    def set_input_embeddings(self, value):
        self.emb = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def tie_weights(self):
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.emb.weight

    def set_explore_prob(self, prob: float):
        self._explore_prob = min(max(float(prob), 0.0), 1.0)

    def router_parameters(self) -> list[nn.Parameter]:
        if self.router_proj is None:
            return []
        return list(self.router_proj.parameters())

    def muon_matrix_groups(self) -> list[tuple[str, list[nn.Parameter]]]:
        """Group 2D Transformer hidden matrices by shape for batched NorMuon orthogonalization."""
        by_name: dict[str, list[nn.Parameter]] = {}
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "w1", "w3", "w2"):
            by_name[name] = [getattr(b, name).weight for b in self.blocks]
        return list(by_name.items())

    def adamw_backbone_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Return (decay_params, no_decay_params) for non-Muon backbone parameters."""
        decay = [self.emb.weight]
        muon_ids = {id(p) for _, ps in self.muon_matrix_groups() for p in ps}
        router_ids = {id(p) for p in self.router_parameters()}
        decay_ids = {id(p) for p in decay}
        no_decay = []
        seen = set()
        for p in self.parameters():
            pid = id(p)
            if pid in muon_ids or pid in router_ids or pid in decay_ids or pid in seen or not p.requires_grad:
                continue
            seen.add(pid)
            no_decay.append(p)
        return decay, no_decay

    def backbone_parameters(self) -> list[nn.Parameter]:
        router_ids = {id(p) for p in self.router_parameters()}
        seen = set()
        out = []
        for p in self.parameters():
            if id(p) in router_ids or id(p) in seen or not p.requires_grad:
                continue
            seen.add(id(p))
            out.append(p)
        return out

    def _cond_target_rate(self, k_idx: int) -> float:
        rates = self.config.target_latent_rates
        prev_rate = 1.0 if k_idx == 0 else max(rates[k_idx - 1], 1e-6)
        return min(max(rates[k_idx] / prev_rate, 1e-4), 1.0)

    def _maybe_extend_rope(self, needed: int, device: torch.device):
        if needed > self.cos.shape[0]:
            cos, sin = rope_cache(
                needed,
                self.config.hidden_size // self.config.num_attention_heads,
                device,
                base=self.config.rope_theta,
            )
            self.cos = cos
            self.sin = sin

    @torch.no_grad()
    def step_controllers(self):
        """Strictly post-optimizer-step update of causal thresholds tau and target stats."""
        k_max = self.config.max_latent_steps
        for k_idx in range(k_max):
            buf_r = self._pending_router_scores[k_idx]
            if buf_r:
                r_all = torch.cat(buf_r, dim=0).float()
                buf_r.clear()
                cond_rate = self._cond_target_rate(k_idx)
                if cond_rate < 1.0 and r_all.numel() > 0:
                    r_q = r_all[:: max(r_all.numel() // 262_144, 1)] if r_all.numel() > 262_144 else r_all
                    q_val = float(torch.quantile(r_q, 1.0 - cond_rate).item())
                    s_val = max(float(r_q.std(unbiased=False).item()), 0.05)
                    n = int(self.tau_updates[k_idx].item())
                    if n == 0:
                        self.tau[k_idx] = q_val
                        self.score_std[k_idx] = s_val
                    else:
                        d_tau = self.config.tau_ema_decay
                        self.tau[k_idx] = d_tau * self.tau[k_idx] + (1.0 - d_tau) * q_val
                        self.score_std[k_idx] = 0.9 * self.score_std[k_idx] + 0.1 * s_val
                    self.tau_updates[k_idx] = n + 1

            buf_t = self._pending_router_targets[k_idx]
            if buf_t:
                t_all = torch.cat(buf_t, dim=0).float()
                buf_t.clear()
                if t_all.numel() > 0:
                    m_val = float(t_all.mean().item())
                    s_val = max(float(t_all.std(unbiased=False).item()), self.config.target_std_floor)
                    n_t = int(self.target_stat_updates[k_idx].item())
                    if n_t == 0:
                        self.target_mean[k_idx] = m_val
                        self.target_std[k_idx] = s_val
                    else:
                        d_t = self.config.target_stat_ema_decay
                        self.target_mean[k_idx] = d_t * self.target_mean[k_idx] + (1.0 - d_t) * m_val
                        self.target_std[k_idx] = d_t * self.target_std[k_idx] + (1.0 - d_t) * s_val
                    self.target_stat_updates[k_idx] = n_t + 1

    def clear_pending_controllers(self):
        for lst in self._pending_router_scores:
            lst.clear()
        for lst in self._pending_router_targets:
            lst.clear()

    def _build_dense_mask(self, t: int, n_latent: int, device: torch.device, own_only: bool) -> torch.Tensor:
        tril = torch.tril(torch.ones((t, t), dtype=torch.bool, device=device))
        if own_only:
            diag = torch.eye(t, dtype=torch.bool, device=device)
            parts = [tril] + [diag] * n_latent
        else:
            parts = [tril] * (1 + n_latent)
        return torch.cat(parts, dim=-1).unsqueeze(0).unsqueeze(0)

    def _build_sparse_mask(
        self,
        t: int,
        pos_q: torch.Tensor,
        valid_q: torch.Tensor,
        prev_meta: list[tuple[torch.Tensor, torch.Tensor]],
        own_only: bool,
    ) -> torch.Tensor:
        device = pos_q.device
        j_base = torch.arange(t, device=device).view(1, 1, t)
        q_col = pos_q.unsqueeze(-1)
        mask_parts = [j_base <= q_col]

        for pos_s, valid_s in prev_meta:
            k_row = pos_s.unsqueeze(1)
            v_row = valid_s.unsqueeze(1)
            if own_only:
                m_s = (k_row == q_col) & v_row & valid_q.unsqueeze(-1)
            else:
                m_s = (k_row <= q_col) & v_row & valid_q.unsqueeze(-1)
            mask_parts.append(m_s)

        k_cur = pos_q.unsqueeze(1)
        v_cur = valid_q.unsqueeze(1)
        if own_only:
            m_k = torch.eye(pos_q.shape[1], dtype=torch.bool, device=device).unsqueeze(0) & v_cur
        else:
            m_k = (k_cur <= q_col) & v_cur & valid_q.unsqueeze(-1)
        mask_parts.append(m_k)

        return torch.cat(mask_parts, dim=-1).unsqueeze(1)

    @torch.no_grad()
    def _coda_probe_loss(
        self,
        x_probe: torch.Tensor,
        y_probe: torch.Tensor,
        cos0: torch.Tensor,
        sin0: torch.Tensor,
    ) -> torch.Tensor:
        """Detached forward-only coda + lm_head loss on P probe rows (returns (P, T) float32 NLL)."""
        n_pre = self.config.num_prelude_layers
        n_core = self.config.num_core_layers
        z = x_probe
        for l_idx in range(n_pre + n_core, self.config.num_hidden_layers):
            z = self.blocks[l_idx].forward_base(z, cos0, sin0, return_kv=False)
        logits_p = F.linear(self.ln(z), self.emb.weight)
        return F.cross_entropy(
            logits_p.float().reshape(-1, self.config.vocab_size),
            y_probe.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(y_probe)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        return_dict: bool | None = None,
        return_latent_stats: bool = False,
        forced_active_masks: list[torch.Tensor] | None = None,
        row_offset: int = 0,
        **kwargs,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        b, t = input_ids.shape
        device = input_ids.device
        d = self.config.hidden_size
        eps = self.config.rms_norm_eps
        k_max = self.config.max_latent_steps
        n_pre = self.config.num_prelude_layers
        n_core = self.config.num_core_layers
        core_start = n_pre
        core_end = n_pre + n_core

        if not self.training and self.config.eval_max_latent_steps is not None:
            k_run = min(k_max, max(0, self.config.eval_max_latent_steps))
        else:
            k_run = k_max

        needed_rope = t + max(k_run, 1) * max(self.config.rope_thought_offset, 1) + 4
        self._maybe_extend_rope(needed_rope, device)

        aligned_targets: torch.Tensor | None = None
        if labels is not None:
            if kwargs.get("pre_aligned_labels", False):
                aligned_targets = labels
            else:
                pad_col = torch.full((b, 1), -100, device=device, dtype=labels.dtype)
                aligned_targets = torch.cat([labels[:, 1:], pad_col], dim=1)

        cos0 = self.cos[:t]
        sin0 = self.sin[:t]

        # ---- Stage 1: Dense Prelude ----
        x = self.emb(input_ids)
        for l_idx in range(0, core_start):
            x = self.blocks[l_idx].forward_base(x, cos0, sin0, return_kv=False)

        # ---- Stage 2: Shared Core Pass 0 (all T real tokens) ----
        base_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for l_idx in range(core_start, core_end):
            if k_run > 0:
                x, k_b, v_b = self.blocks[l_idx].forward_base(x, cos0, sin0, return_kv=True)
                base_kv[l_idx] = (k_b, v_b)
            else:
                x = self.blocks[l_idx].forward_base(x, cos0, sin0, return_kv=False)

        x_acc = x

        # Telemetry & probe state
        step_counts: list[int] = []
        step_padded_counts: list[int] = []
        step_rates: list[float] = []
        step_padded_rates: list[float] = []
        step_cap_hits: list[float] = []
        step_delta_rel: list[float] = []
        step_gain_means: list[float] = []
        router_scores_out: list[torch.Tensor] = []
        active_masks_out: list[torch.Tensor] = []
        steps_taken = torch.zeros((b, t), dtype=torch.long, device=device)

        do_probes = (
            self.training
            and k_run > 0
            and aligned_targets is not None
            and self.config.router_mode != "random"
            and self.config.probe_rows > 0
        )
        n_probe = min(b, self.config.probe_rows) if do_probes else 0
        probe_snapshots: list[torch.Tensor] = []  # pre-step x_acc[:n_probe].detach()
        probe_step_meta: list[tuple[torch.Tensor, torch.Tensor]] = []  # (r_k[:n_probe], active_mask[:n_probe])

        own_only = (self.config.latent_attn_mode == "own_chain") or (
            (not self.training) and self.config.eval_disable_cross_pos_latent_kv
        )

        # ---- Stage 3: Adaptive Pre-Collapse Horizontal-Latent Core Repeats ----
        if k_run > 0:
            latent_kv: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {
                l_idx: [] for l_idx in range(core_start, core_end)
            }
            prev_meta: list[tuple[torch.Tensor, torch.Tensor]] = []

            # Per-row K=0 dropout during training (never applied to probe rows 0..n_probe-1)
            eligible_mask = torch.ones((b, t), dtype=torch.bool, device=device)
            if (
                self.training
                and forced_active_masks is None
                and self.config.k0_dropout_prob > 0.0
                and b > n_probe
            ):
                row_skip = torch.rand((b,), device=device) < self.config.k0_dropout_prob
                if n_probe > 0:
                    row_skip[:n_probe] = False
                eligible_mask = eligible_mask & (~row_skip).unsqueeze(1)

            for step_idx in range(k_run):
                step_num = step_idx + 1
                target_rate = self.config.target_latent_rates[step_idx]
                cond_rate = self._cond_target_rate(step_idx)
                is_dense = (target_rate >= 1.0) or (
                    (not self.training) and self.config.eval_force_all_latent
                )

                # Snapshot pre-step core representation on probe rows BEFORE this latent step
                if n_probe > 0:
                    probe_snapshots.append(x_acc[:n_probe].detach().clone())

                # Strictly causal detached router score in FP32 (small-init, no /sqrt(d) freeze!)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    x_r_in = _noaff_rmsnorm(x_acc.detach(), eps)
                    w_r = self.router_proj[step_idx].weight.float()
                    r_k = F.linear(x_r_in, w_r).squeeze(-1)
                if return_latent_stats:
                    router_scores_out.append(r_k.detach())

                tau_k = self.tau[step_idx].detach().clone()
                std_k = self.score_std[step_idx].detach().clone().clamp(min=0.05)

                if self.training and not is_dense and forced_active_masks is None:
                    r_el = r_k[eligible_mask].detach()
                    if r_el.numel() > 0:
                        self._pending_router_scores[step_idx].append(r_el)

                # Decide active_mask strictly causally (or replay exact captured mask)
                if forced_active_masks is not None and step_idx < len(forced_active_masks):
                    active_mask = forced_active_masks[step_idx].to(device=device, dtype=torch.bool) & eligible_mask
                    is_dense = bool(active_mask.all().item()) and (target_rate >= 1.0)
                    apply_cap = False
                    cap = 0
                    n_active = int(active_mask.sum().item())
                    cap_hit = 0.0
                else:
                    if is_dense:
                        raw_active = eligible_mask
                    elif self.training:
                        exp_p = 1.0 if self.config.router_mode == "random" else self._explore_prob
                        if exp_p >= 1.0:
                            raw_active = eligible_mask & (torch.rand((b, t), device=device) < cond_rate)
                        elif exp_p > 0.0:
                            use_exp = torch.rand((b, t), device=device) < exp_p
                            exp_act = torch.rand((b, t), device=device) < cond_rate
                            learned_act = r_k > tau_k
                            raw_active = eligible_mask & torch.where(use_exp, exp_act, learned_act)
                        else:
                            raw_active = eligible_mask & (r_k > tau_k)
                    else:
                        if self.config.router_mode == "random":
                            u_det = _deterministic_pos_uniform(
                                b, t, step_idx, self.config.eval_random_seed, device, row_offset=row_offset
                            )
                            raw_active = eligible_mask & (u_det < cond_rate)
                        else:
                            tau_eff = tau_k + self.config.eval_tau_offset * std_k
                            raw_active = eligible_mask & (r_k > tau_eff)

                    cap = self.config.max_slots_per_row[step_idx]
                    apply_cap = (cap > 0) and (not is_dense) and (
                        self.training or not self.config.eval_disable_capacity_cap
                    )
                    if apply_cap:
                        cum_act = raw_active.long().cumsum(dim=1)
                        active_mask = raw_active & (cum_act <= cap)
                        n_raw = int(raw_active.sum().item())
                        n_active = int(active_mask.sum().item())
                        cap_hit = float(n_raw - n_active) / float(max(n_raw, 1))
                    else:
                        active_mask = raw_active
                        n_active = int(active_mask.sum().item())
                        cap_hit = 0.0

                if return_latent_stats:
                    active_masks_out.append(active_mask.detach())
                if n_probe > 0:
                    probe_step_meta.append((r_k[:n_probe], active_mask[:n_probe].detach()))

                step_counts.append(n_active)
                step_rates.append(n_active / float(b * t))
                step_cap_hits.append(cap_hit)

                if is_dense:
                    step_padded_counts.append(b * t)
                    step_padded_rates.append(1.0)
                    z_k = x_acc + self.thought_emb[step_idx].to(x_acc.dtype)
                    off = step_num * self.config.rope_thought_offset
                    cos_k = self.cos[off : t + off]
                    sin_k = self.sin[off : t + off]
                    attn_mask = self._build_dense_mask(t, step_num, device, own_only=own_only)

                    x_k = z_k
                    for l_idx in range(core_start, core_end):
                        x_k, k_new, v_new = self.blocks[l_idx].forward_latent(
                            x_k, cos_k, sin_k, base_kv[l_idx], latent_kv[l_idx], attn_mask, step_idx
                        )
                        latent_kv[l_idx].append((k_new, v_new))

                    rel = (x_k.detach() - x_acc.detach()).float().norm() / (x_acc.detach().float().norm() + 1e-8)
                    step_delta_rel.append(float(rel.item()))
                    x_acc = x_k.to(x_acc.dtype)
                    pos_dense = torch.arange(t, device=device).unsqueeze(0).expand(b, t)
                    valid_dense = torch.ones((b, t), dtype=torch.bool, device=device)
                    prev_meta.append((pos_dense, valid_dense))
                    steps_taken = steps_taken + 1
                    continue

                if n_active == 0:
                    step_padded_counts.append(0)
                    step_padded_rates.append(0.0)
                    step_delta_rel.append(0.0)
                    eligible_mask = active_mask
                    break

                # Pack active tokens into compact (B, M_pad) tensor
                counts = active_mask.sum(dim=1)
                m_max = int(counts.max().item())
                m_pad = min(t, ((m_max + 31) // 32) * 32)
                if forced_active_masks is None and apply_cap:
                    m_pad = min(m_pad, cap)
                step_padded_counts.append(b * m_pad)
                step_padded_rates.append((b * m_pad) / float(b * t))

                slot = active_mask.long().cumsum(dim=1) - 1
                pos_k = torch.zeros((b, m_pad), dtype=torch.long, device=device)
                valid_k = torch.zeros((b, m_pad), dtype=torch.bool, device=device)
                b_idx, t_idx = active_mask.nonzero(as_tuple=True)
                s_idx = slot[b_idx, t_idx]
                pos_k[b_idx, s_idx] = t_idx
                valid_k[b_idx, s_idx] = True

                # Direct continuous residual continuation (full amplitude, no 0.02 reset, no gate starvation!)
                x_act = x_acc.gather(1, pos_k.unsqueeze(-1).expand(-1, -1, d))
                z_k = (x_act + self.thought_emb[step_idx].to(x_act.dtype)) * valid_k.unsqueeze(-1).to(x_act.dtype)

                rope_pos = pos_k + step_num * self.config.rope_thought_offset
                cos_k = self.cos[rope_pos].unsqueeze(1)
                sin_k = self.sin[rope_pos].unsqueeze(1)
                attn_mask = self._build_sparse_mask(t, pos_k, valid_k, prev_meta, own_only=own_only)

                x_k = z_k
                for l_idx in range(core_start, core_end):
                    x_k, k_new, v_new = self.blocks[l_idx].forward_latent(
                        x_k, cos_k, sin_k, base_kv[l_idx], latent_kv[l_idx], attn_mask, step_idx
                    )
                    latent_kv[l_idx].append((k_new, v_new))
                prev_meta.append((pos_k, valid_k))

                rel = (x_k[b_idx, s_idx].detach() - x_act[b_idx, s_idx].detach()).float().norm() / (
                    x_act[b_idx, s_idx].detach().float().norm() + 1e-8
                )
                step_delta_rel.append(float(rel.item()))

                x_next = x_acc.clone()
                x_next[b_idx, t_idx] = x_k[b_idx, s_idx].to(x_next.dtype)
                x_acc = x_next

                steps_taken = steps_taken + active_mask.long()
                eligible_mask = active_mask

        # ---- Stage 4: Dense Coda (all T tokens read earlier refined latent thoughts!) ----
        x_out = x_acc
        for l_idx in range(core_end, self.config.num_hidden_layers):
            x_out = self.blocks[l_idx].forward_base(x_out, cos0, sin0, return_kv=False)

        # ---- Stage 5: Final RMSNorm + Tied Vocabulary Head ----
        logits = F.linear(self.ln(x_out), self.emb.weight)

        loss = None
        router_loss = torch.zeros((), device=device, dtype=torch.float32)

        if aligned_targets is not None:
            l_final_2d = F.cross_entropy(
                logits.float().reshape(-1, self.config.vocab_size),
                aligned_targets.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(b, t)
            valid_toks = (aligned_targets != -100).sum().clamp(min=1).float()
            loss = l_final_2d.sum() / valid_toks

            # Detached end-to-end coda probes on P=probe_rows rows -> exact marginal thinking gains!
            if n_probe > 0 and probe_snapshots:
                y_p = aligned_targets[:n_probe]
                # probe_losses[j] = coda NLL BEFORE latent step j (j=0 => K0, j=1 => after step 1)
                probe_losses: list[torch.Tensor] = [
                    self._coda_probe_loss(snap, y_p, cos0, sin0) for snap in probe_snapshots
                ]
                probe_losses.append(l_final_2d[:n_probe].detach())  # after final latent step

                for j, (r_p, act_p) in enumerate(probe_step_meta):
                    sel = act_p & (y_p != -100)
                    if not sel.any():
                        step_gain_means.append(0.0)
                        continue
                    l_before = probe_losses[j][sel]
                    l_after = probe_losses[j + 1][sel]
                    delta_v = l_before - l_after  # > 0 means latent step j+1 REDUCED end-to-end coda NLL!
                    step_gain_means.append(float(delta_v.mean().item()))

                    raw_target = delta_v if self.config.router_mode == "gain" else l_before
                    self._pending_router_targets[j].append(raw_target.detach())
                    t_mu = self.target_mean[j].detach().clone()
                    t_sd = self.target_std[j].detach().clone().clamp(min=self.config.target_std_floor)
                    norm_target = ((raw_target - t_mu) / t_sd).clamp(
                        -self.config.target_clip, self.config.target_clip
                    )
                    router_loss = router_loss + F.huber_loss(r_p[sel].float(), norm_target, delta=1.0)

        self._last_router_loss = router_loss
        self._last_stats = {
            "step_counts": step_counts,
            "step_padded_counts": step_padded_counts,
            "step_rates": step_rates,
            "step_padded_rates": step_padded_rates,
            "step_cap_hits": step_cap_hits,
            "mean_latent_steps": float(steps_taken.float().mean().item()),
            "step_delta_rel": step_delta_rel,
            "step_gain_means": step_gain_means,
            "router_loss": float(router_loss.detach().item()),
            "final_ce": float(loss.detach().item()) if loss is not None else None,
            "tau": [float(v) for v in self.tau.detach().cpu().tolist()],
            "score_std": [float(v) for v in self.score_std.detach().cpu().tolist()],
        }
        if return_latent_stats:
            self._last_stats["steps_taken"] = steps_taken.detach()
            self._last_stats["router_scores"] = router_scores_out
            self._last_stats["active_masks"] = active_masks_out

        if not return_dict:
            output = (logits,)
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(loss=loss, logits=logits)
