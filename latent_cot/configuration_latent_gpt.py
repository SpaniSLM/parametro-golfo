"""Hugging Face PretrainedConfig for LatentCoTGPT v3.

Architecture: Dense Prelude + Shared Adaptive Horizontal-Latent Core + Dense Coda
with RMSNorm, QK-Norm, GQA, SwiGLU, RoPE, direct continuous residual continuation
(no 0.02 reset, no outer ReZero gate starvation), detached coda-probe marginal-gain
routing, post-step causal quantile control, and 10% K=0 dropout rows for honest K=0 calibration.
"""
from __future__ import annotations

from transformers import PretrainedConfig


class LatentGPTConfig(PretrainedConfig):
    model_type = "latent_gpt"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 768,
        num_prelude_layers: int = 2,
        num_core_layers: int = 4,
        num_coda_layers: int = 2,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 6,
        intermediate_size: int = 1664,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        # Continuous pre-collapse latent-space reasoning parameters
        max_latent_steps: int = 2,  # Optional extra passes over shared core (0 => pure dense model)
        target_latent_rates: list[float] | None = None,
        max_slots_per_row: list[int] | None = None,  # Hard causal per-row cap (0 = uncapped)
        latent_attn_mode: str = "causal_all",  # "causal_all" | "own_chain"
        rope_thought_offset: int = 0,  # 0 => thought stays at originating token pos t
        thought_emb_init_std: float = 0.005,
        # Decoupled router, K=0 calibration, and controller parameters
        router_mode: str = "gain",  # "gain" | "uncertainty" | "random"
        router_init_std: float = 0.01,
        k0_dropout_prob: float = 0.10,  # Fraction of non-probe rows trained with K=0 (keeps K=0 strong!)
        probe_rows: int = 2,  # Number of rows per batch running detached no_grad coda probes
        tau_ema_decay: float = 0.5,
        target_stat_ema_decay: float = 0.9,
        target_std_floor: float = 0.02,
        target_clip: float = 3.0,
        # Inference-time override controls (default neutral)
        eval_tau_offset: float = 0.0,  # Standardized offset in units of router score std
        eval_max_latent_steps: int | None = None,
        eval_force_all_latent: bool = False,
        eval_disable_cross_pos_latent_kv: bool = False,
        eval_disable_capacity_cap: bool = False,
        eval_random_seed: int = 101,
        **kwargs,
    ):
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_prelude_layers = int(num_prelude_layers)
        self.num_core_layers = int(num_core_layers)
        self.num_coda_layers = int(num_coda_layers)
        self.num_hidden_layers = self.num_prelude_layers + self.num_core_layers + self.num_coda_layers
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        self.intermediate_size = int(intermediate_size)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)

        self.max_latent_steps = int(max_latent_steps)
        if self.max_latent_steps > 0 and self.num_core_layers <= 0:
            raise ValueError("num_core_layers must be > 0 when max_latent_steps > 0")
        if target_latent_rates is None:
            self.target_latent_rates = [1.0] * self.max_latent_steps
        else:
            self.target_latent_rates = [float(r) for r in target_latent_rates]
        if len(self.target_latent_rates) != self.max_latent_steps:
            raise ValueError("target_latent_rates length must equal max_latent_steps")
        for i, r in enumerate(self.target_latent_rates):
            if not (0.0 < r <= 1.0):
                raise ValueError(f"target_latent_rates[{i}] must be in (0, 1], got {r}")
            if i > 0 and r > self.target_latent_rates[i - 1] + 1e-9:
                raise ValueError(
                    f"target_latent_rates must be non-increasing, got {self.target_latent_rates}"
                )

        if max_slots_per_row is None:
            self.max_slots_per_row = [0] * self.max_latent_steps
        else:
            self.max_slots_per_row = [int(c) for c in max_slots_per_row]
        if len(self.max_slots_per_row) != self.max_latent_steps:
            raise ValueError("max_slots_per_row length must equal max_latent_steps")

        self.latent_attn_mode = str(latent_attn_mode)
        self.rope_thought_offset = int(rope_thought_offset)
        self.thought_emb_init_std = float(thought_emb_init_std)

        if router_mode not in ("gain", "uncertainty", "random"):
            raise ValueError(f"Unsupported router_mode: {router_mode}")
        self.router_mode = str(router_mode)
        self.router_init_std = float(router_init_std)
        self.k0_dropout_prob = float(k0_dropout_prob)
        self.probe_rows = int(probe_rows)
        self.tau_ema_decay = float(tau_ema_decay)
        self.target_stat_ema_decay = float(target_stat_ema_decay)
        self.target_std_floor = float(target_std_floor)
        self.target_clip = float(target_clip)

        self.eval_tau_offset = float(eval_tau_offset)
        self.eval_max_latent_steps = (
            None if eval_max_latent_steps is None else int(eval_max_latent_steps)
        )
        self.eval_force_all_latent = bool(eval_force_all_latent)
        self.eval_disable_cross_pos_latent_kv = bool(eval_disable_cross_pos_latent_kv)
        self.eval_disable_capacity_cap = bool(eval_disable_capacity_cap)
        self.eval_random_seed = int(eval_random_seed)

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )
