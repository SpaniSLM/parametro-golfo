"""Configuración Hugging Face para la suite de ablación de routers MoE."""
from __future__ import annotations

from transformers import PretrainedConfig

ROUTER_TYPES = (
    "r0_baseline",
    "r1_recurrent",
    "r2_cosine",
    "r3a_remoe",
    "r3b_null",
    "r4_context",
    "r5a_null_wide",
    "r5b_null_conv",
    "r5c_null_reslogit",
    "r5d_null_cosine",
    "r6a_global_null_top7",
    "r6b_global_null_top8",
    "r7_overlap_null",
    "r8_bayes_null",
    "r9_ternary_experts_null",
)

PRESETS = {
    "S": dict(
        num_hidden_layers=12,
        hidden_size=512,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_experts=16,
        num_experts_per_tok=4,
        expert_intermediate_size=384,
        shared_intermediate_size=768,
        num_null_experts=4,
        null_top_k=5,
    ),
    "M": dict(
        num_hidden_layers=14,
        hidden_size=512,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_experts=64,
        num_experts_per_tok=6,
        expert_intermediate_size=160,
        shared_intermediate_size=768,
        num_null_experts=16,
        null_top_k=7,
    ),
    "M32": dict(
        num_hidden_layers=14,
        hidden_size=512,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_experts=32,
        num_experts_per_tok=4,
        expert_intermediate_size=320,
        shared_intermediate_size=768,
        num_null_experts=8,
        null_top_k=5,
    ),
    "L": dict(
        num_hidden_layers=12,
        hidden_size=640,
        num_attention_heads=10,
        num_key_value_heads=2,
        num_experts=16,
        num_experts_per_tok=4,
        expert_intermediate_size=384,
        shared_intermediate_size=1024,
        num_null_experts=4,
        null_top_k=5,
    ),
}


class MoERouterConfig(PretrainedConfig):
    model_type = "moe_router_golfo"

    def __init__(
        self,
        vocab_size: int = 16384,
        max_position_embeddings: int = 1000,
        hidden_size: int = 512,
        num_hidden_layers: int = 14,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        num_experts: int = 64,
        num_experts_per_tok: int = 6,
        expert_intermediate_size: int = 160,
        shared_intermediate_size: int = 768,
        router_type: str = "r0_baseline",
        # R1: recurrent cross-layer router
        recurrent_dim: int = 64,
        # R2: perturbed cosine router
        cosine_proj_dim: int = 64,
        cosine_init_temp: float = 4.0,
        cosine_max_temp: float = 20.0,
        cosine_ortho_coef: float = 0.01,
        # R3a: ReMoE ReLU routing
        remoe_init_bias: float = -0.08,
        remoe_l1_init: float = 0.005,
        remoe_l1_alpha: float = 0.005,
        remoe_k_cap: int = 16,
        # R3b / R5: Null experts & Wave 2 variants
        num_null_experts: int = 16,
        null_top_k: int = 7,
        null_bias_lr: float = 0.005,
        wide_num_null_experts: int = 32,
        wide_null_top_k: int = 9,
        global_null_top_k_8: int = 8,
        bayes_ts_scale: float = 0.10,
        bayes_kl_coef: float = 1e-4,
        tequila_lambda: float = 1e-2,
        qapt_start_frac: float = 0.20,
        qapt_ramp_frac: float = 0.04,
        full_cosine_init_temp: float = 12.0,
        full_cosine_max_temp: float = 32.0,
        full_cosine_ortho_coef: float = 0.005,
        # R4: Context-aware causal router
        context_conv_kernel: int = 4,
        context_dim: int = 64,
        # Balancing & stability
        bias_update_rate: float = 0.002,
        aux_loss_coef: float = 0.001,
        z_loss_coef: float = 1e-4,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        doc_mask: bool = True,
        tie_word_embeddings: bool = False,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        **kwargs,
    ):
        if router_type not in ROUTER_TYPES:
            raise ValueError(f"router_type inválido: {router_type}. Usa uno de {ROUTER_TYPES}")
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = int(vocab_size)
        self.max_position_embeddings = int(max_position_embeddings)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.num_experts = int(num_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.expert_intermediate_size = int(expert_intermediate_size)
        self.shared_intermediate_size = int(shared_intermediate_size)
        self.router_type = str(router_type)

        self.recurrent_dim = int(recurrent_dim)
        self.cosine_proj_dim = int(cosine_proj_dim)
        self.cosine_init_temp = float(cosine_init_temp)
        self.cosine_max_temp = float(cosine_max_temp)
        self.cosine_ortho_coef = float(cosine_ortho_coef)

        self.remoe_init_bias = float(remoe_init_bias)
        self.remoe_l1_init = float(remoe_l1_init)
        self.remoe_l1_alpha = float(remoe_l1_alpha)
        self.remoe_k_cap = int(remoe_k_cap)

        self.num_null_experts = int(num_null_experts)
        self.null_top_k = int(null_top_k)
        self.null_bias_lr = float(null_bias_lr)
        self.wide_num_null_experts = int(wide_num_null_experts)
        self.wide_null_top_k = int(wide_null_top_k)
        self.global_null_top_k_8 = int(global_null_top_k_8)
        self.bayes_ts_scale = float(bayes_ts_scale)
        self.bayes_kl_coef = float(bayes_kl_coef)
        self.tequila_lambda = float(tequila_lambda)
        self.qapt_start_frac = float(qapt_start_frac)
        self.qapt_ramp_frac = float(qapt_ramp_frac)
        self.full_cosine_init_temp = float(full_cosine_init_temp)
        self.full_cosine_max_temp = float(full_cosine_max_temp)
        self.full_cosine_ortho_coef = float(full_cosine_ortho_coef)

        self.context_conv_kernel = int(context_conv_kernel)
        self.context_dim = int(context_dim)

        self.bias_update_rate = float(bias_update_rate)
        self.aux_loss_coef = float(aux_loss_coef)
        self.z_loss_coef = float(z_loss_coef)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.doc_mask = bool(doc_mask)

        self.auto_map = {
            "AutoConfig": "configuration_moe_router.MoERouterConfig",
            "AutoModelForCausalLM": "modeling_moe_router.MoERouterForCausalLM",
        }


def make_config(preset: str = "M", router_type: str = "r0_baseline", **overrides) -> MoERouterConfig:
    if preset not in PRESETS:
        raise ValueError(f"Preset desconocido: {preset}. Opciones: {list(PRESETS)}")
    cfg_kwargs = dict(PRESETS[preset])
    cfg_kwargs["router_type"] = router_type
    cfg_kwargs.update(overrides)
    return MoERouterConfig(**cfg_kwargs)
