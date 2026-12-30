"""Configuración Hugging Face autocontenida para GolfoMoE (Vía 2 custom, trust_remote_code=True)."""
from __future__ import annotations

from transformers import PretrainedConfig


class GolfoMoEConfig(PretrainedConfig):
    model_type = "golfo_moe"

    def __init__(
        self,
        vocab_size: int = 16384,
        max_position_embeddings: int = 1000,
        num_hidden_layers: int = 14,
        hidden_size: int = 512,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        intermediate_size: int = 2048,
        shared_intermediate_size: int = 512,
        moe_intermediate_size: int = 384,
        n_routed_experts: int = 48,
        num_experts_per_tok: int = 4,
        first_k_dense_replace: int = 1,
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 1.0,
        use_qk_norm: bool = True,
        use_xsa: bool = True,
        use_doc_mask: bool = True,
        use_gated_attention: bool = True,
        use_value_residual: bool = True,
        use_unet_skips: bool = True,
        use_x0_residual: bool = True,
        use_smear: bool = True,
        bigram_vocab_size: int = 65536,
        bigram_dim: int = 64,
        pointer_heads: int = 4,
        pointer_dim: int = 32,
        pointer_init_temp: float = 1.65,
        conv_kernel_size: int = 4,
        final_logit_softcap: float = 30.0,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        initializer_range: float = 0.02,
        tie_word_embeddings: bool = False,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        **kwargs,
    ):
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.first_k_dense_replace = first_k_dense_replace
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor
        self.use_qk_norm = use_qk_norm
        self.use_xsa = use_xsa
        self.use_doc_mask = use_doc_mask
        self.use_gated_attention = use_gated_attention
        self.use_value_residual = use_value_residual
        self.use_unet_skips = use_unet_skips
        self.use_x0_residual = use_x0_residual
        self.use_smear = use_smear
        self.bigram_vocab_size = bigram_vocab_size
        self.bigram_dim = bigram_dim
        self.pointer_heads = pointer_heads
        self.pointer_dim = pointer_dim
        self.pointer_init_temp = pointer_init_temp
        self.conv_kernel_size = conv_kernel_size
        self.final_logit_softcap = final_logit_softcap
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.initializer_range = initializer_range

        self.auto_map = {
            "AutoConfig": "configuration_golfo_moe.GolfoMoEConfig",
            "AutoModelForCausalLM": "modeling_golfo_moe.GolfoMoEForCausalLM",
        }

    @property
    def head_dim(self) -> int:
        assert self.hidden_size % self.num_attention_heads == 0
        return self.hidden_size // self.num_attention_heads

    @property
    def num_moe_layers(self) -> int:
        return max(self.num_hidden_layers - self.first_k_dense_replace, 0)


def get_preset_config(name: str) -> GolfoMoEConfig:
    if name == "golfo_moe_v3_14l_48e":
        # Candidato principal Vía 2 (V3):
        # 14 capas × d=512, GQA 8/2, untied, 1 capa densa ReLU² (2048) + 13 capas MoE (shared 512 + 48×384 top-4)
        # + BigramHash 65k×64 + SmearGate + Canon Conv1d(k=4, <eos>) + DocMask + XSA + ValueRes + U-Net + GatedAttn
        # + Puntero causal de copia (4×32, <eos>) + Softcap=30.0.
        # ~60,3 M activos / ~285,2 M totales (4,73x) -> a ~810 M tokens cumple <=3,00e17 tanto en 6ND como en auditoría estricta.
        return GolfoMoEConfig(
            num_hidden_layers=14,
            hidden_size=512,
            num_attention_heads=8,
            num_key_value_heads=2,
            intermediate_size=2048,
            shared_intermediate_size=512,
            moe_intermediate_size=384,
            n_routed_experts=48,
            num_experts_per_tok=4,
            first_k_dense_replace=1,
            tie_word_embeddings=False,
        )
    if name == "golfo_moe_v3_14l_32e":
        # Variante 32 expertos (menos coste NS en expertos, ~218 M totales, ~60,2 M activos -> hasta ~825 M tokens estrictos)
        return GolfoMoEConfig(
            num_hidden_layers=14,
            hidden_size=512,
            num_attention_heads=8,
            num_key_value_heads=2,
            intermediate_size=2048,
            shared_intermediate_size=512,
            moe_intermediate_size=384,
            n_routed_experts=32,
            num_experts_per_tok=4,
            first_k_dense_replace=1,
            tie_word_embeddings=False,
        )
    if name == "golfo_moe_12l_64e":
        # Preset previo sin puntero ni pares (para ablación controlada de piezas)
        return GolfoMoEConfig(
            num_hidden_layers=12,
            hidden_size=512,
            num_attention_heads=8,
            num_key_value_heads=2,
            intermediate_size=2304,
            shared_intermediate_size=768,
            moe_intermediate_size=384,
            n_routed_experts=64,
            num_experts_per_tok=4,
            first_k_dense_replace=1,
            use_xsa=False,
            use_doc_mask=False,
            use_smear=False,
            bigram_vocab_size=0,
            pointer_heads=0,
            tie_word_embeddings=True,
        )
    raise ValueError(f"Preset desconocido: {name}")


PRESET_NAMES = ("golfo_moe_v3_14l_48e", "golfo_moe_v3_14l_32e", "golfo_moe_12l_64e")
