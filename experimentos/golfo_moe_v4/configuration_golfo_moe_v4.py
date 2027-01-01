"""Configuración Hugging Face autocontenida para GolfoMoEV4 (Vía 2 custom v4, trust_remote_code=True)."""
from __future__ import annotations

from transformers import PretrainedConfig


class GolfoMoEV4Config(PretrainedConfig):
    model_type = "golfo_moe_v4"

    def __init__(
        self,
        vocab_size: int = 16384,
        max_position_embeddings: int = 1000,
        num_hidden_layers: int = 14,
        hidden_size: int = 320,
        attn_dim: int = 256,
        head_dim: int = 64,
        num_key_value_heads: int = 2,
        shared_intermediate_size: int = 384,
        moe_intermediate_size: int = 256,
        n_routed_experts: int = 64,
        num_experts_per_tok: int = 3,
        first_k_dense_replace: int = 0,
        use_shared_gate: bool = True,
        ffn_act: str = "splinekan7",  # "splinekan7" | "relu2"
        # Attention & residual connections
        use_qk_norm: bool = True,
        use_xsa: bool = True,
        use_doc_mask: bool = True,
        use_gated_attention: bool = True,
        use_value_residual: bool = True,
        use_unet_skips: bool = True,
        use_x0_residual: bool = True,
        use_readout_skip: bool = True,
        conv_kernel_size: int = 4,
        # Layer-0 lexical memory (lex_v5) + PLE + Multi-depth Engram + dual-depth ROSA
        use_smear: bool = True,
        use_lag2: bool = True,
        lex_buckets: int = 262144,
        lex_dim: int = 64,
        ple_rank: int = 32,
        engram_layers: tuple[int, ...] | list[int] = (2, 6, 10),
        engram_buckets: int = 131072,
        engram_dim: int = 48,
        engram_conv_kernel: int = 4,
        use_rosa: bool = True,
        rosa_mid_layer: int = 7,
        rosa_max_order: int = 4,
        # Multi-branch adaptive output (gen + 2-head multilayer pointer + 5 suffix branches)
        pointer_dim: int = 64,
        pointer_heads: int = 2,
        pointer_mid_layer: int = 7,
        pointer_dist_buckets: int = 32,
        pointer_init_temp: float = 1.65,
        use_suffix_branches: bool = True,
        suffix_recency_decay: float = 0.002,
        final_logit_softcap: float = 30.0,
        # Standard HF fields
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        initializer_range: float = 0.02,
        tie_word_embeddings: bool = False,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        use_cache: bool = False,
        **kwargs,
    ):
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.attn_dim = attn_dim if attn_dim > 0 else hidden_size
        self.head_dim = head_dim
        assert self.attn_dim % self.head_dim == 0
        self.num_attention_heads = self.attn_dim // self.head_dim
        self.num_key_value_heads = num_key_value_heads
        assert self.num_attention_heads % self.num_key_value_heads == 0

        self.shared_intermediate_size = shared_intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.first_k_dense_replace = first_k_dense_replace
        self.use_shared_gate = use_shared_gate
        self.ffn_act = ffn_act

        self.use_qk_norm = use_qk_norm
        self.use_xsa = use_xsa
        self.use_doc_mask = use_doc_mask
        self.use_gated_attention = use_gated_attention
        self.use_value_residual = use_value_residual
        self.use_unet_skips = use_unet_skips
        self.use_x0_residual = use_x0_residual
        self.use_readout_skip = use_readout_skip
        self.conv_kernel_size = conv_kernel_size

        self.use_smear = use_smear
        self.use_lag2 = use_lag2
        self.lex_buckets = lex_buckets
        self.lex_dim = lex_dim
        self.ple_rank = ple_rank
        self.engram_layers = tuple(int(i) for i in engram_layers)
        self.engram_buckets = engram_buckets
        self.engram_dim = engram_dim
        self.engram_conv_kernel = engram_conv_kernel
        self.use_rosa = use_rosa
        self.rosa_mid_layer = rosa_mid_layer
        self.rosa_max_order = rosa_max_order

        self.pointer_dim = pointer_dim
        self.pointer_heads = pointer_heads
        self.pointer_mid_layer = pointer_mid_layer
        self.pointer_dist_buckets = pointer_dist_buckets
        self.pointer_init_temp = pointer_init_temp
        self.use_suffix_branches = use_suffix_branches
        self.suffix_recency_decay = suffix_recency_decay
        self.final_logit_softcap = final_logit_softcap

        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.initializer_range = initializer_range

        self.auto_map = {
            "AutoConfig": "configuration_golfo_moe_v4.GolfoMoEV4Config",
            "AutoModelForCausalLM": "modeling_golfo_moe_v4.GolfoMoEV4ForCausalLM",
        }


def get_preset_config(name: str) -> GolfoMoEV4Config:
    if name == "golfo_moe_v4_14l_d640_32e_500m":
        # Preset #1 para la NUEVA regla de 500.000 filas (1,0 época exacta, 0 filas repetidas!):
        # 14L d=640, GQA 10/2 (Q=640/KV=128, hd=64), 14/14 capas MoE-32 top-4 (576) + shared gated (768)
        # + Spline-KAN7 + lex_v5 (8×262k×64) + PLE-32 + Engram [2,6,10] + ROSA dual + 8 ramas.
        # ~82 M matmul activos -> 500 M tokens exactos (0 repetición) <= 3,00e17 estrictos!
        return GolfoMoEV4Config(
            num_hidden_layers=14,
            hidden_size=640,
            attn_dim=640,
            head_dim=64,
            num_key_value_heads=2,
            shared_intermediate_size=768,
            moe_intermediate_size=576,
            n_routed_experts=32,
            num_experts_per_tok=4,
            first_k_dense_replace=0,
            lex_buckets=262144,
            lex_dim=64,
            ple_rank=32,
            engram_layers=(2, 6, 10),
            engram_buckets=131072,
            engram_dim=48,
            rosa_mid_layer=7,
            pointer_mid_layer=7,
        )
    if name == "golfo_moe_v4_14l_d512_48e_750m":
        # Preset ~1,5 épocas sobre las primeras 500.000 filas (en orden, con vuelta declarada):
        # 14L d=512, GQA 8/2 (Q=512/KV=128, hd=64), 14/14 capas MoE-48 top-3 (512) + shared gated (512)
        # ~54 M matmul activos -> ~750-780 M tokens (~1,5x sobre 500k filas únicas) <= 3,00e17 estrictos!
        return GolfoMoEV4Config(
            num_hidden_layers=14,
            hidden_size=512,
            attn_dim=512,
            head_dim=64,
            num_key_value_heads=2,
            shared_intermediate_size=512,
            moe_intermediate_size=512,
            n_routed_experts=48,
            num_experts_per_tok=3,
            first_k_dense_replace=0,
            lex_buckets=262144,
            lex_dim=64,
            ple_rank=32,
            engram_layers=(2, 6, 10),
            engram_buckets=131072,
            engram_dim=48,
            rosa_mid_layer=7,
            pointer_mid_layer=7,
        )
    if name == "golfo_moe_v4_14l_64e_top3":
        # Preset principal V4:
        # 14L d=320, atención desacoplada Q=256/KV=128 (GQA 4/2, hd=64), 14/14 capas MoE-64 top-3 (256)
        # + experto compartido con puerta (384) + Spline-KAN7 compartida por capa
        # + lex_v5 (8 tablas coprimas 262k×64 UTF-8 ByteLevel) + PLE rank-32 en capas 1..13
        # + DeepSeek Engram en capas [2, 6, 10] + ROSA dual (L0 crudo + L7 contextual)
        # + salida adaptativa de 8 ramas (gen + 2 cabezas ptr multicapa + 5 sufijos exactos 1..5-6g)
        # ~21 M params matmul activos / ~400+ M totales -> ~1,90-1,98 B tokens (shards 0..3) bajo <=3e17!
        return GolfoMoEV4Config(
            num_hidden_layers=14,
            hidden_size=320,
            attn_dim=256,
            head_dim=64,
            num_key_value_heads=2,
            shared_intermediate_size=384,
            moe_intermediate_size=256,
            n_routed_experts=64,
            num_experts_per_tok=3,
            first_k_dense_replace=0,
            lex_buckets=262144,
            lex_dim=64,
            ple_rank=32,
            engram_layers=(2, 6, 10),
            engram_buckets=131072,
            engram_dim=48,
            rosa_mid_layer=7,
            pointer_mid_layer=7,
        )
    if name == "golfo_moe_v4_14l_64e_top2":
        # Variante top-2 con expertos más anchos (64×384 top-2, mismos FLOPs activos, mayor capacidad total)
        return GolfoMoEV4Config(
            num_hidden_layers=14,
            hidden_size=320,
            attn_dim=256,
            head_dim=64,
            num_key_value_heads=2,
            shared_intermediate_size=384,
            moe_intermediate_size=384,
            n_routed_experts=64,
            num_experts_per_tok=2,
            first_k_dense_replace=0,
            lex_buckets=262144,
            lex_dim=64,
            ple_rank=32,
            engram_layers=(2, 6, 10),
            engram_buckets=131072,
            engram_dim=48,
            rosa_mid_layer=7,
            pointer_mid_layer=7,
        )
    if name == "golfo_moe_v4_12l_48e_top2":
        # Variante más rápida/ligera (~1,98 B tokens en <2,5h A100, similar a engram-moe-20m pero con lex_v5+Engram+NorMuon V5)
        return GolfoMoEV4Config(
            num_hidden_layers=12,
            hidden_size=320,
            attn_dim=256,
            head_dim=64,
            num_key_value_heads=2,
            shared_intermediate_size=448,
            moe_intermediate_size=384,
            n_routed_experts=48,
            num_experts_per_tok=2,
            first_k_dense_replace=0,
            lex_buckets=262144,
            lex_dim=64,
            ple_rank=32,
            engram_layers=(1, 5, 9),
            engram_buckets=131072,
            engram_dim=48,
            rosa_mid_layer=6,
            pointer_mid_layer=6,
        )
    raise ValueError(f"Preset desconocido: {name}")


PRESET_NAMES = (
    "golfo_moe_v4_14l_d640_32e_500m",
    "golfo_moe_v4_14l_d512_48e_750m",
    "golfo_moe_v4_14l_64e_top3",
    "golfo_moe_v4_14l_64e_top2",
    "golfo_moe_v4_12l_48e_top2",
)
