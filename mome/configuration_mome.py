"""Serializable Minigolfo model recipes. Layer indices are zero-based."""

from transformers import PretrainedConfig

PRESETS = (
    "baseline_ref",
    "baseline_mome",
    "baseline_mome_adamw_uniform",
    "mome_super",
    "mome_super_noptr",
    "mome_super_dense_ablation",
    "mome_ultra",
    "mome_ultra_nomome",
    "mome_ultra_v2",
)


class MoMEGolfoConfig(PretrainedConfig):
    model_type = "mome_golfo"

    def __init__(
        self,
        preset="baseline_mome",
        vocab_size=16384,
        hidden_size=None,
        num_hidden_layers=None,
        num_attention_heads=None,
        num_key_value_heads=None,
        head_dim=None,
        intermediate_size=None,
        max_position_embeddings=1000,
        rope_theta=10000.0,
        bos_token_id=0,
        eos_token_id=1,
        use_mome=None,
        mome_layers=None,
        mome_slots=None,
        mome_topk=2,
        memory_init=None,
        use_bigram_mome=None,
        bigram_layers=None,
        bigram_buckets=None,
        bigram_slots=12,
        bigram_topk=2,
        use_pointer_head=None,
        pointer_heads=None,
        pointer_dim=None,
        use_suffix_copy=None,
        use_doc_mask=None,
        use_qk_norm=None,
        use_gated_attention=None,
        gated_attention_per_head=None,
        use_unet=None,
        use_x0=None,
        use_v0=None,
        use_canon=None,
        canon_kernel=4,
        num_moe_experts=None,
        moe_topk=None,
        moe_expert_dim=None,
        moe_shared_dim=None,
        moe_aux_loss_coef=None,
        moe_bias_lr=None,
        use_mome_shared_slot=None,
        use_dual_bigram=None,
        use_trigram_mome=False,
        use_mome_kv=None,
        use_rosa=None,
        use_adaptive_head=None,
        use_shared_spline=None,
        use_smear_gate=None,
        use_resid_lambdas=None,
        xsa_mode="off",
        **kwargs,
    ):
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset}")
        kwargs.update(
            tie_word_embeddings=True,
            use_cache=False,
            auto_map={
                "AutoConfig": "configuration_mome.MoMEGolfoConfig",
                "AutoModelForCausalLM": "modeling_mome.MoMEGolfoForCausalLM",
            },
        )
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id, **kwargs)
        self.preset = preset
        v2 = preset == "mome_ultra_v2"
        ultra = preset.startswith("mome_ultra")
        modern = preset.startswith(("mome_super", "mome_ultra"))
        memory = preset not in ("baseline_ref", "mome_super_dense_ablation", "mome_ultra_nomome")

        def default(value, fallback=modern):
            return fallback if value is None else value

        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.hidden_size = default(hidden_size, 640 if modern else 768)
        self.num_hidden_layers = n = default(num_hidden_layers, 18 if ultra else (16 if modern else 12))
        self.intermediate_size = default(intermediate_size, 1536 if modern else 3072)
        self.num_attention_heads = h = default(num_attention_heads, 8 if ultra else (10 if modern else 12))
        self.num_key_value_heads = kv = default(num_key_value_heads, max(h // 2, 1) if modern else h)
        self.head_dim = default(
            head_dim,
            min(64, self.hidden_size // h) if ultra else self.hidden_size // h,
        )
        self.use_mome = default(use_mome, memory)
        self.use_bigram_mome = default(use_bigram_mome, modern and memory)
        self.mome_layers = list(default(mome_layers, range(1, n, 2))) if self.use_mome else []
        default_bigram_layers = range(0, n, 2) if ultra else range(2, n, 2)
        self.bigram_layers = (
            list(default(bigram_layers, default_bigram_layers)) if self.use_bigram_mome else []
        )
        self.mome_slots = default(mome_slots, 24 if modern else 12)
        self.mome_topk = mome_topk
        self.bigram_buckets = default(bigram_buckets, (12 if ultra else 6) * vocab_size)
        self.trigram_layers = [
            i for i in self.bigram_layers if use_trigram_mome and i % 2 == 0 and 2 * i >= n
        ]
        self.trigram_slots = 6
        self.trigram_buckets = max(2, self.bigram_buckets // 2)
        self.bigram_slots = bigram_slots
        self.bigram_topk = bigram_topk
        self.memory_init = memory_init
        self.use_mome_shared_slot = default(use_mome_shared_slot, v2)
        self.use_dual_bigram = default(use_dual_bigram, v2)
        self.use_trigram_mome = use_trigram_mome
        self.use_mome_kv = default(use_mome_kv, v2)
        self.use_rosa = default(use_rosa, v2)
        self.use_shared_spline = default(use_shared_spline, v2)
        self.use_smear_gate = default(use_smear_gate, v2)
        self.use_resid_lambdas = default(use_resid_lambdas, v2)
        if xsa_mode not in ("off", "bigram_only", "all"):
            raise ValueError(f"Unknown XSA mode {xsa_mode}")
        self.xsa_mode = xsa_mode
        adaptive = default(use_adaptive_head, v2)
        self.use_pointer_head = default(
            use_pointer_head, adaptive or (modern and preset != "mome_super_noptr")
        )
        self.use_adaptive_head = self.use_pointer_head and adaptive
        self.pointer_heads = default(pointer_heads, 4 if ultra else 1)
        self.pointer_dim = default(pointer_dim, 32 if ultra else 64)
        self.use_suffix_copy = default(use_suffix_copy, ultra)
        self.use_doc_mask = default(use_doc_mask)
        self.use_qk_norm = default(use_qk_norm)
        self.use_gated_attention = default(use_gated_attention)
        self.gated_attention_per_head = default(gated_attention_per_head, ultra)
        self.use_unet = default(use_unet)
        self.use_x0 = default(use_x0)
        self.use_v0 = default(use_v0)
        self.use_canon = default(use_canon)
        self.canon_kernel = canon_kernel
        self.num_moe_experts = default(num_moe_experts, 32 if ultra else 0)
        self.moe_topk = default(moe_topk, 3 if self.num_moe_experts > 0 else 0)
        self.moe_expert_dim = default(moe_expert_dim, 384 if self.num_moe_experts > 0 else 0)
        self.moe_shared_dim = default(moe_shared_dim, 1024 if self.num_moe_experts > 0 else 0)
        self.moe_aux_loss_coef = default(moe_aux_loss_coef, 0.005 if self.num_moe_experts > 0 else 0.0)
        self.moe_bias_lr = default(moe_bias_lr, 0.005 if self.num_moe_experts > 0 else 0.0)
        if (
            min(
                n,
                h,
                kv,
                self.head_dim,
                self.hidden_size,
                self.intermediate_size,
                self.pointer_heads,
                self.pointer_dim,
                canon_kernel,
                max_position_embeddings,
                rope_theta,
            )
            <= 0
            or h % kv
            or self.head_dim % 2
            or (not ultra and self.hidden_size != h * self.head_dim)
            or self.bigram_buckets < 2
            or not 1 <= mome_topk <= self.mome_slots
            or not 1 <= bigram_topk <= bigram_slots
            or (memory_init is not None and memory_init <= 0)
            or self.num_moe_experts < 0
            or (
                self.num_moe_experts > 0
                and (
                    not 1 <= self.moe_topk <= self.num_moe_experts
                    or self.moe_expert_dim <= 0
                    or self.moe_shared_dim < 0
                    or self.moe_aux_loss_coef < 0
                    or self.moe_bias_lr < 0
                )
            )
        ):
            raise ValueError("Invalid dimensions, head grouping, memory, MoE or RoPE settings")
        for layers in (self.mome_layers, self.bigram_layers):
            if len(set(layers)) != len(layers) or not set(layers).issubset(range(n)):
                raise ValueError("Invalid memory layers")

    @property
    def modern(self):
        return self.preset.startswith(("mome_super", "mome_ultra"))
