"""Serializable Minigolfo model recipes. Layer indices are zero-based."""

from transformers import PretrainedConfig

PRESETS = (
    "baseline_ref",
    "baseline_mome",
    "baseline_mome_adamw_uniform",
    "mome_super",
    "mome_super_noptr",
    "mome_super_dense_ablation",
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
        pointer_dim=64,
        use_doc_mask=None,
        use_qk_norm=None,
        use_gated_attention=None,
        use_unet=None,
        use_x0=None,
        use_v0=None,
        use_canon=None,
        canon_kernel=4,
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
        modern = preset.startswith("mome_super")
        memory = preset not in ("baseline_ref", "mome_super_dense_ablation")

        def default(value, fallback=modern):
            return fallback if value is None else value

        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.hidden_size = default(hidden_size, 640 if modern else 768)
        self.num_hidden_layers = n = default(num_hidden_layers, 16 if modern else 12)
        self.intermediate_size = default(intermediate_size, 1536 if modern else 3072)
        self.num_attention_heads = h = default(num_attention_heads, 10 if modern else 12)
        self.num_key_value_heads = kv = default(num_key_value_heads, max(h // 2, 1) if modern else h)
        self.use_mome = default(use_mome, memory)
        self.use_bigram_mome = default(use_bigram_mome, modern and memory)
        self.mome_layers = list(default(mome_layers, range(1, n, 2))) if self.use_mome else []
        self.bigram_layers = list(default(bigram_layers, range(2, n, 2))) if self.use_bigram_mome else []
        self.mome_slots = default(mome_slots, 24 if modern else 12)
        self.mome_topk = mome_topk
        self.bigram_buckets = default(bigram_buckets, 6 * vocab_size)
        self.bigram_slots = bigram_slots
        self.bigram_topk = bigram_topk
        self.memory_init = memory_init
        self.use_pointer_head = default(use_pointer_head, modern and preset != "mome_super_noptr")
        self.pointer_dim = pointer_dim
        self.use_doc_mask = default(use_doc_mask)
        self.use_qk_norm = default(use_qk_norm)
        self.use_gated_attention = default(use_gated_attention)
        self.use_unet = default(use_unet)
        self.use_x0 = default(use_x0)
        self.use_v0 = default(use_v0)
        self.use_canon = default(use_canon)
        self.canon_kernel = canon_kernel
        if (
            min(
                n,
                h,
                kv,
                self.hidden_size,
                self.intermediate_size,
                pointer_dim,
                canon_kernel,
                max_position_embeddings,
                rope_theta,
            )
            <= 0
            or h % kv
            or self.hidden_size % (2 * h)
            or self.bigram_buckets < 2
            or not 1 <= mome_topk <= self.mome_slots
            or not 1 <= bigram_topk <= bigram_slots
            or (memory_init is not None and memory_init <= 0)
        ):
            raise ValueError("Invalid dimensions, head grouping, memory or RoPE settings")
        for layers in (self.mome_layers, self.bigram_layers):
            if len(set(layers)) != len(layers) or not set(layers).issubset(range(n)):
                raise ValueError("Invalid memory layers")

    @property
    def modern(self):
        return self.preset.startswith("mome_super")
