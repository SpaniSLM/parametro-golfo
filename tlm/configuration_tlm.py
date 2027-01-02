"""Hugging Face configuration for the controlled baseline and gated TLM."""
import math

from transformers import PretrainedConfig

from .schedules import compute_tapered_counts, compute_tapered_widths, validate_widths


class TaperedLMConfig(PretrainedConfig):
    model_type = "tapered_lm"

    def __init__(self, arch="baseline", vocab_size=16384, hidden_size=None, num_hidden_layers=None,
                 num_attention_heads=None, num_key_value_heads=None, intermediate_size=None,
                 max_position_embeddings=1000, rope_theta=10000.0, schedule="cosine",
                 start_mult=1.5, end_mult=0.5, align=16, sigmoid_k=10.0, mlp_dims=None,
                 use_x0_residual=None, use_value_residual=None, bos_token_id=0,
                 eos_token_id=1, reverse=False, use_canon_conv=True, canon_kernel_size=4,
                 use_unet_skip=False, moe_mean_experts=16, moe_top_k=2, moe_expert_dim=640,
                 moe_shared_dim=640, moe_count_schedule=None, moe_count_start_mult=1.5,
                 moe_count_end_mult=0.5, moe_expert_counts=None, moe_width_schedule="uniform",
                 moe_width_start_mult=1.0, moe_width_end_mult=1.0, moe_expert_dims=None,
                 moe_shared_dims=None, moe_aux_loss_coef=0.005, moe_bias_lr=0.005,
                 moe_router_act="sigmoid", **kwargs):
        if arch not in ("baseline", "tlm_gated", "tlm_v2", "tlm_moe"):
            raise ValueError(f"Unknown arch: {arch}")
        gated = arch != "baseline"
        modern = arch in ("tlm_v2", "tlm_moe")
        if use_x0_residual is None:
            use_x0_residual = modern
        if use_value_residual is None:
            use_value_residual = modern
        if not gated and (use_x0_residual or use_value_residual):
            raise ValueError("Residual blends require tlm_gated")
        kwargs.update(tie_word_embeddings=True, use_cache=False, auto_map={
            "AutoConfig": "configuration_tlm.TaperedLMConfig",
            "AutoModelForCausalLM": "modeling_tlm.TaperedLMForCausalLM",
        })
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id, **kwargs)
        self.arch = arch
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.hidden_size = (640 if gated else 768) if hidden_size is None else hidden_size
        self.num_hidden_layers = (16 if gated else 12) if num_hidden_layers is None else num_hidden_layers
        self.num_attention_heads = (10 if gated else 12) if num_attention_heads is None else num_attention_heads
        if num_key_value_heads is None:
            num_key_value_heads = self.num_attention_heads // 2 if gated else self.num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        if (min(self.hidden_size, self.num_attention_heads, num_key_value_heads, vocab_size,
                max_position_embeddings, rope_theta) <= 0 or self.num_attention_heads % num_key_value_heads
                or self.hidden_size % (2 * self.num_attention_heads)
                or (not gated and num_key_value_heads != self.num_attention_heads)):
            raise ValueError("Invalid dimensions, head grouping or RoPE settings")
        if intermediate_size is None:
            intermediate_size = 1984 if gated else 3072
        self.intermediate_size = intermediate_size
        self.schedule, self.start_mult, self.end_mult = schedule, start_mult, end_mult
        self.align, self.sigmoid_k = align, sigmoid_k
        self.use_x0_residual, self.use_value_residual = use_x0_residual, use_value_residual
        if reverse:
            self.reverse = True
        if modern:
            if type(canon_kernel_size) is not int or canon_kernel_size < 1:
                raise ValueError("Expected positive Canon kernel size")
            self.use_canon_conv, self.canon_kernel_size = use_canon_conv, canon_kernel_size
            self.use_unet_skip = use_unet_skip
        if arch == "tlm_moe":
            if moe_router_act not in ("sigmoid", "softmax"):
                raise ValueError("Unknown router activation")
            if any(not math.isfinite(x) or x < 0 for x in (moe_aux_loss_coef, moe_bias_lr)):
                raise ValueError("Invalid MoE loss coefficient or bias learning rate")
            self.moe_router_act = moe_router_act
            self.moe_aux_loss_coef, self.moe_bias_lr = moe_aux_loss_coef, moe_bias_lr
            self.moe_mean_experts, self.moe_top_k = moe_mean_experts, moe_top_k
            self.moe_expert_dim, self.moe_shared_dim = moe_expert_dim, moe_shared_dim
            self.moe_count_schedule = schedule if moe_count_schedule is None else moe_count_schedule
            self.moe_count_start_mult, self.moe_count_end_mult = moe_count_start_mult, moe_count_end_mult
            self.moe_width_schedule = moe_width_schedule
            self.moe_width_start_mult, self.moe_width_end_mult = moe_width_start_mult, moe_width_end_mult
            self.moe_expert_counts = compute_tapered_counts(
                self.num_hidden_layers, moe_mean_experts, self.moe_count_schedule,
                moe_count_start_mult, moe_count_end_mult, moe_top_k, sigmoid_k, reverse=reverse)

            def dimensions(mean):
                return compute_tapered_widths(self.num_hidden_layers, mean, moe_width_schedule,
                                              moe_width_start_mult, moe_width_end_mult, 16,
                                              sigmoid_k, reverse=reverse)

            self.moe_expert_dims = dimensions(moe_expert_dim)
            self.moe_shared_dims = dimensions(moe_shared_dim)
            for given, expected in ((moe_expert_counts, self.moe_expert_counts),
                                    (moe_expert_dims, self.moe_expert_dims),
                                    (moe_shared_dims, self.moe_shared_dims)):
                if given is not None and list(given) != expected:
                    raise ValueError("Serialized MoE dimensions disagree with schedule")
            return
        widths = compute_tapered_widths(self.num_hidden_layers, intermediate_size, schedule,
                                        start_mult, end_mult, align, sigmoid_k, reverse=reverse)
        if mlp_dims is not None:
            validate_widths(mlp_dims, self.num_hidden_layers, intermediate_size, align,
                            widths[0], widths[-1], reverse=reverse)
            if list(mlp_dims) != widths:
                raise ValueError("Serialized mlp_dims disagree with schedule")
        self.mlp_dims = widths
