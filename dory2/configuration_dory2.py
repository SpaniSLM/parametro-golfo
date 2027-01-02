from transformers import PretrainedConfig


DEFAULT_LAYER_TYPES = (
    ["linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp"]
    + [
        "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
        "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
        "linear_attention", "mlp",
    ]
    + ["linear_attention", "mlp", "linear_attention", "full_attention", "mlp", "linear_attention", "mlp"]
)

COMPACT_LAYER_TYPES = (
    ["linear_attention", "mlp", "linear_attention", "mlp"]
    + [
        "linear_attention", "mlp", "linear_attention", "full_attention",
        "mlp", "linear_attention", "full_attention", "mlp",
    ]
    + ["linear_attention", "mlp", "linear_attention", "mlp"]
)

NONLOOP_30_LAYER_TYPES = (
    ["linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp"]
    + [
        "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
        "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
        "linear_attention", "mlp", "linear_attention", "mlp",
    ]
    + [
        "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
        "linear_attention", "mlp", "linear_attention", "mlp",
    ]
)


class Dory2Config(PretrainedConfig):
    model_type = "dory2"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 640,
        num_hidden_layers: int | None = None,
        layer_types: list[str] | None = None,
        n_input_layers: int = 7,
        n_recurrent_layers: int = 12,
        n_output_layers: int = 7,
        n_recurrent_loops: int = 4,
        use_loop_conditioning: bool = True,
        loop_exit_prior: str = "first_only",
        num_attention_heads: int = 10,
        num_key_value_heads: int = 5,
        head_dim: int = 64,
        intermediate_size: int = 2560,
        hidden_act: str = "relu2",
        linear_num_value_heads: int = 20,
        linear_value_head_dim: int = 32,
        linear_num_key_heads: int = 4,
        linear_key_head_dim: int = 64,
        linear_conv_kernel_dim: int = 4,
        linear_num_householder: int = 3,
        loop_conditioning_hidden_size: int = 64,
        loop_conditioning_max_loops: int = 4,
        loop_adapter_rank: int = 32,
        loop_input_mixing: bool = True,
        rms_norm_eps: float = 1e-5,
        max_position_embeddings: int = 1000,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 1,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.layer_types = list(DEFAULT_LAYER_TYPES) if layer_types is None else list(layer_types)
        self.num_hidden_layers = len(self.layer_types) if num_hidden_layers is None else num_hidden_layers
        self.n_input_layers = n_input_layers
        self.n_recurrent_layers = n_recurrent_layers
        self.n_output_layers = n_output_layers
        self.n_recurrent_loops = n_recurrent_loops
        self.use_loop_conditioning = use_loop_conditioning
        self.loop_exit_prior = loop_exit_prior
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.linear_num_value_heads = linear_num_value_heads
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_num_householder = linear_num_householder
        self.loop_conditioning_hidden_size = loop_conditioning_hidden_size
        self.loop_conditioning_max_loops = loop_conditioning_max_loops
        self.loop_adapter_rank = loop_adapter_rank
        self.loop_input_mixing = loop_input_mixing
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )
