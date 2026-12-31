"""Self-contained Hugging Face loader with the training-time CUDA precision."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .network import Decoder


class CompactConfig(PretrainedConfig):
    model_type = 'golfo-compact-moe-copy'

    def __init__(self, decoder=None, **kwargs):
        super().__init__(**kwargs)
        self.decoder = decoder or {}
        self.vocab_size = self.decoder.get('vocab', 16384)
        self.max_position_embeddings = self.decoder.get('context', 1000)
        self.use_cache = False


class CompactForCausalLM(PreTrainedModel):
    config_class = CompactConfig
    base_model_prefix = 'decoder'

    def __init__(self, config):
        super().__init__(config)
        self.decoder = Decoder(**config.decoder)
        self.post_init()

    def get_input_embeddings(self):
        return self.decoder.embedding

    def forward(self, input_ids, attention_mask=None, use_cache=None, **kwargs):
        if use_cache or kwargs.get('past_key_values') is not None:
            raise ValueError('This loader scores only full causal prefixes')
        if attention_mask is not None and (attention_mask[:, 1:] > attention_mask[:, :-1]).any():
            raise ValueError('Only right padding is supported')
        if input_ids.is_cuda:
            with torch.autocast('cuda', torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                scores = self.decoder.prediction_scores(input_ids)
        else:
            scores = self.decoder.prediction_scores(input_ids)
        return CausalLMOutput(logits=scores.float())