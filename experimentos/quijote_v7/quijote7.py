"""Folded Quijote V7 for Hugging Face. Inference uses only PyTorch and transformers.

The shared FFN keeps its original width when the routed experts are split.
Echo and the causal copy/suffix readout are inherited from Quijote V6 and V5.
"""
from torch import nn

try:
    from .quijote5 import Block
    from .quijote6 import Quijote6, Quijote6Config
except ImportError:
    if __package__:
        raise
    from quijote5 import Block
    from quijote6 import Quijote6, Quijote6Config


class Quijote7Config(Quijote6Config):
    model_type = "quijote7"

    def __init__(self, experts=64, expert_dim=256, topk=4, shared_dim=512,
                 hierarchy="echo", **kwargs):
        super().__init__(experts=experts, expert_dim=expert_dim, topk=topk,
                         hierarchy=hierarchy, **kwargs)
        if shared_dim != 2 * expert_dim or topk != 4 or hierarchy != "echo":
            raise ValueError("Expected Echo with four half-width routes")
        self.shared_dim = shared_dim


class Quijote7(Quijote6):
    config_class = Quijote7Config

    def __init__(self, config):
        super().__init__(config)
        block: Block
        for block in self.layers:
            block.up = nn.Linear(config.hidden_size, config.shared_dim, bias=False)
            block.down = nn.Linear(config.shared_dim, config.hidden_size, bias=False)
