"""Dense causal LM with a C1 quadratic spline on every FFN hidden channel."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class SplineConfig(PretrainedConfig):
    model_type = "splinekan"

    def __init__(self, width=704, layers=12, hidden=2816, **kwargs):
        super().__init__(**kwargs)
        self.width, self.layers, self.hidden = width, layers, hidden
        self.vocab_size = 16384
        self.max_position_embeddings = 1000
        self.bos_token_id, self.eos_token_id = 0, 1
        self.use_cache = False


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x, c, s):
    a, b = x.chunk(2, -1)
    return (x * c + torch.cat((-b, a), -1) * s).to(x.dtype)


def spline(x, coeff):
    a, b, c = coeff.float().unbind()
    z = x.float()
    return (z * (a + b * z.relu() + c * (-z).relu())).to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, m = cfg.width, cfg.hidden
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, m, bias=False)
        self.down = nn.Linear(m, d, bias=False)
        self.coeff = nn.Parameter(torch.tensor([0.0, 1.0, 0.0])[:, None].repeat(1, m))
        self.gain = nn.Parameter(torch.ones(d // 64, 1, 1) * 1.5)

    def forward(self, x, c, s):
        B, T, D = x.shape
        q, k, v = [
            t.view(B, T, -1, 64).transpose(1, 2) for t in self.qkv(norm(x)).chunk(3, -1)
        ]
        q = rotate(norm(q), c, s) * self.gain.to(v.dtype)
        k = rotate(norm(k), c, s)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, D))
        return x + self.down(spline(self.up(norm(x)), self.coeff))


class SplineLM(PreTrainedModel):
    config_class = SplineConfig

    def __init__(self, config):
        super().__init__(config)
        self.emb = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.final = nn.RMSNorm(config.width, eps=1e-6)
        nn.init.normal_(self.emb.weight, std=0.02)
        for block in self.blocks:
            nn.init.zeros_(block.out.weight)
            nn.init.zeros_(block.down.weight)
        pos = torch.outer(
            torch.arange(1000).float(), 10000 ** (-torch.arange(32).float() / 32)
        ).repeat(1, 2)
        self.register_buffer("cos", pos.cos(), persistent=False)
        self.register_buffer("sin", pos.sin(), persistent=False)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, **kwargs):
        t = input_ids.shape[1]
        x = norm(self.emb(input_ids))
        for block in self.blocks:
            x = block(x, self.cos[:t], self.sin[:t])
        return CausalLMOutput(logits=F.linear(self.final(x), self.emb.weight))


SplineConfig.register_for_auto_class()
SplineLM.register_for_auto_class("AutoModelForCausalLM")
