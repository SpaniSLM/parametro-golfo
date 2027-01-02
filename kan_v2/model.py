"""Five-knot channel KAN with lexical memory and causal copying."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class SplineConfig(PretrainedConfig):
    model_type = "lexical_splinekan"

    def __init__(self, width=704, layers=12, hidden=2560, buckets=65536, **kwargs):
        super().__init__(**kwargs)
        self.width, self.layers, self.hidden, self.buckets = (
            width,
            layers,
            hidden,
            buckets,
        )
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
    a, b, c, d, e, f, g = coeff.float().unbind()
    z = x.float()
    y = z * (a + b * z.relu() + c * (-z).relu())
    y = y + d * (z - 0.6).relu().square() + e * (-z - 0.6).relu().square()
    y = y + f * (z - 1.5).relu().square() + g * (-z - 1.5).relu().square()
    return y.to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg, first):
        super().__init__()
        d, m = cfg.width, cfg.hidden
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, m, bias=False)
        self.down = nn.Linear(m, d, bias=False)
        self.coeff = nn.Parameter(
            torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])[:, None].repeat(1, m)
        )
        self.gain = nn.Parameter(torch.full((d // 64, 1, 1), 1.5))
        self.mix = None if first else nn.Parameter(torch.full((d // 64, 1, 1), 0.15))
        self.skip = nn.Parameter(torch.zeros(d))

    def forward(self, x, x0, v0, c, s):
        B, T, D = x.shape
        x = x + self.skip * x0
        q, k, v = [
            t.view(B, T, -1, 64).transpose(1, 2) for t in self.qkv(norm(x)).chunk(3, -1)
        ]
        if self.mix is not None:
            v = v + self.mix.to(v.dtype) * (v0 - v)
        q = rotate(norm(q), c, s) * self.gain.to(v.dtype)
        k = rotate(norm(k), c, s)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, D))
        return x + self.down(spline(self.up(norm(x)), self.coeff)), v


class SplineLM(PreTrainedModel):
    config_class = SplineConfig

    def __init__(self, config):
        super().__init__(config)
        d = config.width
        self.emb = nn.Embedding(config.vocab_size, d)
        self.pairs = nn.Embedding(2 * config.buckets, 128)
        self.lex = nn.Linear(256, d, bias=False)
        self.blocks = nn.ModuleList(Block(config, i == 0) for i in range(config.layers))
        self.final = nn.RMSNorm(d, eps=1e-6)
        self.pointer = nn.Linear(d, 192, bias=False)
        self.gate = nn.Linear(d, 1)
        nn.init.constant_(self.gate.bias, -2.5)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pairs.weight, std=0.01)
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

    def forward(self, input_ids, targets=None, **kwargs):
        ids = input_ids
        t = ids.shape[1]
        prev = F.pad(ids[:, :-1], (1, 0), value=1)
        n = self.config.buckets
        pair = torch.stack(((prev * 40503 + ids) % n, n + (ids * 32771 + prev) % n), -1)
        x = x0 = norm(self.emb(ids) + self.lex(self.pairs(pair).flatten(-2)))
        v0 = None
        for block in self.blocks:
            x, v = block(x, x0, v0, self.cos[:t], self.sin[:t])
            if v0 is None:
                v0 = v
        x = self.final(x)
        logits = F.linear(x, self.emb.weight)
        q, k, context = self.pointer(x).chunk(3, -1)
        k = k + F.pad(context[:, :-1], (0, 0, 1, 0))
        scores = (norm(q) @ norm(k).transpose(1, 2)).float() * 0.25
        doc = (ids == 1).long().cumsum(1)
        valid = (doc[:, :, None] == doc[:, None, :]).tril()
        copy = scores.masked_fill(~valid, -torch.inf).softmax(-1)
        gate = self.gate(x).float()
        if targets is not None:
            # Marginalize just the observed token without allocating a dense copy tensor.
            ll = -F.cross_entropy(
                logits.flatten(0, 1), targets.flatten(), reduction="none"
            ).view_as(ids)
            mass = (copy * (ids[:, None, :] == targets[:, :, None])).sum(-1)
            g = gate.squeeze(-1)
            return -torch.logaddexp(
                ll + F.logsigmoid(-g), mass.clamp_min(1e-35).log() + F.logsigmoid(g)
            ).mean()
        probs = logits.float().softmax(-1) * torch.sigmoid(-gate)
        probs = probs.scatter_add(
            -1, ids[:, None, :].expand_as(copy), copy * gate.sigmoid()
        )
        return CausalLMOutput(logits=probs.clamp_min(1e-35).log())


SplineConfig.register_for_auto_class()
SplineLM.register_for_auto_class("AutoModelForCausalLM")
