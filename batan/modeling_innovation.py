# SPDX-License-Identifier: Apache-2.0
"""Batán-98M. Módulo de inferencia autocontenido para AutoModelForCausalLM.

Incluye la base GPT de baseline/model.py de Parámetro golfo (Apache-2.0).
Six-Hammer Attention reutiliza seis cabezas para representar transiciones causales.
"""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GPTNeoXConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

V = 16384
TOP = 32
RECIPES = ("dense", "unigram", "prior", "shift", "full", "memory")


def rope_cache(length, head_dim, device, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class Block(nn.Module):
    def __init__(self, width, heads, mlp):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.up, self.down = nn.Linear(width, mlp), nn.Linear(mlp, width)

    def forward(self, x, cos, sin):
        b, t, c = x.shape
        q, k, v = (
            y.view(b, t, self.heads, c // self.heads).transpose(1, 2)
            for y in self.qkv(self.ln1(x)).chunk(3, -1)
        )
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, c))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, vocab, layers, width, heads, mlp, context=1000):
        super().__init__()
        self.emb = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, heads, mlp) for _ in range(layers))
        self.ln = nn.LayerNorm(width)
        cos, sin = rope_cache(context, width // heads, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "down.weight")):
                nn.init.normal_(p, 0.0, 0.02 / (2 * layers) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx):
        t = idx.shape[1]
        x = self.emb(idx)
        for block in self.blocks:
            x = block(x, self.cos[:t], self.sin[:t])
        return F.linear(self.ln(x), self.emb.weight)


class Innovation(GPT):
    """Ordinary blocks except selected heads at about 1/3 and 2/3 depth."""

    def __init__(self, shape, recipe):
        super().__init__(**shape)
        if recipe not in RECIPES:
            raise ValueError(recipe)
        self.recipe = recipe
        self.use_prior = recipe in ("prior", "shift", "full")
        self.mem = recipe in ("full", "shift", "memory")
        d, h, l = shape["width"], shape["heads"], shape["layers"]
        self.locations = sorted({max(0, l // 3 - 1), max(0, 2 * l // 3 - 1)}) if self.mem else []
        self.special = max(1, h // 4)
        self.dim = d
        self.r = self.special * (d // h)
        if self.use_prior:
            # Scalar, contextual log-lift multiplier. Starts at 1.
            self.gate = nn.Parameter(torch.zeros(d))
        if self.mem:
            with torch.no_grad():
                for j in self.locations:
                    # Matching key/query initialization, independent thereafter.
                    w = self.blocks[j].qkv.weight
                    w[2 * d - self.r : 2 * d].copy_(w[d - self.r : d])
        if recipe != "dense":
            self.register_buffer("logu", torch.zeros(V))
        if self.use_prior or self.mem:
            for name in ("ids", "mass", "lift"):
                self.register_buffer(
                    name, torch.zeros(V, TOP, dtype=torch.long if name == "ids" else torch.float32)
                )
            self.register_buffer("rest", torch.ones(V))
            self.register_buffer("u", torch.full((V,), 1.0 / V))
        if self.mem:
            self.register_buffer("mu", torch.zeros(V, d), persistent=False)

    @torch.no_grad()
    def install(self, ref):
        for k, a in ref.items():
            dest = getattr(self, k, None)
            if dest is not None:
                dest.copy_(torch.as_tensor(a, dtype=dest.dtype, device=dest.device))

    @torch.no_grad()
    def center(self):
        # One frozen, exact centroid per optimizer update. Never backpropagate
        # through all the other words in the vocabulary. Refresh after loading.
        if self.mem and self.recipe != "shift":
            z = F.layer_norm(self.emb.weight, (self.dim,))
            self.mu.copy_(self.rest[:, None] * (self.u @ z))
            live = (self.mass[:, 0] > 0).nonzero().flatten()
            if len(live):
                # torch.embedding_bag on indexed rows, no V x TOP x d tensor.
                e = F.embedding_bag(self.ids[live], z, mode="sum", per_sample_weights=self.mass[live])
                self.mu.index_add_(0, live, e)

    def innovation(self, ids, emb, raw=False):
        z = F.layer_norm(emb, (self.dim,))
        prev = ids[:, :-1]
        ok = (prev > 1) & (ids[:, 1:] > 1)
        now = z[:, 1:]
        if self.recipe != "shift" and not raw:
            now = now - F.embedding(prev, self.mu)
        return F.pad(now * ok.unsqueeze(-1), (0, 0, 1, 0)), F.pad(ok, (1, 0))

    def memory_block(self, b, x, cos, sin, error, ok, mute=False):
        n, t, d = x.shape
        r = self.r
        h = b.heads
        dh = d // h

        def heads(v):
            return v.reshape(n, t, -1, dh).transpose(1, 2)

        # Reassign exactly r output rows of the existing V projection.
        w, bias = b.qkv.weight, b.qkv.bias
        q, k, v = F.linear(b.ln1(x), w[:-r], bias[:-r]).split((d, d, d - r), dim=-1)
        new = F.linear(error, w[-r:], bias[-r:])
        new = new * ok.unsqueeze(-1)
        if mute:
            new = torch.zeros_like(new)
        v = heads(torch.cat((v, new), -1))
        ordinary, match = k.split((d - r, r), dim=-1)
        delayed = F.pad(match[:, :-1], (0, 0, 1, 0)) * ok.unsqueeze(-1)

        # Unit-RMS Q/K on the transition heads. No attention-score matrix in Python.
        def unit(y):
            z = heads(y).float()
            return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5)).to(y.dtype)

        q = torch.cat((heads(q[:, :, :-r]), unit(q[:, :, -r:])), 1)
        k = torch.cat((heads(ordinary), unit(delayed)), 1)
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + b.proj(a.transpose(1, 2).reshape(n, t, d))
        return x + b.down(F.gelu(b.up(b.ln2(x))))

    def forward(self, ids, probe="normal", diagnostic=False):
        t = ids.shape[1]
        x = self.emb(ids)
        if self.mem:
            err, ok = self.innovation(ids, x, raw=probe == "uncentered")
        cos, sin = self.cos[:t], self.sin[:t]
        for i, b in enumerate(self.blocks):
            if i in self.locations:
                x = self.memory_block(b, x, cos, sin, err, ok, probe == "mute")
            else:
                x = b(x, cos, sin)
        h = self.ln(x)
        bias = None if self.recipe == "dense" or probe == "flat" else self.logu
        z = F.linear(h, self.emb.weight, bias)
        gate = None
        if self.use_prior and probe not in ("flat", "no_lift"):
            gate = 2.0 * torch.sigmoid(F.linear(h, self.gate[None]).float())
            delta = gate * self.lift[ids]
            z.scatter_add_(-1, self.ids[ids], delta.to(z.dtype))
        return (z, gate) if diagnostic else z


class InnovationLM(PreTrainedModel):
    config_class = GPTNeoXConfig
    base_model_prefix = "network"
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.network = Innovation(config.innovation_shape, config.innovation_recipe)
        self.post_init()

    def get_input_embeddings(self):
        return self.network.emb

    def set_input_embeddings(self, value):
        self.network.emb = value

    @torch.no_grad()
    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        if kwargs.get("past_key_values") is not None or kwargs.get("labels") is not None:
            raise ValueError("Solo log-verosimilitud de ventanas completas, sin KV cache")
        if input_ids is None or input_ids.shape[1] > self.config.max_position_embeddings:
            raise ValueError("Se requiere input_ids de longitud <= 1000")
        # Inference against frozen weights. Refresh even after a device change.
        self.network.center()
        if attention_mask is not None and not bool(attention_mask[:, 0].all()):
            # Strip left padding. Right padding disappears by causality.
            logits = self.network.emb.weight.new_zeros((*input_ids.shape, V))
            for i, (ids, keep) in enumerate(zip(input_ids, attention_mask)):
                mask = keep.bool()
                if mask.any():
                    logits[i, mask] = self.network(ids[mask][None])[0].to(logits.dtype)
        else:
            logits = self.network(input_ids)
        return CausalLMOutput(logits=logits)
