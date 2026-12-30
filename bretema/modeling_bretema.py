"""Brétema. Transformer causal con memoria local y recuperación de continuaciones."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class BretemaConfig(PretrainedConfig):
    model_type = "bretema"

    def __init__(self, width=640, layers=16, heads=10, mlp=1920, vocab_size=16384,
                 buckets=(32768, 32768, 16384), lexical=48, pointer=64, double_pair=False, transition_bits=0, **kwargs):
        kwargs.setdefault("tie_word_embeddings", False)
        kwargs.setdefault("bos_token_id", 0)
        kwargs.setdefault("eos_token_id", 1)
        super().__init__(**kwargs)
        self.hidden_size = width
        self.num_hidden_layers = layers
        self.num_attention_heads = heads
        self.mlp = mlp
        self.vocab_size = vocab_size
        self.buckets = list(buckets)
        self.transition_bits = transition_bits
        if transition_bits and not (1 <= transition_bits <= 29 and vocab_size <= 16384):
            raise ValueError("Tamaño incompatible con la memoria de transiciones")
        self.double_pair = double_pair
        if double_pair and len(self.buckets) != 2:
            raise ValueError("El doble índice necesita dos tablas")
        self.lexical = lexical
        self.pointer = pointer
        self.max_position_embeddings = 1000

    def to_dict(self):
        data = super().to_dict()
        for src, dst in (("hidden_size", "width"), ("num_hidden_layers", "layers"),
                         ("num_attention_heads", "heads")):
            data[dst] = data[src]
        return data


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a*cos - b*sin, b*cos + a*sin), dim=-1)


def lag(x):
    return F.pad(x[:, :-1], (1, 0), value=-1)


def pair_indices(ids, buckets):
    """Dos índices de una misma pareja, anulados al inicio y en fronteras EOS."""
    prev = lag(ids)
    valid = (prev >= 0) & (prev != 1) & (ids != 1)
    return ((65599 * ids + prev) % buckets[0], (32771 * prev + ids) % buckets[1]), valid


ORDERS = (3, 5, 8, 12)


def suffix_keys(ids, bits):
    """Genera direcciones y etiquetas solo dentro del documento actual."""
    key = torch.zeros_like(ids, dtype=torch.int64)
    prev = ids.long()
    valid = prev > 1
    for n in range(1, max(ORDERS)+1):
        key = key * 1000003 + prev
        valid = valid & (prev > 1)
        if n in ORDERS:
            mixed = key ^ (key >> 31)
            yield mixed & ((1 << bits)-1), ((mixed >> bits) & 65535) | 1, valid
        prev = lag(prev)


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.hidden_size
        self.h = cfg.num_attention_heads
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, cfg.mlp, bias=False)
        self.down = nn.Linear(cfg.mlp, d, bias=False)
        self.mix = nn.Parameter(torch.tensor([1., 0.]))
        self.filter = nn.Parameter(torch.full((self.h,), 0.6))
        self.gate = nn.Parameter(torch.zeros(self.h, self.h))
        self.history = nn.Parameter(torch.zeros(2, d))
        self.scale = nn.Parameter(torch.ones(self.h))

    def contextual(self, x, edges):
        # Dos diferencias hacia atrás con soporte acotado al documento.
        one = F.pad(x[:, :-1], (0, 0, 1, 0))
        two = F.pad(one[:, :-1], (0, 0, 1, 0))
        a, b = (.5*self.history.tanh()).unbind()
        return x + a*(one-x)*edges[0] + b*(two-one)*edges[1]

    def forward(self, x, initial, cos, sin, edges):
        b, t, d = x.shape
        x = self.mix[0]*x + self.mix[1]*initial
        q, k, v = self.qkv(norm(x)).view(b, t, 3, self.h, d//self.h).permute(2, 0, 3, 1, 4).unbind()
        q = rotate(norm(q), cos, sin) * self.scale.to(v.dtype)[None, :, None, None]
        k = rotate(norm(k), cos, sin)
        a = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v, is_causal=True)
        direction = F.normalize(v, dim=-1, eps=1e-6)
        a = a - self.filter.to(a.dtype)[None,:,None,None]*(a*direction).sum(-1, keepdim=True)*direction
        gate = 2*F.linear(norm(x[..., :self.h]), self.gate).sigmoid()
        a = a*gate.transpose(1,2).unsqueeze(-1)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.relu(self.up(self.contextual(norm(x), edges))).square())


class BretemaLM(PreTrainedModel):
    config_class = BretemaConfig

    def __init__(self, config):
        super().__init__(config)
        c = config
        d = c.hidden_size
        self.emb = nn.Embedding(c.vocab_size, d)
        self.mem = nn.ModuleList(nn.Embedding(n, c.lexical) for n in c.buckets)
        self.lex = nn.Linear(len(c.buckets)*c.lexical, d, bias=False)
        self.blend = nn.Linear(d, len(c.buckets), bias=False)
        self.blocks = nn.ModuleList(Layer(c) for _ in range(c.num_hidden_layers))
        self.skip = nn.Parameter(torch.zeros(c.num_hidden_layers//2, d))
        self.readout = nn.Linear(d, c.vocab_size, bias=False)
        self.retrieve = nn.Linear(d, 2*c.pointer, bias=False)
        self.predecessor = nn.Linear(d, c.pointer, bias=False)
        self.sharpness = nn.Parameter(torch.tensor(1.6))
        self.shift = nn.Parameter(torch.full((d,), .12))
        self.router = nn.Linear(d, 3)
        if c.transition_bits:
            self.register_buffer("transitions", torch.zeros(
                len(ORDERS), 1 << c.transition_bits, dtype=torch.int32))
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.5/math.sqrt(module.in_features))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.05)

    def start(self):
        """Inicialización exclusiva de entrenamientos nuevos."""
        for block in self.blocks:
            nn.init.zeros_(block.out.weight)
            nn.init.zeros_(block.down.weight)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.readout.weight)
        with torch.no_grad():
            self.router.bias.copy_(self.router.bias.new_tensor([0., -2., -2.]))

    def encode(self, ids):
        x = norm(self.emb(ids))
        gates = self.blend(x).sigmoid()
        previous = F.pad(x[:, :-1], (0, 0, 1, 0))
        within = (ids != 1) & (lag(ids) != 1)
        x = x + previous*self.shift*within.unsqueeze(-1)
        if self.config.double_pair:
            indices, valid = pair_indices(ids, self.config.buckets)
            parts = [norm(table(indices[i])) * (valid * gates[..., i]).unsqueeze(-1)
                     for i, table in enumerate(self.mem)]
        else:
            key = ids
            prev = ids
            valid = ids != 1
            parts = []
            for i, table in enumerate(self.mem):
                prev = lag(prev)
                valid = valid & (prev >= 0) & (prev != 1)
                key = (key * 65599 + prev) % 2147483647
                vec = norm(table(key % table.num_embeddings))
                parts.append(vec * (valid * gates[..., i]).unsqueeze(-1))
        x = initial = norm(x + self.lex(torch.cat(parts, dim=-1)))
        dim = x.size(-1)//self.config.num_attention_heads
        freq = 10000. ** (-torch.arange(0, dim, 2, device=x.device).float()/dim)
        phase = torch.outer(torch.arange(ids.size(1), device=x.device).float(), freq)
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
        cos, sin = phase.cos().to(dtype), phase.sin().to(dtype)
        edge = within & (lag(ids) >= 0)
        edges = (edge.unsqueeze(-1), (edge & F.pad(edge[:, :-1],(1,0))).unsqueeze(-1))
        stack = []
        for i, block in enumerate(self.blocks):
            if i >= len(self.blocks)-len(self.skip):
                x = x + self.skip[i-len(self.blocks)]*stack.pop()
            x = block(x, initial, cos, sin, edges)
            if i < len(self.skip):
                stack.append(x)
        return norm(x)

    @staticmethod
    def continuation(ids, allowed):
        # La columna j ofrece ids[j]. Se compara el sufijo actual con el que acaba en j-1.
        prev = lag(ids)
        match = (ids.unsqueeze(2) == prev.unsqueeze(1)) & allowed & (ids != 1).unsqueeze(2)
        weight = match.float()
        for bonus in (7., 56., 448.):
            match = match & F.pad(match[:, :-1, :-1], (1, 0, 1, 0))
            weight = weight + bonus*match
        total = weight.sum(-1, keepdim=True)
        return weight/total.clamp_min(1), total > 0

    def components(self, ids):
        x = self.encode(ids)
        q, k = self.retrieve(x).chunk(2, dim=-1)
        past = F.pad(self.predecessor(x[:, :-1]), (0, 0, 1, 0))
        k = k + past*((ids != 1) & (lag(ids) != 1)).unsqueeze(-1)
        score = self.sharpness*(norm(q) @ norm(k).transpose(1, 2)).float()/math.sqrt(self.config.pointer)
        doc = (ids == 1).cumsum(1)
        allowed = (doc.unsqueeze(2) == doc.unsqueeze(1)).tril()
        copy = score.masked_fill(~allowed, -torch.inf).softmax(-1)
        suffix, found = self.continuation(ids, allowed & (ids != 1).unsqueeze(1))
        routes = self.router(x).float()
        routes = torch.cat((routes[..., :2], routes[..., 2:].masked_fill(~found, -torch.inf)), dim=-1)
        a, b, c = routes.softmax(-1).split(1, -1)
        return self.readout(x), a, b*copy + c*suffix

    def recall(self, ids, probs):
        token = torch.zeros_like(ids, dtype=torch.long)
        strength = torch.zeros_like(ids, dtype=torch.float32)
        # Cada coincidencia más larga sustituye a la anterior.
        for i, (address, tag, valid) in enumerate(suffix_keys(ids, self.config.transition_bits)):
            entry = self.transitions[i][address].long()
            found = valid & (((entry >> 16) & 65535) == tag)
            token = torch.where(found, entry & 16383, token)
            repeated = (entry & 32768) != 0
            low, high = ((.045, .14), (.10, .29), (.39, .64), (.72, .84))[i]
            strength = torch.where(found, torch.where(repeated, high, low), strength)
        candidate = token.unsqueeze(-1)
        prior = probs.gather(2, candidate)
        # Atenúa las sugerencias poco probables, especialmente para sufijos cortos.
        weight = strength.unsqueeze(-1)
        weight = weight * (prior / (prior + .01)).pow(.55 * (1-weight))
        return (probs * (1-weight)).scatter_add(2, candidate, weight)

    def forward(self, input_ids, labels=None, row_weights=None, attention_mask=None, **kwargs):
        # El entrenamiento suministra objetivos desplazados. HF recibe labels sin desplazar.
        logits, gen, memory = self.components(input_ids)
        if row_weights is not None:
            targets = labels
            ce = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="none")
            local = (memory * (input_ids[:, None, :] == targets[:, :, None])).sum(-1)
            logp = torch.logaddexp(gen.squeeze(-1).log()-ce.view_as(local), local.clamp_min(1e-35).log())
            return -(logp.mean(1)*row_weights).mean()
        probs = logits.float().softmax(-1)*gen
        probs = probs.scatter_add(2, input_ids[:, None, :].expand_as(memory), memory)
        if self.config.transition_bits:
            probs = self.recall(input_ids, probs)
        logp = probs.clamp_min(1e-35).log()
        loss = None
        if labels is not None:
            loss = F.nll_loss(logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutput(logits=logp, loss=loss)


BretemaConfig.register_for_auto_class()
BretemaLM.register_for_auto_class("AutoModelForCausalLM")
