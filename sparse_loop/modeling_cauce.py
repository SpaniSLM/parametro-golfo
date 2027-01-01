# Adaptación de Cauce Léxico, EduardGilM, PR 48, ab20aa9bd5613e848d2ba54f68bcc8bc413c8627. Apache-2.0.
# Variante de subbucles, controles y entrenamiento reanudable. Ver README.md.
"""Transformer causal con una distribución de copia sobre el contexto leído."""
import torch
from copy import deepcopy
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class CauceConfig(PretrainedConfig):
    model_type = "cauce_sparse"

    routes = {
        "deep": [0,1,2,3,2,3,4,5,4,5,6,7],
        "early": [0,1,2,3,2,3,4,5,4,5,6,7],
        "conditioned": [0,1,2,3,2,3,4,5,4,5,6,7],
        "sub": [0,1,2,3,2,3,4,5,4,5,6,7],
        "block": [0,1,2,3,4,5,2,3,4,5,6,7],
        "shared": [0,1,2,3,2,3,4,5,4,5,6,7],

    }

    def __init__(self, variant="sub", execution_order=None, **kw):
        route = self.routes[variant]
        if execution_order is not None and list(execution_order) != route:
            raise ValueError("Orden incompatible")
        self.variant = variant
        self.execution_order = route.copy()
        super().__init__(**(dict(experts=16, expert_dim=512, vocab_size=16384, hidden_size=768, num_hidden_layers=len(set(route)),
                                 intermediate_size=2432, head_dim=64, pointer=64, xsa=False, gated=False, pairs=0,
                                 max_position_embeddings=1000, bos_token_id=0, eos_token_id=1,
                                 use_cache=False, tie_word_embeddings=True) | kw))
        if self.num_hidden_layers != len(set(route)):
            raise ValueError("Profundidad física incorrecta")


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)


def rotate(x, cos, sin):
    a, b = norm(x).chunk(2, -1)
    return torch.cat((a*cos - b*sin, b*cos + a*sin), -1)


class Sparse(nn.Module):
    """Top-1 sin límite de capacidad. Las cuentas de lote solo afectan a la pérdida auxiliar."""
    def __init__(self, c):
        super().__init__()
        d,e,h = c.hidden_size,c.experts,c.expert_dim
        self.router = nn.Linear(d,e,bias=False)
        self.bank = nn.ModuleList(nn.Sequential(nn.Linear(d,h,False),nn.Linear(h,d,False))
                                  for _ in range(e))

    def forward(self, z, router, prior=None, strength=None, alternate=False):
        bank = self.extra if alternate else self.bank
        flat = z.flatten(0,1)
        logits = (self.router if router is None else router)(flat).float()
        if prior is not None and strength is not None:
            logits = logits - strength * prior.detach()
        probs = logits.softmax(-1)
        weight, ids = probs.max(-1)
        counts = torch.zeros(len(self.bank), device=z.device,dtype=torch.long)
        counts.scatter_add_(0,ids,torch.ones_like(ids))
        fractions = counts.float()/ids.numel()
        aux = len(self.bank)*(fractions*probs.mean(0)).sum()
        order = ids.argsort(stable=True)
        parts = flat.index_select(0,order).split(counts.tolist())
        values = torch.cat([down(F.relu(up(x)).square()) for (up,down),x in zip(bank,parts)])
        restored = torch.empty_like(values).index_copy(0,order,values)
        return (restored*weight[:,None].to(values.dtype)).view_as(z), aux, fractions, probs.detach()


class Block(nn.Module):
    def __init__(self, c, recurrent):
        super().__init__()
        self.sparse = Sparse(c) if recurrent else None
        d, h = c.hidden_size, c.intermediate_size
        self.heads = d // c.head_dim
        self.xsa = c.xsa
        self.gate = nn.Parameter(torch.zeros(self.heads**2)) if c.gated else None
        self.qkv, self.proj = nn.Linear(d, 3*d, False), nn.Linear(d, d, False)
        self.up, self.down = nn.Linear(d, h, False), nn.Linear(h, d, False)
        self.mix = nn.Parameter(torch.zeros(d))
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))

    def forward(self, x, start, cos, sin, router, prior=None, strength=None):
        b, t, d = x.shape
        x = x + self.mix.to(x.dtype)*start
        z = norm(x)
        q, k, v = self.qkv(z).view(b, t, 3, self.heads, -1).transpose(1, 3).unbind(2)
        q = rotate(q, cos, sin)*self.gain.to(q.dtype)
        a = F.scaled_dot_product_attention(q, rotate(k, cos, sin), v, is_causal=True)
        if self.xsa:
            u = F.normalize(v, dim=-1)
            a = a - (a*u).sum(-1, keepdim=True)*u
        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., :self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2*gate.sigmoid()).unsqueeze(-1)
        x = x + self.proj(a.reshape(b, t, d))
        z = norm(x)
        x = x + self.down(F.relu(self.up(z)).square())
        if self.sparse is None:
            return x,None,None,None
        delta,aux,load,probs = self.sparse(z,router,prior,strength,router is not None and hasattr(self.sparse,"extra"))
        return x+delta,aux,load,probs


class CauceLM(PreTrainedModel):
    config_class = CauceConfig
    _supports_sdpa = True
    _tied_weights_keys = ["head.weight"]

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = None if c.tie_word_embeddings else nn.Parameter(torch.zeros(d))
        self.layers = nn.ModuleList(Block(c, 2 <= i <= 5) for i in range(c.num_hidden_layers))
        self.read = nn.Linear(d, d, False) if c.tie_word_embeddings else nn.Identity()
        self.head = nn.Linear(d, c.vocab_size, False)
        self.pointer = nn.Linear(d, 3*c.pointer, False)
        self.gate = nn.Linear(d, 1, False)
        if c.pairs:
            self.pairs = nn.Embedding(c.pairs, 64)
            self.lexproj, self.lexgate = nn.Linear(64, d, False), nn.Linear(d, 1, False)
        self.post_init()
        for layer in self.layers:
            for proj in (layer.proj, layer.down):
                nn.init.normal_(proj.weight, std=.02/(2*len(c.execution_order))**.5)
        nn.init.zeros_(self.gate.weight)
        if c.pairs:
            nn.init.zeros_(self.lexgate.weight)
        if not c.tie_word_embeddings:
            nn.init.normal_(self.head.weight, std=.007)

        # Crear después de inicializar el tronco mantiene la misma semilla entre controles.
        self.second = nn.ModuleList()
        for layer in self.layers[2:6]:
            for expert in layer.sparse.bank:
                nn.init.normal_(expert[1].weight, std=.02/24**.5)
            if c.variant != "shared":
                router = nn.Linear(d,c.experts,False)
                with torch.no_grad():
                    router.weight.copy_(layer.sparse.router.weight)
                self.second.append(router)

        self.lambdas = nn.Parameter(torch.zeros(4)) if c.variant=="conditioned" else None
        for i in {"deep":(4,5),"early":(2,3)}.get(c.variant,()):
            branch = self.layers[i].sparse
            branch.extra = deepcopy(branch.bank)
        self.capture = False

    def _init_weights(self, module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=.02)

    def get_input_embeddings(self):
        return self.tokens

    def get_output_embeddings(self):
        return self.head

    def distributions(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        half = self.config.head_dim // 2
        phase = pos[:, None] * 10000.**(-torch.arange(half, device=ids.device)/half)
        x = self.tokens(ids)
        if x.device.type != "meta" and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = norm(x)
        if self.lag is not None:
            prev = F.pad(x[:, :-1], (0, 0, 1, 0))
            x = x + self.lag.to(x.dtype)*prev*ids.ne(self.config.eos_token_id).unsqueeze(-1)
        if self.config.pairs:
            eos = self.config.eos_token_id
            prev = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids.eq(eos), eos)
            pair = ((prev*64513) ^ (ids*92821)) % self.config.pairs
            extra = norm(self.lexproj(norm(self.pairs(pair).to(x.dtype))))
            x = x + extra*(self.lexgate(x)-1.5).sigmoid()
        start = x
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        seen, losses, loads = set(), [], []
        first, self.paired = {}, {}
        for idx in self.config.execution_order:
            other = self.second[idx-2] if idx in seen and len(self.second) else None
            strength = self.lambdas[idx-2] if idx in seen and self.lambdas is not None else None
            x, aux, load, probs = self.layers[idx](x,start,cos,sin,other,first.get(idx),strength)
            if probs is not None:
                if idx not in seen:
                    first[idx] = probs
                elif self.capture:
                    self.paired[idx] = (first[idx], probs)
            seen.add(idx)
            if aux is not None:
                losses.append(aux)
                loads.append(load)
        self.balance = torch.stack(losses).mean()
        self.loads = torch.stack(loads)
        x = norm(x)
        q, before, current = self.pointer(x).chunk(3, -1)
        # La clave de j combina el prefijo anterior y el token j, que es también su valor.
        key = current + F.pad(before[:, :-1], (0, 0, 1, 0))
        score = (norm(q) @ norm(key).mT).float() * self.config.pointer**-.5
        if self.config.pairs:
            score = 1.65*score
        doc = ids.eq(self.config.eos_token_id).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril()
        copy = score.masked_fill(~allowed, -torch.inf).softmax(-1)
        return self.head(norm(self.read(x))), copy, self.gate(x).squeeze(-1).float() - 2

    def objective(self, ids, y):
        logits, copy, gate = self.distributions(ids)
        ce = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none").view_as(y)
        match = (copy * (ids[:, None, :] == y[:, :, None])).sum(-1)
        return .01*self.balance - torch.logaddexp(F.logsigmoid(-gate) - ce, F.logsigmoid(gate) + match.clamp_min(1e-30).log()).mean()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("Se requiere relleno a la derecha")
        logits, copy, gate = self.distributions(input_ids)
        prob = logits.float().softmax(-1) * (-gate).sigmoid().unsqueeze(-1)
        prob.scatter_add_(-1, input_ids[:, None, :].expand_as(copy), copy * gate.sigmoid().unsqueeze(-1))
        logp = prob.clamp_min(1e-38).log()
        loss = None if labels is None else F.nll_loss(logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutput(loss=loss, logits=logp)


CauceConfig.register_for_auto_class()
CauceLM.register_for_auto_class("AutoModelForCausalLM")
