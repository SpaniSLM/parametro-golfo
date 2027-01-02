"""DoryNeon para Parámetro MiniGolfo. Recurrencia Dory 2.0 y atención, expertos y lectura de Open-Neon."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:  # En un checkpoint de Hugging Face los tres archivos viven juntos.
    from .configuration_dory2 import Dory2Config
    from .modeling_dory2 import (
        Dory2GatedDeltaProduct,
        Dory2LoopConditioner,
        Dory2LoopConditioning,
        Dory2LoopSeam,
        Dory2MLP,
        Dory2StateUpdate,
        RMSNorm,
    )
except ImportError:  # En el repositorio reutilizamos directamente la PR 54.
    from dory2.configuration_dory2 import Dory2Config
    from dory2.modeling_dory2 import (
        Dory2GatedDeltaProduct,
        Dory2LoopConditioner,
        Dory2LoopConditioning,
        Dory2LoopSeam,
        Dory2MLP,
        Dory2StateUpdate,
        RMSNorm,
    )

PREFIX = ["linear_attention", "mlp", "local", "moe", "local", "mlp", "global", "moe"]
CORE = ["linear_attention", "mlp", "local", "mlp", "global", "moe", "linear_attention", "mlp", "local", "mlp"]
TAIL = ["global", "moe", "linear_attention", "mlp", "local", "mlp", "global", "moe"]


class DoryNeonConfig(Dory2Config):
    model_type = "doryneon"

    def __init__(
        self,
        *,
        window=256,
        experts=8,
        top_k_experts=2,
        expert_dim=512,
        shared_dim=768,
        aux_coef=0.01,
        **kwargs,
    ):
        kwargs.setdefault("layer_types", PREFIX + CORE + TAIL)
        kwargs.setdefault("n_input_layers", len(PREFIX))
        kwargs.setdefault("n_recurrent_layers", len(CORE))
        kwargs.setdefault("n_output_layers", len(TAIL))
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)
        self.window, self.experts, self.top_k_experts = window, experts, top_k_experts
        self.expert_dim, self.shared_dim, self.aux_coef = expert_dim, shared_dim, aux_coef
        sections = (self.n_input_layers, self.n_recurrent_layers, self.n_output_layers)
        if (
            min(sections) < 1
            or sum(sections) != self.num_hidden_layers
            or len(self.layer_types) != sum(sections)
        ):
            raise ValueError("Partición de subcapas inválida")
        if not 1 < top_k_experts <= experts or min(window, shared_dim, expert_dim) < 1:
            raise ValueError("Ventana o expertos inválidos")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 8:
            raise ValueError("GQA requiere grupos enteros y p-RoPE un múltiplo de 8")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("Dimensiones de las cabezas GDP incompatibles")
        if min(self.n_recurrent_loops, self.loop_conditioning_max_loops) < 1:
            raise ValueError("Se necesita al menos una vuelta")


def positions(cfg, length, device):
    t = torch.arange(length, device=device)
    delta = t[:, None] - t[None, :]
    mask = (delta >= 0) & (delta < cfg.window)

    def rope(size, theta):
        freq = theta ** (-torch.arange(0, size, 2, device=device).float() / size)
        angle = t[:, None] * freq
        return angle.cos(), angle.sin()

    return {
        "local": (*rope(cfg.head_dim, 10_000), mask),
        "global": (*rope(cfg.head_dim // 4, 1_000_000), None),
    }


def rotate(x, cos, sin):
    n = cos.size(-1)
    left, right = x[..., :n], x[..., n : 2 * n]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat((left * cos - right * sin, right * cos + left * sin, x[..., 2 * n :]), -1)


class HybridAttention(nn.Module):
    """GQA causal. La rama global comparte K y V antes de normalizar y rotar."""

    def __init__(self, cfg, kind):
        super().__init__()
        self.h, self.kv, self.d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.shared_kv = kind == "global"
        self.qkv = nn.Linear(
            cfg.hidden_size, (self.h + (1 if self.shared_kv else 2) * self.kv) * self.d, bias=False
        )
        self.out = nn.Linear(self.h * self.d, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.d, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.d, cfg.rms_norm_eps)
        self.eps = cfg.rms_norm_eps

    def forward(self, x, pos):
        b, t, _ = x.shape
        packed = self.qkv(x).view(b, t, -1, self.d).transpose(1, 2)
        q, kv = packed.split((self.h, packed.size(1) - self.h), 1)
        k, v = (kv, kv) if self.shared_kv else kv.chunk(2, 1)
        cos, sin, mask = pos
        q = rotate(self.q_norm(q).to(packed.dtype), cos, sin)
        k = rotate(self.k_norm(k).to(packed.dtype), cos, sin)
        v = F.rms_norm(v, (self.d,), eps=self.eps).to(packed.dtype)
        # Repetir aquí permite SDPA con máscara local sin expandirla a B x H x T x T.
        k = k.repeat_interleave(self.h // self.kv, dim=1)
        v = v.repeat_interleave(self.h // self.kv, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return self.out(y.transpose(1, 2).reshape(b, t, -1))


def geglu(x):
    gate, val = x.chunk(2, -1)
    return F.gelu(gate, approximate="tanh") * val


class SparseExperts(nn.Module):
    """GeGLU compartido y selección independiente por token, sin cupos ni descartes."""

    def __init__(self, cfg):
        super().__init__()
        h, e, r = cfg.hidden_size, cfg.experts, cfg.expert_dim
        self.k = cfg.top_k_experts
        self.router = nn.Linear(h, e, bias=False)
        self.shared_in = nn.Linear(h, 2 * cfg.shared_dim, bias=False)
        self.shared_out = nn.Linear(cfg.shared_dim, h, bias=False)
        self.up = nn.Parameter(torch.empty(e, 2 * r, h))
        self.down = nn.Parameter(torch.empty(e, h, r))

    def dispatch(self, x, idx, counts):
        order = idx.flatten().argsort()
        selected = x.index_select(0, order // self.k)
        if hasattr(F, "grouped_mm") and (not x.is_cuda or x.dtype == torch.bfloat16):
            ends = counts.cumsum(0, dtype=torch.int32)

            def multiply(a, w):
                return F.grouped_mm(a, w.to(a.dtype).transpose(1, 2), offs=ends)

            result = multiply(geglu(multiply(selected, self.up)), self.down)
        else:
            result = torch.cat(
                [
                    F.linear(geglu(F.linear(chunk, up)), down)
                    for chunk, up, down in zip(selected.split(counts.tolist()), self.up, self.down)
                ]
            )
        inverse = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=x.device))
        return result.index_select(0, inverse).view(x.size(0), self.k, -1)

    def forward(self, x):
        flat = x.flatten(0, 1)
        logits = self.router(flat)
        probs = logits.float().softmax(-1)
        weights, idx = probs.topk(self.k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        counts = torch.zeros(probs.size(1), dtype=torch.int32, device=x.device)
        counts.scatter_add_(0, idx.flatten(), torch.ones(idx.numel(), dtype=counts.dtype, device=x.device))
        # La carga media sólo afecta a la pérdida de entrenamiento, nunca a los logits.
        aux = probs.size(1) * (counts.float() / idx.numel() * probs.mean(0)).sum()
        routes = self.dispatch(flat.to(logits.dtype), idx, counts)
        routed = (routes * weights.to(routes.dtype).unsqueeze(-1)).sum(1)
        return (self.shared_out(geglu(self.shared_in(flat))) + routed).view_as(x), aux


class Layer(nn.Module):
    def __init__(self, cfg, i):
        super().__init__()
        self.kind = cfg.layer_types[i]
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.cond = Dory2LoopConditioning(cfg) if i >= cfg.n_input_layers else None
        if self.kind in ("local", "global"):
            self.op = HybridAttention(cfg, self.kind)
        else:
            self.op = {"linear_attention": Dory2GatedDeltaProduct, "mlp": Dory2MLP, "moe": SparseExperts}[
                self.kind
            ](cfg)

    def forward(self, x, c, pos):
        z, gate, aux = self.norm(x), None, None
        if c is not None and self.cond is not None:
            z, gate = self.cond.modulate(z, c)
        if self.kind == "moe":
            z, aux = self.op(z)
        elif self.kind in ("local", "global"):
            z = self.op(z, pos)
        else:
            z = self.op(z)
        return x + (gate * z if gate is not None else z), aux


class BlockReadout(nn.Module):
    """AttnRes entre las contribuciones de entrada, núcleo recurrente y salida."""

    def __init__(self, cfg):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(cfg.hidden_size))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, prefix, state, last):
        blocks = (prefix, state - prefix, last - state)
        scores = torch.stack([(self.norm(x) * self.query).sum(-1) for x in blocks], -1)
        # Al inicio el peso es uno para cada incremento, como en la suma residual.
        weights = (3 * scores.float().softmax(-1)).to(last.dtype)
        return sum(b * weights[..., i : i + 1] for i, b in enumerate(blocks))


class DoryNeonForCausalLM(PreTrainedModel):
    config_class = DoryNeonConfig
    _tied_weights_keys = ("lm_head.weight",)

    def __init__(self, config):
        super().__init__(config)
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Layer(config, i) for i in range(config.num_hidden_layers))
        self.conditioner = Dory2LoopConditioner(config.loop_conditioning_hidden_size)
        self.seam = Dory2LoopSeam(config)
        self.update = Dory2StateUpdate(config)
        self.readout = BlockReadout(config)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        std = self.config.initializer_range
        residual = std / math.sqrt(2 * self.config.num_hidden_layers)
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Embedding)):
            nn.init.normal_(module.weight, std=std)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, SparseExperts):
            nn.init.normal_(module.up, std=std)
            nn.init.normal_(module.down, std=residual)
            nn.init.normal_(module.shared_out.weight, std=residual)
        elif isinstance(module, HybridAttention):
            nn.init.normal_(module.out.weight, std=residual)
        elif isinstance(module, Dory2GatedDeltaProduct):
            nn.init.normal_(module.out_proj.weight, std=residual)
        elif isinstance(module, Dory2MLP):
            nn.init.normal_(module.down_proj.weight, std=residual)
        elif isinstance(module, (Dory2LoopSeam, Dory2LoopConditioning)):
            module.zero_init_heads()
        elif isinstance(module, Dory2StateUpdate):
            module.zero_init()

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def hidden(self, input_ids, num_loops=None, use_loop_conditioning=None):
        cfg = self.config
        k = cfg.n_recurrent_loops if num_loops is None else num_loops
        cond = cfg.use_loop_conditioning if use_loop_conditioning is None else use_loop_conditioning
        if k < 1 or not 1 <= input_ids.size(1) <= cfg.max_position_embeddings:
            raise ValueError("Profundidad o longitud fuera de rango")
        pos = positions(cfg, input_ids.size(1), input_ids.device)
        losses = []

        def run(x, start, end, c):
            for i in range(start, end):
                layer = self.layers[i]
                x, aux = layer(x, c, pos.get(layer.kind))
                if aux is not None:
                    losses.append(aux)
            return x

        a, b = cfg.n_input_layers, cfg.n_input_layers + cfg.n_recurrent_layers
        prefix = run(self.embed(input_ids), 0, a, None)
        state = prefix
        depth = min(1.0, k / cfg.loop_conditioning_max_loops)
        for i in range(k):
            c = self.conditioner((i + 1) / k, depth) if cond else None
            raw = state + prefix
            h = self.seam.entry(raw, prefix, c) if cond and i else raw
            proposal = self.update(state, run(h, a, b, c), raw)
            state = self.seam.exit(state, proposal, c, i) if cond else proposal
        last = run(state, b, cfg.num_hidden_layers, c)
        aux = torch.stack(losses).mean() if losses else last.new_zeros(())
        return self.norm(self.readout(prefix, state, last)), aux

    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        num_loops=None,
        use_loop_conditioning=None,
        **kwargs,
    ):
        if attention_mask is not None:
            if (
                attention_mask.shape != input_ids.shape
                or (attention_mask[:, 1:] > attention_mask[:, :-1]).any()
            ):
                raise ValueError("Este modelo admite únicamente padding a la derecha")
            if labels is not None:
                labels = labels.masked_fill(attention_mask == 0, -100)
        hidden, aux = self.hidden(input_ids, num_loops, use_loop_conditioning)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            ce = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), labels[:, 1:].reshape(-1))
            loss = ce + self.config.aux_coef * aux
        return CausalLMOutputWithPast(logits=logits, loss=loss)
