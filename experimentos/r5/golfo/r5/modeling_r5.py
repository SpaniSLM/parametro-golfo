"""R5: Transformer causal con distribución de copia, memoria de pares y máscara por documento.

Se usa tal cual para entrenar y para evaluar con transformers (trust_remote_code=True): el mismo código
produce la pérdida de entrenamiento y las log-probabilidades del examen.

Piezas (todas activables en la configuración):
- Copia causal: una cabeza tipo puntero reparte probabilidad sobre los tokens ya leídos del documento y una
  puerta la mezcla con la softmax del vocabulario. Pérdida = NLL exacta de la mezcla.
- Memoria de pares: tabla hash (token anterior, token actual) de baja dimensión, proyectada y con puerta.
- Smear: cada posición mezcla, por canal, el embedding del token anterior (se corta en <eos>).
- Atención con QK-norm, ganancia de q por cabeza, XSA, puerta sigmoide por cabeza y máscara por documento.
- MLP ReLU², conexión al embedding inicial en cada bloque y embeddings de entrada y salida desatados.

Basado en las ideas de Cauce (EduardGilM, cervanteslabs/parametro-golfo #37, #44 y #48, Apache-2.0), que a su
vez cita Bigram Hash, SmearGate, XSA y EMA de openai/parameter-golf, y en modded-nanogpt.
"""
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

try:
    from torch.nn.attention.flex_attention import BlockMask, flex_attention
except ImportError:  # pragma: no cover
    BlockMask, flex_attention = (), None


class R5Config(PretrainedConfig):
    model_type = "r5golfo"

    def __init__(self, vocab_size=16384, hidden_size=768, num_hidden_layers=12, head_dim=64, intermediate_size=2176,
                 pointer=64, copy_scale=1.65, pairs=65536, pair_dim=64, xsa=True, gated=True, doc_mask=True,
                 rope_theta=10000.0, max_position_embeddings=1000, bos_token_id=0, eos_token_id=1,
                 tie_word_embeddings=False, use_cache=False, **kw):
        self.vocab_size, self.hidden_size, self.num_hidden_layers = vocab_size, hidden_size, num_hidden_layers
        self.head_dim, self.intermediate_size = head_dim, intermediate_size
        self.num_attention_heads = hidden_size // head_dim
        self.pointer, self.copy_scale, self.pairs, self.pair_dim = pointer, copy_scale, pairs, pair_dim
        self.xsa, self.gated, self.doc_mask, self.rope_theta = xsa, gated, doc_mask, rope_theta
        self.max_position_embeddings = max_position_embeddings
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id,
                         tie_word_embeddings=tie_word_embeddings, use_cache=use_cache, **kw)


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)


def rope(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def doc_ids(ids, eos):
    """Número de documento de cada posición. El <eos> abre el documento siguiente, como el prefijo del examen."""
    return ids.eq(eos).cumsum(-1)


def same_doc_causal(ids, eos):
    """Máscara booleana (b, t, t): j <= i y del mismo documento."""
    doc = doc_ids(ids, eos)
    return (doc[:, :, None] == doc[:, None, :]).tril()


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, h = c.hidden_size, c.intermediate_size
        self.heads, self.xsa = c.num_attention_heads, c.xsa
        self.qkv, self.proj = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False)
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
        self.mix = nn.Parameter(torch.zeros(d))
        # Puerta por cabeza calculada con los primeros `heads` canales: casi gratis. Empieza en ×1.
        self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated else None

    def forward(self, x, x0, cos, sin, mask):
        b, t, d = x.shape
        x = x + self.mix.to(x.dtype) * x0
        z = norm(x)
        q, k, v = self.qkv(z).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        q = rope(norm(q), cos, sin) * self.gain.to(q.dtype)
        k = rope(norm(k), cos, sin)
        if mask is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif isinstance(mask, BlockMask):
            a = flex_attention(q, k, v, block_mask=mask)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])
        if self.xsa:  # quita a la salida su componente sobre el valor propio
            u = F.normalize(v, dim=-1)
            a = a - (a * u).sum(-1, keepdim=True) * u
        a = a.transpose(1, 2)
        if self.gate is not None:
            g = F.linear(z[..., : self.heads], self.gate.view(self.heads, self.heads).to(z.dtype))
            a = a * (2 * g.sigmoid()).unsqueeze(-1)
        x = x + self.proj(a.reshape(b, t, d))
        return x + self.down(F.relu(self.up(norm(x))).square())


class R5LM(PreTrainedModel):
    config_class = R5Config
    base_model_prefix = "r5"
    _supports_sdpa = True
    _tied_weights_keys = []

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        if c.pairs:
            self.pairs = nn.Embedding(c.pairs, c.pair_dim)
            self.pair_proj = nn.Linear(c.pair_dim, d, bias=False)
            self.pair_gate = nn.Linear(d, 1, bias=False)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.num_hidden_layers))
        self.head = nn.Linear(d, c.vocab_size, bias=False)
        if c.pointer:
            self.pointer_proj = nn.Linear(d, 3 * c.pointer, bias=False)
            self.copy_gate = nn.Linear(d, 1, bias=False)
        self.post_init()
        for layer in self.layers:
            for p in (layer.proj.weight, layer.down.weight):
                nn.init.normal_(p, std=0.02 / (2 * c.num_hidden_layers) ** 0.5)
        nn.init.normal_(self.head.weight, std=0.007)
        if c.pairs:
            nn.init.zeros_(self.pair_gate.weight)
        if c.pointer:
            nn.init.zeros_(self.copy_gate.weight)

    def _init_weights(self, module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)

    def get_input_embeddings(self):
        return self.tokens

    def get_output_embeddings(self):
        return self.head

    def _rope(self, t, device, dtype):
        half = self.config.head_dim // 2
        inv = self.config.rope_theta ** (-torch.arange(half, device=device, dtype=torch.float32) / half)
        ang = torch.arange(t, device=device, dtype=torch.float32)[:, None] * inv
        return ang.cos().to(dtype), ang.sin().to(dtype)

    def trunk(self, ids, mask=None):
        """Estados finales normalizados. mask: None (causal sin documentos), BlockMask o booleana (b, t, t)."""
        c, eos = self.config, self.config.eos_token_id
        x = self.tokens(ids)
        if x.device.type != "meta" and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = norm(x)
        prev = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev * ids.ne(eos).unsqueeze(-1).to(x.dtype)
        if c.pairs:
            prev_id = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids.eq(eos), eos)
            h = ((prev_id * 64513) ^ (ids * 92821)) % c.pairs
            extra = norm(self.pair_proj(norm(self.pairs(h).to(x.dtype))))
            x = x + extra * (self.pair_gate(x) - 1.5).sigmoid()
        x0 = x
        cos, sin = self._rope(ids.size(1), ids.device, x.dtype)
        for layer in self.layers:
            x = layer(x, x0, cos, sin, mask)
        return norm(x)

    def parts(self, ids, mask=None):
        """Logits del vocabulario, reparto de copia (b, t, t) y logit de la puerta de copia."""
        x = self.trunk(ids, mask)
        logits = self.head(x)
        if not self.config.pointer:
            return logits, None, None
        q, before, current = self.pointer_proj(x).chunk(3, -1)
        # La clave de j combina el estado anterior a j y el token j, que es lo que se copia.
        key = current + F.pad(before[:, :-1], (0, 0, 1, 0))
        score = (norm(q) @ norm(key).mT).float() * (self.config.copy_scale * self.config.pointer ** -0.5)
        allowed = same_doc_causal(ids, self.config.eos_token_id)
        copy = score.masked_fill(~allowed, -torch.inf).softmax(-1)
        return logits, copy, self.copy_gate(x).squeeze(-1).float() - 2

    def token_nll(self, ids, y, mask=None):
        """NLL de cada objetivo (b, t) bajo la mezcla vocabulario + copia, sin materializar (b, t, vocab)."""
        logits, copy, gate = self.parts(ids, mask)
        ce = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none").view_as(y)
        if copy is None:
            return ce
        hit = (copy * (ids[:, None, :] == y[:, :, None])).sum(-1)
        return -torch.logaddexp(F.logsigmoid(-gate) - ce, F.logsigmoid(gate) + hit.clamp_min(1e-30).log())

    def log_probs(self, ids, mask=None):
        """Log-probabilidades (b, t, vocab) de la mezcla: lo que ve lm-eval como «logits»."""
        logits, copy, gate = self.parts(ids, mask)
        if copy is None:
            return logits.float().log_softmax(-1)
        prob = logits.float().softmax(-1) * (-gate).sigmoid().unsqueeze(-1)
        prob.scatter_add_(-1, ids[:, None, :].expand_as(copy), copy * gate.sigmoid().unsqueeze(-1))
        return prob.clamp_min(1e-38).log()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        if attention_mask is not None and not bool(attention_mask[:, 0].all()):
            raise ValueError("R5 solo admite relleno a la derecha")
        mask = same_doc_causal(input_ids, self.config.eos_token_id) if self.config.doc_mask else None
        logp = self.log_probs(input_ids, mask)
        loss = None
        if labels is not None:
            loss = F.nll_loss(logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutput(loss=loss, logits=logp)


R5Config.register_for_auto_class()
R5LM.register_for_auto_class("AutoModelForCausalLM")
