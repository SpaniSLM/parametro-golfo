"""R8: R7 (tronco estrecho con mezcla de expertos) más dos piezas nuevas, ambas desactivadas por defecto.

- `gate_feats`: las puertas de la mezcla final (modelo / puntero de copia / rama n-grama) ven, además del estado
  oculto, lo segura que está cada rama: log del peso total de coincidencias n-grama (crece con el orden y el
  número de apariciones), si hay coincidencia, la probabilidad máxima del puntero y la log-probabilidad máxima
  del modelo. Es la idea de los mezcladores de PAQ: el peso de cada predictor depende de su confianza.
- `ngram_learn` / `ngram_extra`: pesos por longitud de coincidencia aprendidos (en log) en la rama n-grama, y
  ramas extra que solo cuentan coincidencias de al menos k tokens, cada una con sus pesos y su puerta (como las
  ramas de sufijo con descuento aprendido de alberti-v3, #159, sobre nuestra rama n-grama de R6).
- tablas léxicas "sx" y "pw" (morfología por caracteres, idea de lex_v6 de #159): "sx" = últimos 3 caracteres del
  token actual y del anterior; "pw" = 3 primeros caracteres de la palabra en curso, 3 últimos del token actual y
  posición del token en la palabra. Los ids de prefijo/sufijo de cada token van en buffers (como canon_table).
- `moe_latent`: LatentMoE (NVIDIA): los expertos trabajan en un espacio latente de `moe_latent` dimensiones; una
  proyección baja el token antes de los expertos y otra sube su suma. El enrutador y el experto compartido siguen en
  la dimensión del tronco. Con los mismos FLOPs caben más expertos o un top-k mayor.
- `router_lang`: el MoE acepta un peso por token (por lengua) en su balanceo; lo usa train_r8.py.
- `mosaic`: Memory Mosaics (Zhang et al. 2024): en la última cabeza KV la clave de la posición s es la de s-1
  (mezcla aprendida, empieza en 1), así la consulta del token actual encuentra lo que siguió a sus apariciones
  anteriores: inducción en una capa. Causal: s <= t y s-1 < s.
- `ssmax`: Scalable-Softmax centrado y consciente de la máscara (modded-nanogpt #409): la consulta de cada cabeza
  se escala por 1 + s_h·(log n − 5), con n los tokens visibles del documento y s_h aprendido (empieza en 0).

Lo que sigue describe R7, sin cambios:

Se usa tal cual para entrenar y para evaluar con transformers (trust_remote_code=True): el mismo código
produce la pérdida de entrenamiento y las log-probabilidades del examen.

Cambios frente a R6:
- `moe_experts`/`moe_topk`/`moe_hidden`/`moe_shared`: FFN de mezcla de expertos de grano fino sin descartar
  tokens (cada token usa su experto compartido y sus top-k, que dependen solo de su propio estado: es causal).
  Enrutador sigmoide con sesgo de balanceo sin pérdida (lo ajusta train_r7.py) y pérdida auxiliar Switch pequeña.
- `attn_dim`: dimensión interna de la atención distinta del ancho del tronco (Q = attn_dim, K/V con GQA).
- `lex_sizes`/`lex_dim`: memoria léxica de varias tablas hash (bigramas crudos y canónicos, trigramas, 4-gramas y
  bigrama con salto) con tamaños primos, que no son múltiplos del vocabulario, y signo ±1 por n-grama para que las
  colisiones se cancelen. Las tablas se suman (Over-Encoding, Huang et al. 2025) y se inyectan en la entrada y en
  cada capa (PLE). Sustituyen a la tabla de pares de R5 (65.536 filas = 4 × vocabulario, índice con XOR).
- `value_embeds`: embeddings de valor por token en las primeras y últimas capas (modded-nanogpt).
- `backout`: resta aprendida del residuo de una capa intermedia antes de la cabeza (modded-nanogpt).
- `softcap`: tope asimétrico de los logits, c·sigmoid((l + 5)/7,5) (modded-nanogpt / Parameter Golf).

Nada mira tokens futuros ni cruza un <eos> hacia el documento anterior: el <eos> abre el documento siguiente,
como el prefijo del examen.

Créditos: R6 (este repositorio) y lo que acredita: Cauce (EduardGilM, #37/#44/#48), Tramontana/Pícaro
(ArthurOstapenko, #81/#82), Brétema (rubenfb23, #75–#78), Lexical SplineKAN (EduardGilM, #89), N-gram PLE
(Jamarlli, #98), todos Apache-2.0. MoE con balanceo dual: DeepSeek-V3 (sesgo sin pérdida) y Switch Transformer;
lo usan en Minigolfo Cauce-MoE (maarcoscuesta18, #108), Pícaro-v2 (#111) y machado (Iznardo, #131).
Value embeddings, backout y softcap: modded-nanogpt (KellerJordan y colaboradores, MIT). Reimplementado aquí.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

try:
    from torch.nn.attention.flex_attention import BlockMask, flex_attention
except ImportError:  # pragma: no cover
    BlockMask, flex_attention = (), None

# grouped_mm público (PyTorch >= 2.9) o el privado de versiones anteriores; si no hay, bucle por experto.
_GROUPED_MM = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
LEX_KINDS = ("b2", "c2", "c3", "c4", "s2", "b3", "sx", "pw")  # crudo/canónico, orden; s2 = (t-2, t); sx/pw: afijos
_MULT = (1000003, 999983, 998651, 997879, 996953)  # multiplicadores del hash por posición


def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def prime_below(n, skip=0):
    """El (skip+1)-ésimo primo menor o igual que n."""
    while True:
        if is_prime(n):
            if skip == 0:
                return n
            skip -= 1
        n -= 1


class R8Config(PretrainedConfig):
    model_type = "r8golfo"

    def __init__(self, vocab_size=16384, hidden_size=320, num_hidden_layers=14, head_dim=64, attn_dim=256,
                 num_key_value_heads=2, intermediate_size=1280, moe_experts=32, moe_topk=2, moe_hidden=384,
                 moe_shared=448, pointer=64, copy_scale=1.65, copy_heads=1, copy_null=False,
                 lex_sizes=(), lex_dim=48, ple=32, canon=True, ngram=True, ngram_weights=(1.0, 8.0, 64.0, 512.0),
                 gate_feats=False, ssmax=False, ngram_learn=False, ngram_extra=(), moe_latent=0, lex_dropout=0.0, mosaic=False, xsa=True, gated=True, doc_mask=True, conv=4, value_residual=True, unet=True, lag2=True,
                 act="xielu", z_loss=1e-4, logit_calib=True, value_embeds=0, backout=False, softcap=0.0,
                 rope_theta=10000.0, max_position_embeddings=1000, bos_token_id=0, eos_token_id=1,
                 tie_word_embeddings=False, use_cache=False, **kw):
        self.vocab_size, self.hidden_size, self.num_hidden_layers = vocab_size, hidden_size, num_hidden_layers
        self.head_dim, self.attn_dim = head_dim, attn_dim
        self.num_attention_heads = attn_dim // head_dim
        self.num_key_value_heads = num_key_value_heads or self.num_attention_heads
        assert self.num_attention_heads % self.num_key_value_heads == 0 and self.num_attention_heads <= hidden_size
        self.intermediate_size = intermediate_size  # FFN denso si moe_experts == 0
        self.moe_experts, self.moe_topk, self.moe_hidden, self.moe_shared = moe_experts, moe_topk, moe_hidden, moe_shared
        self.pointer, self.copy_scale, self.copy_heads, self.copy_null = pointer, copy_scale, copy_heads, copy_null
        self.lex_sizes, self.lex_dim, self.ple, self.canon = list(lex_sizes), lex_dim, ple, canon
        assert len(self.lex_sizes) <= len(LEX_KINDS)
        self.ngram, self.ngram_weights = ngram, tuple(ngram_weights)
        self.xsa, self.gated, self.doc_mask, self.rope_theta = xsa, gated, doc_mask, rope_theta
        self.conv, self.value_residual, self.unet, self.lag2 = conv, value_residual, unet, lag2
        self.act, self.z_loss, self.logit_calib = act, z_loss, logit_calib
        self.value_embeds, self.backout, self.softcap = value_embeds, backout, softcap
        self.max_position_embeddings = max_position_embeddings
        self.gate_feats, self.ssmax = gate_feats, ssmax
        self.ngram_learn, self.ngram_extra = ngram_learn, tuple(ngram_extra)
        self.moe_latent = moe_latent
        self.lex_dropout = lex_dropout
        self.mosaic = mosaic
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


def doc_pos(ids, eos):
    """Posición dentro del documento (el <eos> que lo abre es la 0; antes del primer <eos>, desde el inicio)."""
    t = ids.size(1)
    ar = torch.arange(t, device=ids.device).expand_as(ids)
    start = torch.where(ids.eq(eos), ar, torch.zeros_like(ar)).cummax(-1).values
    return ar - start


def same_doc_causal(ids, eos):
    """Máscara booleana (b, t, t): j <= i y del mismo documento."""
    doc = doc_ids(ids, eos)
    return (doc[:, :, None] == doc[:, None, :]).tril()


def shift_back(x, k, value=0):
    """x[:, i - k] en la posición i (relleno con `value` al principio)."""
    if k == 0:
        return x
    pad = (k, 0) if x.dim() == 2 else (0, 0, k, 0)
    return F.pad(x[:, :-k], pad, value=value)


def ngram_masks(ids, doc, orders):
    """Máscaras (b, t, t) de coincidencia de al menos 1, 2, … `orders` tokens (mismo documento, j < i)."""
    t = ids.size(1)
    strict = torch.ones(t, t, dtype=torch.bool, device=ids.device).tril(-1)
    m = (ids[:, :, None] == ids[:, None, :]) & (doc[:, :, None] == doc[:, None, :]) & strict
    out = [m]
    for k in range(1, orders):
        same = shift_back(ids, k, -1)
        m = m & (same[:, :, None] == same[:, None, :]) & (doc[:, :, None] == shift_back(doc, k, -1)[:, None, :])
        out.append(m)
    return out


def ngram_branch(masks, weights):
    """Reparto de una rama: cada coincidencia de longitud L pesa weights[L-1] (0 = no cuenta)."""
    w, prev = 0, 0
    for m, wk in zip(masks, weights):
        w = w + m.float() * (wk - prev)
        prev = wk
    total = w.sum(-1, keepdim=True)
    return w / total.clamp_min(1e-30), total.squeeze(-1)


class CausalConv(nn.Module):
    """Convolución causal depthwise de k pasos, identidad al empezar, que no mira antes del <eos> del documento."""

    def __init__(self, d, k):
        super().__init__()
        w = torch.zeros(k, d)
        w[0] = 1.0
        self.weight = nn.Parameter(w)

    def forward(self, x, doc):
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for off in range(1, min(w.size(0), x.size(1))):
            keep = (shift_back(doc, off, -1) == doc).unsqueeze(-1).to(x.dtype)
            out = out + shift_back(x, off) * keep * w[off]
        return out


class XIELU(nn.Module):
    """xIELU: cuadrática entrenable en la parte positiva y exponencial integrada en la negativa."""

    def __init__(self, alpha_p=0.8, alpha_n=0.8, beta=0.5):
        super().__init__()
        self.alpha_p = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_p))))
        self.alpha_n = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_n))))
        self.beta = beta

    def forward(self, x):
        ap, an = F.softplus(self.alpha_p).to(x.dtype), F.softplus(self.alpha_n).to(x.dtype)
        neg = an * torch.expm1(x.clamp(-10.0, 0.0)) - an * x + self.beta * x
        return torch.where(x > 0, ap * x * x + self.beta * x, neg)


def activation(c):
    return XIELU() if c.act == "xielu" else None


def act_fn(module, u):
    return module(u) if module is not None else F.relu(u).square()


class MoE(nn.Module):
    """Experto compartido + E expertos top-k sin descartar tokens.

    Pesos de los expertos en formato (E, salida, entrada), como nn.Linear apilados. El enrutador puntúa con
    sigmoide; el sesgo `router_bias` (buffer, fuera del gradiente) solo decide qué expertos se eligen.
    """

    def __init__(self, c):
        super().__init__()
        d, e, h = c.hidden_size, c.moe_experts, c.moe_hidden
        self.e, self.k = e, c.moe_topk
        self.router = nn.Linear(d, e, bias=False)
        de = c.moe_latent or d  # dimensión en la que trabajan los expertos
        if c.moe_latent:
            self.lat_down, self.lat_up = nn.Linear(d, de, bias=False), nn.Linear(de, d, bias=False)
        self.w_up = nn.Parameter(torch.empty(e, h, de))
        self.w_down = nn.Parameter(torch.empty(e, de, h))
        if c.moe_shared:
            self.s_up, self.s_down = nn.Linear(d, c.moe_shared, bias=False), nn.Linear(c.moe_shared, d, bias=False)
        self.act = activation(c)
        self.register_buffer("router_bias", torch.zeros(e), persistent=True)

    def forward(self, z, tokw=None):
        b, t, d = z.shape
        flat = z.reshape(-1, d)
        n = flat.size(0)
        score = self.router(flat).float().sigmoid()  # (n, e)
        choice = (score + self.router_bias).topk(self.k, -1).indices  # (n, k)
        gate = score.gather(-1, choice)
        gate = gate / gate.sum(-1, keepdim=True).clamp_min(1e-9)
        # Pérdida Switch: fracción de asignaciones por experto (sin gradiente) × probabilidad media normalizada.
        ones = torch.ones(n * self.k, device=z.device)
        load = torch.zeros(self.e, device=z.device, dtype=torch.float32).scatter_add_(0, choice.flatten(), ones)
        pnorm = score / score.sum(-1, keepdim=True).clamp_min(1e-9)
        if tokw is None:
            frac, prob, bal = load / (n * self.k), pnorm.mean(0), load
        else:  # balanceo ponderado por lengua: cuenta cada token con su peso (media 1)
            wk = tokw.reshape(-1, 1).float()
            bal = torch.zeros_like(load).scatter_add_(0, choice.flatten(), wk.expand(-1, self.k).flatten())
            frac, prob = bal / bal.sum().clamp_min(1e-9), (pnorm * wk).sum(0) / wk.sum().clamp_min(1e-9)
        aux = self.e * (frac * prob).sum()
        expert = choice.flatten()
        order = expert.argsort(stable=True)
        token = order // self.k
        src = norm(self.lat_down(flat)) if hasattr(self, "lat_down") else flat
        xs = src[token]
        dtype = xs.dtype
        up, down = self.w_up.to(dtype), self.w_down.to(dtype)
        if xs.is_cuda and _GROUPED_MM is not None:
            offs = load.to(torch.int32).cumsum(0, dtype=torch.int32)
            hid = _GROUPED_MM(xs, up.transpose(-2, -1), offs=offs)
            hid = act_fn(self.act, hid).to(dtype)  # autocast sube xIELU a float32
            out = _GROUPED_MM(hid, down.transpose(-2, -1), offs=offs)
        else:  # CPU / meta: bucle por experto, mismo resultado
            sorted_e = expert[order]
            out = xs.new_zeros(xs.shape)
            for i in range(self.e):
                sel = sorted_e == i
                if sel.any():
                    out[sel] = act_fn(self.act, xs[sel] @ up[i].T) @ down[i].T
        out = out * gate.flatten()[order].unsqueeze(-1).to(out.dtype)
        y = src.new_zeros(n, src.size(-1)).index_add_(0, token, out.to(src.dtype))
        if hasattr(self, "lat_up"):
            y = self.lat_up(y)
        if hasattr(self, "s_up"):
            y = y + self.s_down(act_fn(self.act, self.s_up(flat)))
        return y.view(b, t, d), aux, bal


class Block(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        d = c.hidden_size
        self.heads, self.kv, self.xsa, self.hd = c.num_attention_heads, c.num_key_value_heads, c.xsa, c.head_dim
        self.q_dim, self.kv_dim = c.attn_dim, self.kv * c.head_dim
        self.qkv = nn.Linear(d, self.q_dim + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(self.q_dim, d, bias=False)
        if c.moe_experts:
            self.moe = MoE(c)
        else:
            self.up, self.down = nn.Linear(d, c.intermediate_size, bias=False), nn.Linear(c.intermediate_size, d, bias=False)
            self.act = activation(c)
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
        self.mix = nn.Parameter(torch.zeros(d))
        self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated else None
        if c.value_residual and index > 0:
            self.vres = nn.Parameter(torch.full((self.kv, 1, 1), 0.15))
        if c.conv:
            self.conv_a, self.conv_f = CausalConv(d, c.conv), CausalConv(d, c.conv)
        self.ve_gain = nn.Parameter(torch.full((self.kv, 1, 1), 0.5))
        if c.ssmax:
            self.ssmax = nn.Parameter(torch.zeros(self.heads, 1, 1))
        if getattr(c, "mosaic", False):
            self.mosaic = nn.Parameter(torch.ones(1))

    def forward(self, x, x0, cos, sin, mask, doc=None, v0=None, ve=None, logn=None, tokw=None):
        b, t, d = x.shape
        x = x + self.mix.to(x.dtype) * x0
        z = norm(x)
        if hasattr(self, "conv_a"):
            z = self.conv_a(z, doc)
        q, k, v = self.qkv(z).split([self.q_dim, self.kv_dim, self.kv_dim], -1)
        q = q.view(b, t, self.heads, -1).transpose(1, 2)
        k, v = (u.view(b, t, self.kv, -1).transpose(1, 2) for u in (k, v))
        if hasattr(self, "mosaic"):  # Memory Mosaics: la última cabeza KV indexa cada posición s por la clave de s-1
            kl = k[:, -1:]
            kp = F.pad(kl[:, :, :-1], (0, 0, 1, 0))
            if doc is not None:  # sin clave previa al empezar documento
                kp = kp * (doc == shift_back(doc, 1, -1))[:, None, :, None].to(kp.dtype)
            k = torch.cat([k[:, :-1], kl + self.mosaic.to(k.dtype) * (kp - kl)], 1)
        if ve is not None:
            v = v + self.ve_gain.to(v.dtype) * ve
        v_first = v
        if hasattr(self, "vres") and v0 is not None:
            v = v + self.vres.to(v.dtype) * (v0 - v)
        q = rope(norm(q), cos, sin) * self.gain.to(q.dtype)
        if logn is not None and hasattr(self, "ssmax"):  # (b, 1, t, 1): log de los tokens visibles, centrado
            q = q * (1 + self.ssmax.to(q.dtype) * logn)
        k = rope(norm(k), cos, sin)
        extra = {"enable_gqa": True} if self.kv != self.heads else {}
        if mask is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, **extra)
        elif isinstance(mask, BlockMask):
            a = flex_attention(q, k, v, block_mask=mask, **extra)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None], **extra)
        if self.xsa:  # quita a la salida su componente sobre el valor propio
            u = F.normalize(v if not extra else v.repeat_interleave(self.heads // self.kv, 1), dim=-1)
            a = a - (a * u).sum(-1, keepdim=True) * u
        a = a.transpose(1, 2)
        if self.gate is not None:
            g = F.linear(z[..., : self.heads], self.gate.view(self.heads, self.heads).to(z.dtype))
            a = a * (2 * g.sigmoid()).unsqueeze(-1)
        x = x + self.proj(a.reshape(b, t, self.q_dim))
        z = norm(x)
        if hasattr(self, "conv_f"):
            z = self.conv_f(z, doc)
        if hasattr(self, "moe"):
            y, aux, load = self.moe(z, tokw)
            return x + y, v_first, aux, load
        return x + self.down(act_fn(self.act, self.up(z))), v_first, None, None


class R8LM(PreTrainedModel):
    config_class = R8Config
    base_model_prefix = "r8"
    _supports_sdpa = True
    _tied_weights_keys = []

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        if c.lag2:
            self.lag2 = nn.Parameter(torch.zeros(d))
        self.lex = nn.ModuleList(nn.Embedding(s, c.lex_dim) for s in c.lex_sizes)
        if c.lex_sizes:
            self.lex_proj = nn.Linear(c.lex_dim, d, bias=False)
            self.lex_gate = nn.Linear(d, 1, bias=False)
            if c.ple:
                self.ple_read = nn.ModuleList(nn.Linear(c.lex_dim, c.ple, bias=False) for _ in range(c.num_hidden_layers))
                self.ple_gate = nn.ModuleList(nn.Linear(d, c.ple, bias=False) for _ in range(c.num_hidden_layers))
                self.ple_out = nn.ModuleList(nn.Linear(c.ple, d, bias=False) for _ in range(c.num_hidden_layers))
        if c.value_embeds:
            self.ve = nn.ModuleList(nn.Embedding(c.vocab_size, c.num_key_value_heads * c.head_dim)
                                    for _ in range(c.value_embeds))
        self.layers = nn.ModuleList(Block(c, i) for i in range(c.num_hidden_layers))
        if c.unet:
            self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2))
        if c.backout:
            self.backout_scale = nn.Parameter(torch.zeros(()))
        self.head = nn.Linear(d, c.vocab_size, bias=False)
        if c.pointer:
            self.pointer_proj = nn.Linear(d, 3 * c.pointer * c.copy_heads, bias=False)
            self.copy_gate = nn.Linear(d, 1, bias=False)
            if c.copy_heads > 1:
                self.copy_router = nn.Linear(d, c.copy_heads, bias=False)
        if c.ngram:
            self.ngram_gate = nn.Linear(d, 1, bias=False)
            if c.ngram_learn:
                self.ngram_logw = nn.Parameter(torch.tensor(c.ngram_weights).log())
            if c.ngram_extra:
                base = torch.tensor(c.ngram_weights).log()
                self.ngram_xlogw = nn.Parameter(base.repeat(len(c.ngram_extra), 1))
                self.ngram_xgate = nn.Linear(d, len(c.ngram_extra), bias=False)
        if c.logit_calib:
            self.calib = nn.Parameter(torch.zeros(2))
        if c.gate_feats and (c.pointer or c.ngram):
            self.feat_gate = nn.Linear(4, int(bool(c.pointer)) + (1 + len(c.ngram_extra)) * int(bool(c.ngram)),
                                       bias=False)
        # Tabla de ids canónicos (en float para que la media móvil de los pesos la deje intacta).
        self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.float32), persistent=True)
        if any(k in ("sx", "pw") for k in LEX_KINDS[: len(c.lex_sizes)]):
            # (sufijo de 3 caracteres, prefijo de 3 caracteres, empieza palabra) de cada token; los rellena train_r8.py
            self.register_buffer("affix_table", torch.zeros(c.vocab_size, 3), persistent=True)
        self.post_init()
        resid = 0.02 / (2 * c.num_hidden_layers) ** 0.5
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, std=resid)
            if hasattr(layer, "moe"):
                nn.init.normal_(layer.moe.w_up, std=0.02)
                nn.init.normal_(layer.moe.w_down, std=resid)
                if hasattr(layer.moe, "lat_up"):
                    nn.init.normal_(layer.moe.lat_up.weight, std=resid)
                if hasattr(layer.moe, "s_down"):
                    nn.init.normal_(layer.moe.s_down.weight, std=resid)
            else:
                nn.init.normal_(layer.down.weight, std=resid)
        nn.init.normal_(self.head.weight, std=0.007)
        for m in getattr(self, "ple_out", ()):
            nn.init.normal_(m.weight, std=resid)
        for name in ("lex_gate", "copy_gate", "copy_router", "ngram_gate", "feat_gate", "ngram_xgate"):
            if hasattr(self, name):
                nn.init.zeros_(getattr(self, name).weight)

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

    def lexical(self, ids):
        """Suma de las tablas hash (b, t, lex_dim). Los tokens de antes del documento valen el centinela V."""
        c = self.config
        sentinel = c.vocab_size
        pos = doc_pos(ids, c.eos_token_id)
        canon = self.canon_table[ids].long() if c.canon else ids

        def ctx(src, l):  # token de hace l posiciones, o el centinela si cae antes del documento
            return shift_back(src, l, sentinel).masked_fill(pos < l, sentinel)

        specs = {"b2": (ids, (1,)), "c2": (canon, (1,)), "c3": (canon, (1, 2)), "c4": (canon, (1, 2, 3)),
                 "s2": (canon, (2,)), "b3": (ids, (1, 2))}
        if hasattr(self, "affix_table"):
            aff = self.affix_table[ids].long()
            suf, pre, start = aff[..., 0], aff[..., 1], aff[..., 2].bool() | ids.eq(c.eos_token_id)
            ar = torch.arange(ids.size(1), device=ids.device).expand_as(ids)
            wstart = torch.where(start, ar, torch.zeros_like(ar)).cummax(-1).values
            wpos = (ar - wstart).clamp(max=3)
            specs["sx"] = (suf, (1,))
            specs["pw"] = (pre.gather(1, wstart) * 4 + wpos, ())  # + sufijo actual, abajo
            pw_suf = suf
        # lex_dropout (picaro-v3 #170): en entrenamiento, cada tabla se apaga para cada token con probabilidad p
        p = getattr(c, "lex_dropout", 0.0) if self.training else 0.0
        keep_t = torch.ones(*ids.shape, len(self.lex), device=ids.device)
        if p > 0:
            keep_t = (torch.rand_like(keep_t) >= p).float() / (1 - p)
        total = 0
        for i, (kind, table) in enumerate(zip(LEX_KINDS, self.lex)):
            src, lags = specs[kind]
            h = src * _MULT[0]
            for j, l in enumerate(lags):
                h = h ^ (ctx(src, l) * _MULT[j + 1])
            if kind == "pw":
                h = h ^ (pw_suf * _MULT[1])
            h = h + 7919 * (i + 1)
            sign = 1 - 2 * ((h // 3) % 2)  # ±1 que depende del n-grama
            total = total + table(h % table.num_embeddings) * (sign.unsqueeze(-1) * keep_t[..., i:i + 1]).to(table.weight.dtype)
        return total

    def trunk(self, ids, mask=None, tokw=None):
        """Estados finales normalizados y lista de (aux, carga) del MoE por capa."""
        c, eos = self.config, self.config.eos_token_id
        x = self.tokens(ids)
        if x.device.type != "meta" and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = norm(x)
        emb = x
        prev = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev * ids.ne(eos).unsqueeze(-1).to(x.dtype)
        if c.lag2:
            keep = ids.ne(eos) & shift_back(ids, 1, eos).ne(eos)
            x = x + self.lag2.to(x.dtype) * shift_back(emb, 2) * keep.unsqueeze(-1).to(x.dtype)
        mem = None
        if c.lex_sizes:
            mem = norm(self.lexical(ids).to(x.dtype))
            x = x + norm(self.lex_proj(mem)) * (self.lex_gate(x) - 1.5).sigmoid()
        x0 = x
        cos, sin = self._rope(ids.size(1), ids.device, x.dtype)
        doc = doc_ids(ids, eos) if c.conv else None
        logn = ((doc_pos(ids, eos) + 1).float().log() - 5.0)[:, None, :, None].to(x.dtype) if c.ssmax else None
        b, t = ids.shape
        ves = [norm(e(ids).to(x.dtype)).view(b, t, c.num_key_value_heads, -1).transpose(1, 2)
               for e in getattr(self, "ve", ())]
        n_layers, nv = c.num_hidden_layers, len(ves)
        v0, skips, half, stats, stash = None, [], n_layers // 2, [], None
        for i, layer in enumerate(self.layers):
            if c.unet and i >= n_layers - half:
                j = n_layers - 1 - i
                x = x + self.unet_scales[j].to(x.dtype) * skips[j]
            ve = ves[i] if i < nv else ves[n_layers - 1 - i] if n_layers - 1 - i < nv else None
            x, v, aux, load = layer(x, x0, cos, sin, mask, doc, v0, ve, logn, tokw)
            if aux is not None:
                stats.append((aux, load))
            if mem is not None and c.ple:
                x = x + self.ple_out[i](F.silu(self.ple_gate[i](norm(x))) * norm(self.ple_read[i](mem)))
            if v0 is None and c.value_residual:
                v0 = v
            if c.unet and i < half:
                skips.append(x)
            if c.backout and i == (2 * n_layers) // 3:
                stash = x
        if stash is not None:
            x = x - self.backout_scale.to(x.dtype) * stash
        return norm(x), stats

    def _copy(self, x, ids, allowed):
        c, hh, p = self.config, self.config.copy_heads, self.config.pointer
        q, before, current = self.pointer_proj(x).chunk(3, -1)
        before = F.pad(before[:, :-1], (0, 0, 1, 0))
        before = before * ids.ne(c.eos_token_id).unsqueeze(-1).to(before.dtype)
        key = current + before
        b, t = ids.shape
        if hh > 1:
            q, key = (u.view(b, t, hh, p).transpose(1, 2) for u in (q, key))
        score = (norm(q) @ norm(key).mT).float() * (c.copy_scale * p ** -0.5)
        mask = allowed if hh == 1 else allowed[:, None]
        score = score.masked_fill(~mask, -torch.inf)
        null = None
        if c.copy_null:
            full = torch.cat((score, score.new_zeros(*score.shape[:-1], 1)), -1).softmax(-1)
            copy, null = full[..., :-1], full[..., -1]
        else:
            copy = score.softmax(-1)
        if hh > 1:
            route = self.copy_router(x).float().softmax(-1).transpose(1, 2)
            copy = (copy * route.unsqueeze(-1)).sum(1)
            null = (null * route).sum(1) if null is not None else None
        return copy, null

    def parts(self, ids, mask=None, tokw=None):
        """Logits, ramas [(reparto (b, t, t), token)], log-pesos y pesos de la mezcla, y estadísticas del MoE."""
        c = self.config
        x, stats = self.trunk(ids, mask, tokw)
        logits = self.head(x)
        if c.softcap:
            logits = c.softcap * torch.sigmoid((logits.float() + 5) / 7.5)
        if c.logit_calib:
            logits = logits.float()
            logits = logits + F.logsigmoid(self.calib[0] * logits + self.calib[1])
        if not (c.pointer or c.ngram):
            return logits, [], [None], [None], stats
        allowed = same_doc_causal(ids, c.eos_token_id)
        branches, gates = [], [torch.zeros(ids.shape, device=ids.device)]
        null = None
        feats = [torch.zeros(ids.shape, device=ids.device)] * 4
        if c.pointer:
            copy, null = self._copy(x, ids, allowed)
            branches.append((copy, ids))
            gates.append(self.copy_gate(x).squeeze(-1).float() - 2)
            feats[2] = copy.detach().amax(-1)
        if c.ngram:
            nxt = F.pad(ids[:, 1:], (0, 1))
            masks = ngram_masks(ids, doc_ids(ids, c.eos_token_id), len(c.ngram_weights))
            wts = self.ngram_logw.float().exp() if c.ngram_learn else c.ngram_weights
            cont, ng_total = ngram_branch(masks, wts)
            has = ng_total > 0
            branches.append((cont, nxt))
            gates.append(self.ngram_gate(x).squeeze(-1).float() - 2)
            feats[0], feats[1] = ng_total.detach().log1p() / 7, has.float()
            extra_has = []
            if c.ngram_extra:
                xg = self.ngram_xgate(x).float() - 2
                for j, k in enumerate(c.ngram_extra):  # solo coincidencias de k o más tokens
                    wj = self.ngram_xlogw[j].float().exp() * (torch.arange(len(c.ngram_weights), device=ids.device) >= k - 1)
                    dist, tot = ngram_branch(masks, wj)
                    branches.append((dist, nxt))
                    gates.append(xg[..., j])
                    extra_has.append(tot > 0)
        if hasattr(self, "feat_gate"):  # confianza de cada rama (sin gradiente hacia ellas)
            lg = logits.detach().float()
            feats[3] = lg.amax(-1) - lg.logsumexp(-1)
            extra = self.feat_gate(torch.stack(feats, -1)).unbind(-1)
            gates[1:] = [g + e for g, e in zip(gates[1:], extra)]
        if c.ngram:  # la rama n-grama y sus extras van al final, en orden
            hs = [has, *extra_has]
            first = len(gates) - len(hs)
            for j, h in enumerate(hs):
                gates[first + j] = gates[first + j].masked_fill(~h, -torch.inf)
        logw = list(torch.stack(gates, -1).log_softmax(-1).unbind(-1))
        if null is not None:
            logw[0] = torch.logaddexp(logw[0], logw[1] + null.clamp_min(1e-30).log())
        return logits, branches, logw, [lw.exp() for lw in logw], stats

    def objective(self, ids, y, mask=None, tokw=None):
        """NLL (b, t) de la mezcla, z-loss por fila (b,) o None, pérdida auxiliar del MoE y carga (capas, E)."""
        logits, branches, logw, _, stats = self.parts(ids, mask, tokw)
        ce = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none").view_as(y)
        zl = logits.float().logsumexp(-1).square().mean(-1) if self.config.z_loss else None
        aux = torch.stack([s[0] for s in stats]).mean() if stats else None
        load = torch.stack([s[1] for s in stats]) if stats else None
        if not branches:
            return ce, zl, aux, load
        terms = [logw[0] - ce]
        for (dist, tok), lw in zip(branches, logw[1:]):
            hit = (dist * (tok[:, None, :] == y[:, :, None])).sum(-1)
            terms.append(lw + hit.clamp_min(1e-30).log())
        return -torch.stack(terms, -1).logsumexp(-1), zl, aux, load

    def token_nll(self, ids, y, mask=None):
        return self.objective(ids, y, mask)[0]

    def log_probs(self, ids, mask=None):
        """Log-probabilidades (b, t, vocab) de la mezcla: lo que ve lm-eval como «logits»."""
        logits, branches, _, w, _ = self.parts(ids, mask)
        if not branches:
            return logits.float().log_softmax(-1)
        prob = logits.float().softmax(-1) * w[0].unsqueeze(-1)
        for (dist, tok), wb in zip(branches, w[1:]):
            prob.scatter_add_(-1, tok[:, None, :].expand_as(dist), dist * wb.unsqueeze(-1))
        return prob.clamp_min(1e-38).log()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        if attention_mask is not None and not bool(attention_mask[:, 0].all()):
            raise ValueError("R8 solo admite relleno a la derecha")
        mask = same_doc_causal(input_ids, self.config.eos_token_id) if self.config.doc_mask else None
        logp = self.log_probs(input_ids, mask)
        loss = None
        if labels is not None:
            loss = F.nll_loss(logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutput(loss=loss, logits=logp)


R8Config.register_for_auto_class()
R8LM.register_for_auto_class("AutoModelForCausalLM")
