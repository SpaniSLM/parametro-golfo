#!/usr/bin/env python3
"""Entrena R8: R7 con la regla de Minigolfo del 30-12-2026 y cuatro mejoras opcionales, con contexto 1.000 y 3e17 FLOPs.

Datos: como máximo las 500.000 primeras filas distintas (--distintas), en orden y sin barajar. Si el presupuesto
pide más filas, se vuelve a empezar desde la primera; las filas repetidas se declaran en receta.json ("datos").

  python golfo/r8/train_r8.py --nombre r8_s101 --micro 48 --puertas --ssmax --ademamix 5 --canon-utf8
  python golfo/r8/train_r8.py --nombre prueba --frac 0.03 --distintas 15000 --micro 8 --val-filas 1000
      # ablación: misma proporción filas leídas / distintas que la receta completa (3,8 épocas)

Mejoras (todas desactivadas por defecto, para que la receta sin opciones sea R7 con épocas):
- --puertas: las puertas de la mezcla final ven la confianza de cada rama (modeling_r8.py, gate_feats).
- --ssmax: Scalable-Softmax centrado y consciente de la máscara en la atención (modeling_r8.py).
- --ademamix-denso: con --ademamix, solo embeddings de token y matrices densas; tablas hash y escalares con AdamW.
- --ademamix ALFA: AdEMAMix (Pagliardini et al. 2024; PR #138) en lugar de AdamW para lo que no va a Muon.
- --canon-utf8: la tabla canónica decodifica los tokens ByteLevel a UTF-8 (agrupa Ó/ó, Ñ/ñ…) y deja aparte los
  tokens que son bytes sueltos de un carácter.
- --wd-lex: weight decay de las tablas léxicas (0 en R7), por si memorizan al repetir épocas.
- --ngram-aprendido / --ngram-extra 3: pesos de la rama n-grama aprendidos y ramas extra de k+ tokens.
- --lex-tablas 8: añade las tablas de afijos "sx" y "pw" (sufijos/prefijos por caracteres).
- --mosaico: Memory Mosaics en la última cabeza KV de cada capa (inducción en una capa).
- --lex-dropout P: apaga cada tabla léxica por token con prob. P al entrenar (picaro-v3 #170).
- --router-lengua TAU: el balanceo del MoE cuenta cada token con peso (w_examen / cuota)^TAU (media 1).
- --latente L: LatentMoE, expertos en un espacio de L dimensiones (0 = como R7).
- --normuon: NorMuon (Li et al. 2025): la actualización ortogonalizada se normaliza por neurona de salida con un
  segundo momento y se reescala a la misma norma.

Optimizador: Muon (Newton-Schulz 5 en el tronco, 3 en los expertos, contados) para las matrices de los bloques y
AdamW/AdEMAMix para el resto. Balanceo del MoE: sesgo sin pérdida (gamma, congelado al final) más pérdida Switch
pequeña. Plan 1-sqrt WSD. Media móvil de los pesos (es lo que se guarda).

Guarda en resultados/NOMBRE/ los cortes ck_010 … ck_100 (carpetas de transformers con la media móvil, el
tokenizador oficial y modeling_r8.py), resume.pt en cada corte, log.jsonl y resumen.json.
"""
import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from data import SHARE, WEIGHTS, CTX, EOS, REVISION, ROOT, TOKENIZER, bytes_per_token_table, evaluate, load_train, load_val_long  # noqa: E402
from modeling_r8 import LEX_KINDS, R8Config, R8LM, doc_ids, prime_below  # noqa: E402

PRESUPUESTO = 3 * 10**17
OBJETIVO_AUTO = 2.99e17
FILAS_DATASET = 2_000_000
LIMITE_MINIGOLFO = 500_000  # filas distintas (regla del 30-12-2026)
CORTES = (10, 25, 50, 75, 100)


def ns_cost(m, n, iters):
    a, b = sorted((m, n))
    return 2 * iters * a * a * (2 * b + a)


def muon_groups(net):
    """Matrices de los bloques (2D) y de los expertos (3D, una matriz por experto), agrupadas por forma.

    Quedan fuera el enrutador, las convoluciones y las tablas (van a AdamW).
    """
    groups = {}
    for name, p in net.named_parameters():
        if not name.startswith("layers.") or "router" in name or ".conv_" in name:
            continue
        if p.ndim == 2:
            groups.setdefault((*p.shape, "tronco"), []).append(p)
        elif p.ndim == 3 and (name.endswith("w_up") or name.endswith("w_down")):
            groups.setdefault((*p.shape[1:], "expertos"), []).append(p)
    return groups


def muon_flops(groups, a):
    total = 0
    for (m, n, role), ps in groups.items():
        count = sum(p.numel() // (m * n) for p in ps)
        total += count * ns_cost(m, n, a.ns_expertos if role == "expertos" else a.ns)
    return total


class AdEMAMix(torch.optim.Optimizer):
    """AdEMAMix (Pagliardini et al. 2024) con weight decay desacoplado, como AdamW más un segundo momento lento.

    m1 (beta1) y v (beta2) como Adam; m2 es una media muy lenta del gradiente (beta3) que se suma con peso alfa.
    alfa y beta3 suben durante los primeros `warm` pasos (calendario del artículo). m2 se guarda en bf16.
    """

    def __init__(self, groups, betas, alpha, beta3, warm, eps=1e-8):
        super().__init__(groups, dict(lr=1e-3, weight_decay=0.0))
        self.b1, self.b2, self.alpha, self.b3, self.warm, self.eps = *betas, alpha, beta3, warm, eps
        self.t = 0

    @torch.no_grad()
    def step(self):
        self.t += 1
        t, b1, b2 = self.t, self.b1, self.b2
        f = min(1.0, t / self.warm)
        alpha = self.alpha * f
        lb1, lb3 = math.log(b1), math.log(self.b3)
        b3 = math.exp(lb1 * lb3 / ((1 - f) * lb3 + f * lb1)) if f < 1 else self.b3
        bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
        for g in self.param_groups:
            ps = [p for p in g["params"] if p.grad is not None]
            if not ps:
                continue
            for p in ps:
                st = self.state[p]
                if not st:
                    st["m1"], st["v"] = torch.zeros_like(p), torch.zeros_like(p)
                    st["m2"] = torch.zeros_like(p, dtype=torch.bfloat16)
            m1 = [self.state[p]["m1"] for p in ps]
            v = [self.state[p]["v"] for p in ps]
            m2 = [self.state[p]["m2"] for p in ps]
            gr = [p.grad for p in ps]
            torch._foreach_lerp_(m1, gr, 1 - b1)
            torch._foreach_mul_(v, b2)
            torch._foreach_addcmul_(v, gr, gr, 1 - b2)
            for a_, gg in zip(m2, gr):
                a_.lerp_(gg.to(a_.dtype), 1 - b3)
            den = torch._foreach_sqrt(torch._foreach_div(v, bc2))
            torch._foreach_add_(den, self.eps)
            num = torch._foreach_div(m1, bc1)
            torch._foreach_add_(num, [x.float() for x in m2], alpha=alpha)
            upd = torch._foreach_div(num, den)
            if g["weight_decay"]:
                torch._foreach_mul_(ps, 1 - g["lr"] * g["weight_decay"])
            torch._foreach_add_(ps, upd, alpha=-g["lr"])

    def state_dict(self):
        st = super().state_dict()
        st["t"] = self.t
        return st

    def load_state_dict(self, st):
        self.t = st.pop("t", 0)
        super().load_state_dict(st)


class Optim:
    def __init__(self, net, a, total):
        self.a, self.total = a, total
        self.groups = muon_groups(net)
        muon_ids = {id(p) for ps in self.groups.values() for p in ps}
        adam = {}
        for name, p in net.named_parameters():
            if id(p) in muon_ids:
                continue
            if name == "tokens.weight" or name.startswith("ve."):
                lr, wd, densa = a.lr_emb, 0.1, True
            elif name.startswith("lex."):
                lr, wd, densa = a.lr_lex, a.wd_lex, False
            elif p.ndim == 2 and ".conv_" not in name:
                lr, wd, densa = a.lr_cabeza, 0.1, True
            else:
                lr, wd, densa = a.lr_escalas, 0.0, False
            densa = densa and p.numel() >= 100 and ".router." not in name  # ni log-pesos ni enrutador
            mix = bool(a.ademamix) and (densa or not a.ademamix_denso)
            adam.setdefault((lr, wd, mix), []).append(p)
        groups = {m: [dict(params=g, peak=lr, weight_decay=wd) for (lr, wd, mm), g in adam.items() if mm == m]
                  for m in (True, False)}
        betas = (0.9, 0.96 ** (a.lote / 100))
        # AdEMAMix: beta3 con vida media proporcional a la ejecución (0,9999 en la receta completa). Con
        # --ademamix-denso solo va a los embeddings de token y a las matrices densas (cabeza, proyecciones);
        # las tablas hash y los escalares siguen con AdamW (a picaro-v3 #170 se le desviaban con AdEMAMix).
        self.opts = []
        if groups[True]:
            self.opts.append(AdEMAMix(groups[True], betas, a.ademamix, 1 - 2 / total, total))
        if groups[False]:
            self.opts.append(torch.optim.AdamW(groups[False], betas=betas, fused=True))
        self.adam = self.opts[0]
        self.n_mix = sum(p.numel() for g in groups[True] for p in g["params"])
        self.n_muon = sum(p.numel() for ps in self.groups.values() for p in ps)
        self.n_adam = sum(p.numel() for g in adam.values() for p in g)
        self.nbuf = [torch.zeros(sum(p.numel() // (m * n) for p in ps), m, 1, device=ps[0].device)
                     for (m, n, _), ps in self.groups.items()] if a.normuon else None
        self.buffers = [torch.zeros(sum(p.numel() // (m * n) for p in ps), m, n, device=ps[0].device)
                        for (m, n, _), ps in self.groups.items()]
        self.warm = max(1, round(30 * total / 20000))
        self.ramp = max(1, round(1000 * total / 20000))

    def scale(self, i):
        a = self.a
        prog = min(1.0, max(0.0, (i / max(self.total - 1, 1) - 1 + a.cooldown) / a.cooldown))
        decay = a.floor + (1 - a.floor) * ((1 - math.sqrt(prog)) if a.bajada == "sqrt" else (1 - prog))
        return min((i + 1) / self.warm, 1.0, decay)

    @staticmethod
    def ortho(x, iters):
        m, n = x.shape[-2:]
        x = (x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)).bfloat16()
        if m > n:
            x = x.mT
        for _ in range(iters):
            aa = x @ x.mT
            b = torch.baddbmm(aa, aa, aa, beta=-4.775, alpha=2.0315)
            x = torch.baddbmm(x, b, x, beta=3.4445)
        return (x.mT if m > n else x).float()

    @torch.no_grad()
    def step(self, i):
        s = self.scale(i)
        for g in (g for o in self.opts for g in o.param_groups):
            g["lr"] = g["peak"] * s
        for o in self.opts:
            o.step()
        beta, lr = min(0.95, 0.85 + 0.1 * i / self.ramp), self.a.lr * s
        for gi, (buf, ((m, n, role), ps)) in enumerate(zip(self.buffers, self.groups.items(), strict=True)):
            grad = torch.cat([p.grad.reshape(-1, m, n) for p in ps])
            buf.lerp_(grad, 1 - beta)
            grad.lerp_(buf, beta)  # Nesterov
            update = self.ortho(grad, self.a.ns_expertos if role == "expertos" else self.a.ns)
            if self.nbuf is not None:  # NorMuon: segundo momento por neurona de salida (fila)
                nb = self.nbuf[gi]
                nb.lerp_(update.square().mean(-1, keepdim=True), 0.05)
                normed = update / (nb / (1 - 0.95 ** (i + 1))).sqrt().clamp_min(1e-8)
                update = normed * (update.norm(dim=(-2, -1), keepdim=True) /
                                   normed.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-8))
            sizes = [p.numel() // (m * n) for p in ps]
            ups = [u.view_as(p) for u, p in zip(update.split(sizes), ps)]
            torch._foreach_mul_(ps, 1 - self.a.wd_muon * lr)
            torch._foreach_add_(ps, ups, alpha=-lr * max(1.0, (m / n) ** 0.5))
        return lr

    def state_dict(self):
        return {"adam": [o.state_dict() for o in self.opts], "muon": self.buffers, "normuon": self.nbuf}

    def load_state_dict(self, st):
        sts = st["adam"] if isinstance(st["adam"], list) else [st["adam"]]
        for o, so in zip(self.opts, sts, strict=True):
            o.load_state_dict(so)
        for dst, src in zip(self.buffers, st["muon"], strict=True):
            dst.copy_(src)
        for dst, src in zip(self.nbuf or [], st.get("normuon") or [], strict=True):
            dst.copy_(src)


def lookup_params(net):
    """Tablas que se indexan (no se multiplican): tokens, memoria léxica y embeddings de valor."""
    n = net.tokens.weight.numel()
    n += sum(t.weight.numel() for t in net.lex)
    n += sum(t.weight.numel() for t in getattr(net, "ve", ()))
    return n


def budget(net, a, tokens, steps, c):
    """FLOPs contando operaciones, con el criterio de R6 y los envíos MoE (#108, #111, #131):

    - modelo: 6 por parámetro activo no indexado y token. Activos = todo lo no indexado menos los expertos no
      elegidos (cada token usa el compartido y k de E expertos). Incluye enrutador, GQA, PLE, proyecciones.
    - atención: QK y AV causales de las cabezas de consulta (6·(CTX+1)·attn_dim por capa) y QK de la copia.
    - n-grama: ~24 operaciones por par (i, j) de la ventana, sin pasada hacia atrás.
    - activación xIELU (~30 por elemento del FFN activo), calibración (18 por logit), softcap (12 por logit).
    - reparto del MoE: copia de entrada y salida, puerta y suma por asignación (8·k·d por capa), enrutador sigmoide
      y top-k (~10·E por capa) y pérdida auxiliar.
    - optimizador: Newton-Schulz sobre todas las matrices (también todos los expertos) y elemento a elemento.
    - EMA (3 por parámetro y paso) e índices (16 por token y tabla; los hash de la memoria léxica, 40 por tabla).
    """
    n = sum(p.numel() for p in net.parameters())
    look = lookup_params(net)
    L, d = c.num_hidden_layers, c.hidden_size
    experts_all = sum(l.moe.w_up.numel() + l.moe.w_down.numel() for l in net.layers if hasattr(l, "moe"))
    de = c.moe_latent or d
    experts_act = L * c.moe_topk * 2 * de * c.moe_hidden if c.moe_experts else 0
    active = n - look - experts_all + experts_act
    groups = muon_groups(net)
    n_muon = sum(p.numel() for ps in groups.values() for p in ps)
    ffn_act = (c.moe_shared + c.moe_topk * c.moe_hidden) if c.moe_experts else c.intermediate_size
    attn = (CTX + 1) * c.attn_dim * L + CTX * c.pointer * c.copy_heads
    parts = {"modelo": 6 * active * tokens, "atencion": 6 * attn * tokens,
             "ngram": ((24 + 8 * len(c.ngram_extra)) * CTX * tokens) if c.ngram else 0,
             "activacion": (30 * ffn_act * L * tokens) if c.act == "xielu" else 0,
             "calibracion": (18 * c.vocab_size * tokens) if c.logit_calib else 0,
             "softcap": (12 * c.vocab_size * tokens) if c.softcap else 0,
             "reparto_moe": ((8 * c.moe_topk * de + 10 * c.moe_experts) * L * tokens) if c.moe_experts else 0,
             "optimizador": muon_flops(groups, a) * steps,
             "optimizador_elementos": ((20 if a.ademamix else 12) * (n - n_muon) + (14 if a.normuon else 10) * n_muon) * steps,
             "puertas": (6 * c.vocab_size * tokens) if c.gate_feats else 0,
             "ssmax": (6 * c.attn_dim * L * tokens) if c.ssmax else 0,
             "mosaico": (9 * c.head_dim * L * tokens) if c.mosaic else 0,
             "ema": 3 * n * steps,
             "indices": (16 * (1 + len(c.lex_sizes) + c.value_embeds) + 40 * len(c.lex_sizes)) * tokens,
             "moe_lengua": (4 * c.moe_topk * L * tokens) if a.router_lengua else 0}
    return {"parametros": n, "activos": active, "indexados": look, "tokens": tokens,
            "flops_6nd": 6 * active * tokens, "flops": sum(parts.values()), "desglose": parts}


def lex_sizes(a):
    return [prime_below(a.lex_filas, i) for i in range(a.lex_tablas)]


def make_config(a, moe_hidden):
    return R8Config(hidden_size=a.d, num_hidden_layers=a.capas, attn_dim=a.attn, num_key_value_heads=a.kv,
                    intermediate_size=a.mlp, moe_experts=a.expertos, moe_topk=a.topk, moe_hidden=moe_hidden,
                    moe_shared=a.compartido, pointer=a.puntero, copy_heads=a.copia_cabezas, copy_null=a.copia_null,
                    lex_sizes=lex_sizes(a), lex_dim=a.lex_dim, ple=a.ple, canon=not a.sin_canon,
                    ngram=not a.sin_ngram, conv=a.conv, value_residual=not a.sin_vres, unet=not a.sin_unet,
                    lag2=not a.sin_lag2, act=a.act, z_loss=a.z_loss, logit_calib=not a.sin_calib,
                    value_embeds=a.ve, backout=not a.sin_backout, softcap=a.softcap, max_position_embeddings=CTX,
                    gate_feats=a.puertas, ssmax=a.ssmax, ngram_learn=a.ngram_aprendido,
                    ngram_extra=tuple(a.ngram_extra), moe_latent=a.latente,
                    lex_dropout=a.lex_dropout, mosaic=a.mosaico)


def plan_budget(a, moe_hidden):
    cfg = make_config(a, moe_hidden)
    with torch.device("meta"):
        net = R8LM(cfg)
    full = a.filas // a.lote
    return budget(net, a, full * a.lote * CTX, full, cfg)


def fits(info):
    return max(info["flops"], info["flops_6nd"])


def auto_hidden(a):
    """El mayor ancho de experto (múltiplo de 32) cuyo presupuesto no pasa de OBJETIVO_AUTO."""
    lo, hi = 1, 4
    while fits(plan_budget(a, hi * 32)) <= OBJETIVO_AUTO:
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if fits(plan_budget(a, mid * 32)) <= OBJETIVO_AUTO else (lo, mid)
    return lo * 32


def canon_table(vocab_size=16384, utf8=False):
    """Id canónico de cada token: agrupa variantes de mayúsculas, NFKC y espacio/salto inicial (como #98)."""
    import unicodedata
    vocab = json.loads(Path(TOKENIZER).read_text(encoding="utf-8"))["model"]["vocab"]
    id_to_tok = {i: t for t, i in vocab.items()}
    table, seen = list(range(vocab_size)), {}
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, k = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + k)
            k += 1
    inv = {chr(c): b for b, c in zip(bs, cs)}
    for i in range(2, vocab_size):
        raw = id_to_tok.get(i, "")
        if utf8:  # bytes reales del token; un trozo de carácter no se decodifica y queda aparte
            try:
                text = bytes(inv[ch] for ch in raw).decode("utf-8")
            except (KeyError, UnicodeDecodeError):
                text = None
            key = (unicodedata.normalize("NFKC", text).strip().lower() or f"\0{raw}") if text is not None else f"\0{raw}"
        else:
            key = unicodedata.normalize("NFKC", raw.replace("Ġ", " ").replace("Ċ", "\n")).strip().lower() or f"\0{raw}"
        table[i] = seen.setdefault(key, len(seen) + 2)
    return table


def affix_table(vocab_size=16384):
    """(id del sufijo de 3 caracteres, id del prefijo de 3 caracteres, empieza palabra) de cada token, en minúsculas.

    Los tokens que no son UTF-8 completo (trozos de carácter) tienen sufijo/prefijo propios y no empiezan palabra.
    """
    vocab = json.loads(Path(TOKENIZER).read_text(encoding="utf-8"))["model"]["vocab"]
    id_to_tok = {i: t for t, i in vocab.items()}
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, k = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + k)
            k += 1
    inv = {chr(c): b for b, c in zip(bs, cs)}
    sufs, pres, out = {}, {}, np.zeros((vocab_size, 3), np.float32)
    for i in range(vocab_size):
        raw = id_to_tok.get(i, "")
        try:
            text = bytes(inv[ch] for ch in raw).decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            text = None
        if i < 2 or not text:
            key = f"\0{i}"
            out[i] = (sufs.setdefault(key, len(sufs)), pres.setdefault(key, len(pres)), 0)
            continue
        body = text.lower().strip()
        start = text[0].isspace() or not text[0].isalnum()
        out[i] = (sufs.setdefault(body[-3:], len(sufs)), pres.setdefault(body[:3], len(pres)), float(start))
    return out


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--frac", type=float, default=1.0, help="fracción de los pasos (pruebas); 1 = receta completa")
    ap.add_argument("--filas", type=int, default=1_900_000, help="filas leídas en la receta completa (con repeticiones)")
    ap.add_argument("--distintas", type=int, default=LIMITE_MINIGOLFO, help="filas distintas (máx. 500.000)")
    ap.add_argument("--puertas", action="store_true", help="puertas de la mezcla con la confianza de cada rama")
    ap.add_argument("--ssmax", action="store_true", help="Scalable-Softmax centrado en la atención")
    ap.add_argument("--ademamix", type=float, default=0.0, help="alfa de AdEMAMix (0 = AdamW, como R7)")
    ap.add_argument("--ademamix-denso", action="store_true", help="AdEMAMix solo en embeddings y matrices densas")
    ap.add_argument("--canon-utf8", action="store_true", help="tabla canónica sobre el texto UTF-8 real")
    ap.add_argument("--wd-lex", type=float, default=0.0, help="weight decay de las tablas léxicas")
    ap.add_argument("--ngram-aprendido", action="store_true", help="pesos por longitud de la rama n-grama aprendidos")
    ap.add_argument("--ngram-extra", type=int, nargs="*", default=[], help="ramas n-grama extra de k+ tokens (p. ej. 3)")
    ap.add_argument("--router-lengua", type=float, default=0.0, help="TAU del balanceo del MoE por lengua (0 = no)")
    ap.add_argument("--mosaico", action="store_true", help="Memory Mosaics: la última cabeza KV usa la clave del token anterior")
    ap.add_argument("--lex-dropout", type=float, default=0.0, help="prob. de apagar cada tabla léxica por token al entrenar (picaro-v3)")
    ap.add_argument("--latente", type=int, default=0, help="dimensión latente de los expertos (LatentMoE; 0 = no)")
    ap.add_argument("--normuon", action="store_true", help="NorMuon en lugar de Muon")
    ap.add_argument("--lote", type=int, default=96, help="filas por paso")
    ap.add_argument("--micro", type=int, default=8, help="filas por pasada")
    # Forma
    ap.add_argument("--d", type=int, default=320)
    ap.add_argument("--capas", type=int, default=14)
    ap.add_argument("--attn", type=int, default=256, help="dimensión de las consultas (cabezas de 64)")
    ap.add_argument("--kv", type=int, default=2, help="cabezas de clave/valor")
    ap.add_argument("--expertos", type=int, default=32, help="0 = FFN denso de --mlp")
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--experto", type=int, default=0, help="ancho de cada experto (0 = el que llena el presupuesto)")
    ap.add_argument("--compartido", type=int, default=448, help="ancho del experto compartido (0 = sin él)")
    ap.add_argument("--mlp", type=int, default=1280, help="FFN denso si --expertos 0")
    # Memoria léxica, copia y salida
    ap.add_argument("--lex-tablas", type=int, default=6, help=f"tablas hash, en orden {LEX_KINDS}")
    ap.add_argument("--lex-filas", type=int, default=262144, help="filas por tabla (se usan primos por debajo)")
    ap.add_argument("--lex-dim", type=int, default=48)
    ap.add_argument("--ple", type=int, default=32)
    ap.add_argument("--sin-canon", action="store_true")
    ap.add_argument("--puntero", type=int, default=64)
    ap.add_argument("--copia-cabezas", type=int, default=1)
    ap.add_argument("--copia-null", action="store_true")
    ap.add_argument("--sin-ngram", action="store_true")
    ap.add_argument("--conv", type=int, default=4)
    ap.add_argument("--sin-vres", action="store_true")
    ap.add_argument("--sin-unet", action="store_true")
    ap.add_argument("--sin-lag2", action="store_true")
    ap.add_argument("--act", choices=("relu2", "xielu"), default="xielu")
    ap.add_argument("--z-loss", type=float, default=1e-4)
    ap.add_argument("--sin-calib", action="store_true")
    ap.add_argument("--ve", type=int, default=2, help="tablas de value embeddings (primeras y últimas capas)")
    ap.add_argument("--sin-backout", action="store_true")
    ap.add_argument("--softcap", type=float, default=0.0, help="tope asimétrico de los logits (0 = sin él; 23)")
    # Optimización
    ap.add_argument("--lr", type=float, default=0.015, help="lr de Muon")
    ap.add_argument("--lr-emb", type=float, default=0.007)
    ap.add_argument("--lr-cabeza", type=float, default=0.0014)
    ap.add_argument("--lr-lex", type=float, default=0.006)
    ap.add_argument("--lr-escalas", type=float, default=0.008)
    ap.add_argument("--wd-muon", type=float, default=0.02)
    ap.add_argument("--ns", type=int, default=5, help="iteraciones de Newton-Schulz en el tronco")
    ap.add_argument("--ns-expertos", type=int, default=3)
    ap.add_argument("--bajada", choices=("lineal", "sqrt"), default="sqrt")
    ap.add_argument("--cooldown", type=float, default=0.4)
    ap.add_argument("--floor", type=float, default=0.01)
    ap.add_argument("--ema", type=float, default=0.0025)
    ap.add_argument("--moe-aux", type=float, default=0.005, help="peso de la pérdida Switch")
    ap.add_argument("--moe-gamma", type=float, default=0.005, help="paso del sesgo de balanceo (0 = sin él)")
    ap.add_argument("--moe-congelar", type=float, default=0.9, help="fracción a partir de la cual el sesgo se fija")
    ap.add_argument("--val-filas", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--sin-compilar", action="store_true")
    ap.add_argument("--reanudar", action="store_true")
    ap.add_argument("--solo-presupuesto", action="store_true")
    a = ap.parse_args(argv)
    assert a.filas + a.val_filas <= FILAS_DATASET, "la validación propia se solaparía con el entrenamiento"
    assert 0 < a.distintas <= LIMITE_MINIGOLFO, "Minigolfo: como máximo 500.000 filas distintas"
    if a.expertos and a.experto == 0:
        a.experto = auto_hidden(a)
    return a


def main():
    a = parse_args()
    if a.solo_presupuesto:
        info = plan_budget(a, a.experto)
        print(json.dumps({"experto": a.experto, "lex": lex_sizes(a), **info}, indent=1))
        print(f"6ND activos {info['flops_6nd']:.4e}  contado {info['flops']:.4e}  "
              f"{'cabe' if fits(info) <= PRESUPUESTO else 'NO CABE'}")
        return
    out = ROOT / "resultados" / a.nombre
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.semilla)
    torch.set_float32_matmul_precision("high")
    cfg = make_config(a, a.experto)
    net = R8LM(cfg).cuda().train()
    if cfg.canon:
        net.canon_table.copy_(torch.tensor(canon_table(cfg.vocab_size, a.canon_utf8), dtype=torch.float32))
    if hasattr(net, "affix_table"):
        net.affix_table.copy_(torch.from_numpy(affix_table(cfg.vocab_size)))

    full = a.filas // a.lote
    total = max(1, int(full * a.frac))
    tokens_total = total * a.lote * CTX
    leidas = total * a.lote
    unicas = min(leidas, a.distintas)
    rows, lang, _ = load_train(unicas)
    assert len(rows) == unicas <= LIMITE_MINIGOLFO and leidas <= a.filas
    rows, lang = rows[np.arange(leidas) % unicas], lang[np.arange(leidas) % unicas]  # épocas en el mismo orden
    datos = {"filas_leidas": leidas, "filas_distintas": unicas, "filas_repetidas": leidas - unicas,
             "epocas": round(leidas / unicas, 4)}
    print(json.dumps({"datos": datos}), flush=True)
    opt = Optim(net, a, total)
    info = budget(net, a, full * a.lote * CTX, full, cfg)
    if fits(info) > PRESUPUESTO:
        raise SystemExit(f"fuera del presupuesto: {info}")

    table = bytes_per_token_table()
    bpt = [table[rows[:20000][lang[:20000] == i, 1:]].sum() / max((lang[:20000] == i).sum() * CTX, 1)
           for i in range(4)]
    val = load_val_long(a.val_filas, 4)
    receta = {"args": vars(a), "config": cfg.to_dict(), **info, "pasos": total, "tokens_ejecutados": tokens_total,
              "contexto": CTX, "filas": total * a.lote, "datos": datos, "semilla": a.semilla, "revision": REVISION,
              "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "bytes_por_token": [round(float(x), 3) for x in bpt],
              "codigo": {f.name: digest(f) for f in (HERE / "train_r8.py", HERE / "modeling_r8.py", HERE.parent / "data.py")}}
    print(json.dumps(receta), flush=True)
    (out / "receta.json").write_text(json.dumps(receta, indent=1) + "\n")

    from torch.nn.attention.flex_attention import create_block_mask

    def make_mask(x):
        doc = doc_ids(x, EOS)
        return create_block_mask(lambda b, h, q, kv: (q >= kv) & (doc[b, q] == doc[b, kv]),
                                 x.size(0), None, x.size(1), x.size(1), device=x.device)

    obj = net.objective if a.sin_compilar else torch.compile(net.objective)
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()} if a.ema else None
    params = list(net.state_dict().values())
    moes = [l.moe for l in net.layers if hasattr(l, "moe")]

    def evaluate_ema():
        """Crea el modelo de evaluación solo en cada corte (ahorra memoria) con la media móvil de los pesos."""
        evalnet = R8LM(cfg).cuda().eval()
        evalnet.load_state_dict(ema if ema is not None else net.state_dict())
        return evalnet, evaluate(lambda x: evalnet(x).logits, val, table, CTX, micro_tokens=8000)

    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>",
                                  clean_up_tokenization_spaces=False)

    cuts = {total * p // 100: p for p in CORTES}
    first, elapsed = 0, 0.0
    if a.reanudar:
        st = torch.load(out / "resume.pt", map_location="cuda", weights_only=False)
        same = lambda d: {k: v for k, v in d.items() if k not in ("reanudar", "sin_compilar", "micro")}
        assert same(st["args"]) == same(vars(a)), "los argumentos no coinciden con los del entrenamiento que se reanuda"
        net.load_state_dict(st["modelo"])
        if ema is not None:
            ema = st["ema"]
        opt.load_state_dict(st["opt"])
        first, elapsed = st["paso"], st["segundos"]
        print(f"reanudando desde el paso {first} de {total}", flush=True)
    log = open(out / "log.jsonl", "a" if a.reanudar else "w")
    t0 = time.time() - elapsed
    mark, window, nwin = time.time(), torch.zeros((), device="cuda"), 0
    auxwin = torch.zeros((), device="cuda")
    freeze = int(total * a.moe_congelar)
    if a.router_lengua:  # (w_examen / cuota)^TAU, con media 1 sobre los tokens de entrenamiento
        mult = (WEIGHTS / SHARE) ** a.router_lengua
        mult = torch.tensor(mult / (SHARE * mult).sum(), dtype=torch.float32)
    for i in range(first, total):
        step = i + 1
        batch = torch.from_numpy(rows[i * a.lote : step * a.lote].astype(np.int64))
        loads = None
        rw = mult[torch.from_numpy(lang[i * a.lote : step * a.lote].astype(np.int64))] if a.router_lengua else None
        for ci, chunk in enumerate(batch.split(a.micro)):
            chunk = chunk.cuda(non_blocking=True)
            x, y = chunk[:, :-1], chunk[:, 1:]
            tokw = rw[ci * a.micro : (ci + 1) * a.micro].cuda()[:, None].expand(x.shape) if rw is not None else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                per_tok, zl, aux, load = obj(x, y, make_mask(x), tokw)
            row = per_tok.mean(1)
            share = chunk.size(0) / a.lote
            loss = row.sum() / a.lote
            if zl is not None:
                loss = loss + cfg.z_loss * zl.sum() / a.lote
            if aux is not None:
                loss = loss + a.moe_aux * aux * share
                auxwin += aux.detach() * share
                loads = load if loads is None else loads + load
            loss.backward()
            window += row.sum().detach() / a.lote
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        lr = opt.step(i)
        net.zero_grad(set_to_none=True)
        if loads is not None and a.moe_gamma and i < freeze:  # sesgo sin pérdida (DeepSeek-V3)
            with torch.no_grad():
                for m, l in zip(moes, loads):
                    m.router_bias += a.moe_gamma * torch.sign(l.mean() - l)
        if ema is not None:
            torch._foreach_lerp_(list(ema.values()), params, max(1 / step, a.ema))
        nwin += 1
        if step % 25 == 0 or step in cuts or step <= 3:
            mean = window.item() / nwin
            if not math.isfinite(mean):
                raise RuntimeError(f"pérdida no finita en el paso {step}")
            line = {"paso": step, "tokens": step * a.lote * CTX, "perdida": round(mean, 4), "grad": round(grad.item(), 3),
                    "lr": round(lr, 5), "aux": round(auxwin.item() / nwin, 4),
                    "tokens_por_s": round(nwin * a.lote * CTX / (time.time() - mark))}
            if loads is not None:
                frac = loads / loads.sum(-1, keepdim=True)
                line["carga_max"] = round(frac.max().item() * a.expertos, 2)  # 1 = equilibrio perfecto
            if step in cuts:
                name = f"ck_{cuts[step]:03d}"
                evalnet, res = evaluate_ema()
                line.update(res)
                line["corte"] = name
                tmp = out / (name + ".tmp")
                evalnet.save_pretrained(tmp)
                tok.save_pretrained(tmp)
                shutil.copy(TOKENIZER, tmp / "tokenizer.json")  # el oficial, byte a byte
                if (out / name).exists():
                    shutil.rmtree(out / name)
                tmp.rename(out / name)
                del evalnet
                torch.cuda.empty_cache()
                torch.save({"args": vars(a), "paso": step, "segundos": time.time() - t0, "modelo": net.state_dict(),
                            "ema": ema, "opt": opt.state_dict()}, out / "resume.tmp")
                (out / "resume.tmp").replace(out / "resume.pt")
            line["segundos"] = round(time.time() - t0)
            print(json.dumps(line), file=log, flush=True)
            print(line, flush=True)
            window, nwin, mark = torch.zeros((), device="cuda"), 0, time.time()
            auxwin = torch.zeros((), device="cuda")
    secs = time.time() - t0
    resumen = {**receta, **line, "segundos": round(secs), "horas_gpu": round(secs / 3600, 3),
               "tokens_por_s": round(tokens_total / secs),
               "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (out / "resumen.json").write_text(json.dumps(resumen, indent=1) + "\n")
    print(resumen, flush=True)


if __name__ == "__main__":
    main()
