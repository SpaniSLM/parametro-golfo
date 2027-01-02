#!/usr/bin/env python3
"""Entrena R7: mezcla de expertos estrecha sobre el prefijo largo del dataset (hasta 1,9 M filas), en orden y una
sola vez, con contexto 1.000 y 3e17 FLOPs.

  python golfo/r7/train_r7.py --nombre r7_s101                      # receta completa
  python golfo/r7/train_r7.py --nombre prueba --frac 0.03 --micro 8  # ablación corta (3 % de los pasos)

Las reglas (README del repo oficial) limitan el cómputo; cada ejecución consume el prefijo del dataset que
corresponda a su presupuesto (issue #17 abierto). Por defecto 1.900.000 filas; la validación propia usa las últimas
filas del shard 3, que nunca se entrenan (se comprueba).

Optimizador: Muon (Newton-Schulz 5 en el tronco, 3 en los expertos, contados) para las matrices de los bloques y
AdamW para el resto. Balanceo del MoE: sesgo sin pérdida (gamma, congelado al final) más pérdida Switch pequeña.
Plan 1-sqrt WSD. Media móvil de los pesos (es lo que se guarda).

Guarda en resultados/NOMBRE/ los cortes ck_010 … ck_100 (carpetas de transformers con la media móvil, el
tokenizador oficial y modeling_r7.py), resume.pt en cada corte, log.jsonl y resumen.json.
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
from data import CTX, EOS, REVISION, ROOT, TOKENIZER, bytes_per_token_table, evaluate, load_train, load_val_long  # noqa: E402
from modeling_r7 import LEX_KINDS, R7Config, R7LM, doc_ids, prime_below  # noqa: E402

PRESUPUESTO = 3 * 10**17
OBJETIVO_AUTO = 2.99e17
FILAS_DATASET = 2_000_000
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
                lr, wd = a.lr_emb, 0.1
            elif name.startswith("lex."):
                lr, wd = a.lr_lex, 0.0
            elif p.ndim == 2 and ".conv_" not in name:
                lr, wd = a.lr_cabeza, 0.1
            else:
                lr, wd = a.lr_escalas, 0.0
            adam.setdefault((lr, wd), []).append(p)
        self.adam = torch.optim.AdamW([dict(params=g, peak=lr, weight_decay=wd) for (lr, wd), g in adam.items()],
                                      betas=(0.9, 0.96 ** (a.lote / 100)), fused=True)
        self.n_muon = sum(p.numel() for ps in self.groups.values() for p in ps)
        self.n_adam = sum(p.numel() for g in adam.values() for p in g)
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
        for g in self.adam.param_groups:
            g["lr"] = g["peak"] * s
        self.adam.step()
        beta, lr = min(0.95, 0.85 + 0.1 * i / self.ramp), self.a.lr * s
        for buf, ((m, n, role), ps) in zip(self.buffers, self.groups.items(), strict=True):
            grad = torch.cat([p.grad.reshape(-1, m, n) for p in ps])
            buf.lerp_(grad, 1 - beta)
            grad.lerp_(buf, beta)  # Nesterov
            update = self.ortho(grad, self.a.ns_expertos if role == "expertos" else self.a.ns)
            sizes = [p.numel() // (m * n) for p in ps]
            ups = [u.view_as(p) for u, p in zip(update.split(sizes), ps)]
            torch._foreach_mul_(ps, 1 - self.a.wd_muon * lr)
            torch._foreach_add_(ps, ups, alpha=-lr * max(1.0, (m / n) ** 0.5))
        return lr

    def state_dict(self):
        return {"adam": self.adam.state_dict(), "muon": self.buffers}

    def load_state_dict(self, st):
        self.adam.load_state_dict(st["adam"])
        for dst, src in zip(self.buffers, st["muon"], strict=True):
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
    experts_act = L * c.moe_topk * 2 * d * c.moe_hidden if c.moe_experts else 0
    active = n - look - experts_all + experts_act
    groups = muon_groups(net)
    n_muon = sum(p.numel() for ps in groups.values() for p in ps)
    ffn_act = (c.moe_shared + c.moe_topk * c.moe_hidden) if c.moe_experts else c.intermediate_size
    attn = (CTX + 1) * c.attn_dim * L + CTX * c.pointer * c.copy_heads
    parts = {"modelo": 6 * active * tokens, "atencion": 6 * attn * tokens,
             "ngram": (24 * CTX * tokens) if c.ngram else 0,
             "activacion": (30 * ffn_act * L * tokens) if c.act == "xielu" else 0,
             "calibracion": (18 * c.vocab_size * tokens) if c.logit_calib else 0,
             "softcap": (12 * c.vocab_size * tokens) if c.softcap else 0,
             "reparto_moe": ((8 * c.moe_topk * d + 10 * c.moe_experts) * L * tokens) if c.moe_experts else 0,
             "optimizador": muon_flops(groups, a) * steps,
             "optimizador_elementos": (12 * (n - n_muon) + 10 * n_muon) * steps,
             "ema": 3 * n * steps,
             "indices": (16 * (1 + len(c.lex_sizes) + c.value_embeds) + 40 * len(c.lex_sizes)) * tokens}
    return {"parametros": n, "activos": active, "indexados": look, "tokens": tokens,
            "flops_6nd": 6 * active * tokens, "flops": sum(parts.values()), "desglose": parts}


def lex_sizes(a):
    return [prime_below(a.lex_filas, i) for i in range(a.lex_tablas)]


def make_config(a, moe_hidden):
    return R7Config(hidden_size=a.d, num_hidden_layers=a.capas, attn_dim=a.attn, num_key_value_heads=a.kv,
                    intermediate_size=a.mlp, moe_experts=a.expertos, moe_topk=a.topk, moe_hidden=moe_hidden,
                    moe_shared=a.compartido, pointer=a.puntero, copy_heads=a.copia_cabezas, copy_null=a.copia_null,
                    lex_sizes=lex_sizes(a), lex_dim=a.lex_dim, ple=a.ple, canon=not a.sin_canon,
                    ngram=not a.sin_ngram, conv=a.conv, value_residual=not a.sin_vres, unet=not a.sin_unet,
                    lag2=not a.sin_lag2, act=a.act, z_loss=a.z_loss, logit_calib=not a.sin_calib,
                    value_embeds=a.ve, backout=not a.sin_backout, softcap=a.softcap, max_position_embeddings=CTX)


def plan_budget(a, moe_hidden):
    cfg = make_config(a, moe_hidden)
    with torch.device("meta"):
        net = R7LM(cfg)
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


def canon_table(vocab_size=16384):
    """Id canónico de cada token: agrupa variantes de mayúsculas, NFKC y espacio/salto inicial (como #98)."""
    import unicodedata
    vocab = json.loads(Path(TOKENIZER).read_text(encoding="utf-8"))["model"]["vocab"]
    id_to_tok = {i: t for t, i in vocab.items()}
    table, seen = list(range(vocab_size)), {}
    for i in range(2, vocab_size):
        raw = id_to_tok.get(i, "")
        key = unicodedata.normalize("NFKC", raw.replace("Ġ", " ").replace("Ċ", "\n")).strip().lower() or f"\0{raw}"
        table[i] = seen.setdefault(key, len(seen) + 2)
    return table


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--frac", type=float, default=1.0, help="fracción de los pasos (pruebas); 1 = receta completa")
    ap.add_argument("--filas", type=int, default=1_900_000, help="filas del prefijo en la receta completa")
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
    net = R7LM(cfg).cuda().train()
    if cfg.canon:
        net.canon_table.copy_(torch.tensor(canon_table(cfg.vocab_size), dtype=torch.float32))

    full = a.filas // a.lote
    total = max(1, int(full * a.frac))
    tokens_total = total * a.lote * CTX
    rows, lang, _ = load_train(total * a.lote)
    assert len(rows) == total * a.lote <= a.filas
    opt = Optim(net, a, total)
    info = budget(net, a, full * a.lote * CTX, full, cfg)
    if fits(info) > PRESUPUESTO:
        raise SystemExit(f"fuera del presupuesto: {info}")

    table = bytes_per_token_table()
    bpt = [table[rows[:20000][lang[:20000] == i, 1:]].sum() / max((lang[:20000] == i).sum() * CTX, 1)
           for i in range(4)]
    val = load_val_long(a.val_filas, 4)
    receta = {"args": vars(a), "config": cfg.to_dict(), **info, "pasos": total, "tokens_ejecutados": tokens_total,
              "contexto": CTX, "filas": total * a.lote, "semilla": a.semilla, "revision": REVISION,
              "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "bytes_por_token": [round(float(x), 3) for x in bpt],
              "codigo": {f.name: digest(f) for f in (HERE / "train_r7.py", HERE / "modeling_r7.py", HERE.parent / "data.py")}}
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
        evalnet = R7LM(cfg).cuda().eval()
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
    for i in range(first, total):
        step = i + 1
        batch = torch.from_numpy(rows[i * a.lote : step * a.lote].astype(np.int64))
        loads = None
        for chunk in batch.split(a.micro):
            chunk = chunk.cuda(non_blocking=True)
            x, y = chunk[:, :-1], chunk[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                per_tok, zl, aux, load = obj(x, y, make_mask(x))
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
