#!/usr/bin/env python3
"""Entrena R5 con las 500.000 primeras filas del minigolfo, una vez y en orden, con contexto 1.000.

  python golfo/r5/train_r5.py --nombre r5_s101                  # receta completa (20.000 pasos de 25 filas)
  python golfo/r5/train_r5.py --nombre prueba --frac 0.01       # prueba corta: mismo plan comprimido

Guarda en resultados/NOMBRE/ los cortes ck_010 … ck_100 (carpetas de transformers con la media móvil de los
pesos, el tokenizador oficial y modeling_r5.py), resume.pt en cada corte, log.jsonl y resumen.json.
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
from data import CTX, EOS, REVISION, ROOT, TOKENIZER, bytes_per_token_table, evaluate, lang_multipliers, load_train, load_val_long  # noqa: E402
from modeling_r5 import R5Config, R5LM, doc_ids  # noqa: E402

PRESUPUESTO, FILAS = 3 * 10**17, 500_000
CORTES = (10, 25, 50, 75, 100)
NS = 5  # iteraciones de Newton-Schulz


class Optim:
    """Muon agrupado por forma para las matrices de los bloques; AdamW para embeddings, cabeza, copia y escalas."""

    def __init__(self, net, a, total):
        self.a, self.total = a, total
        self.groups, adam = {}, {}
        for name, p in net.named_parameters():
            if p.ndim == 2 and name.startswith("layers."):
                self.groups.setdefault(tuple(p.shape), []).append(p)
                continue
            if name == "tokens.weight":
                lr, wd = a.lr_emb, 0.1
            elif name == "pairs.weight":
                lr, wd = a.lr_pares, 0.08
            elif p.ndim == 2:
                lr, wd = a.lr_cabeza, 0.1
            else:
                lr, wd = a.lr_escalas, 0.0
            adam.setdefault((lr, wd), []).append(p)
        self.adam = torch.optim.AdamW([dict(params=g, peak=lr, weight_decay=wd) for (lr, wd), g in adam.items()],
                                      betas=(0.9, 0.96 ** (a.lote / 100)), fused=True)
        self.buffers = [ps[0].new_zeros(len(ps), *shape) for shape, ps in self.groups.items()]
        # El calentamiento y la rampa de momento se escalan con el número de pasos (20.000 en la receta).
        self.warm = max(1, round(30 * total / 20000))
        self.ramp = max(1, round(1000 * total / 20000))

    def flops_per_step(self):
        """X·Xᵀ, su cuadrado y el producto por X en cada iteración de Newton-Schulz."""
        return 2 * NS * sum(len(g) * min(m, n) ** 2 * (2 * max(m, n) + min(m, n)) for (m, n), g in self.groups.items())

    def scale(self, i):
        a = self.a
        decay = a.floor + (1 - a.floor) * (1 - i / max(self.total - 1, 1)) / a.cooldown
        return min((i + 1) / self.warm, 1.0, decay)

    @torch.no_grad()
    def step(self, i):
        s = self.scale(i)
        for g in self.adam.param_groups:
            g["lr"] = g["peak"] * s
        self.adam.step()
        beta, lr = min(0.95, 0.85 + 0.1 * i / self.ramp), self.a.lr * s
        for buf, ((m, n), ps) in zip(self.buffers, self.groups.items(), strict=True):
            grad = torch.stack([p.grad for p in ps])
            buf.lerp_(grad, 1 - beta)
            grad.lerp_(buf, beta)  # Nesterov
            x = (grad / (grad.norm(dim=(-2, -1), keepdim=True) + 1e-7)).bfloat16()
            if m > n:
                x = x.mT
            for _ in range(NS):
                aa = x @ x.mT
                b = torch.baddbmm(aa, aa, aa, beta=-4.775, alpha=2.0315)
                x = torch.baddbmm(x, b, x, beta=3.4445)
            update = (x.mT if m > n else x).float()
            torch._foreach_mul_(ps, 1 - self.a.wd_muon * lr)
            torch._foreach_add_(ps, update.unbind(), alpha=-lr * max(1.0, (m / n) ** 0.5))
        return lr

    def state_dict(self):
        return {"adam": self.adam.state_dict(), "muon": self.buffers}

    def load_state_dict(self, st):
        self.adam.load_state_dict(st["adam"])
        for dst, src in zip(self.buffers, st["muon"], strict=True):
            dst.copy_(src)


def budget(net, opt, tokens, steps, c):
    """FLOPs contando operaciones (como #48 y #27) y, por separado, 6·N·D con todos los parámetros."""
    n = sum(p.numel() for p in net.parameters())
    lookup = net.tokens.weight.numel() + (net.pairs.weight.numel() if c.pairs else 0)
    attn = (CTX + 1) * c.hidden_size * c.num_hidden_layers + CTX * c.pointer  # QK y AV causales + QK de copia
    parts = {"modelo": 6 * (n - lookup) * tokens, "atencion": 6 * attn * tokens,
             "muon": opt.flops_per_step() * steps, "ema": 3 * n * steps, "indices": 16 * tokens}
    return {"parametros": n, "activos": n, "tokens": tokens, "flops_6nd": 6 * n * tokens,
            "flops": sum(parts.values()), "desglose": parts}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--frac", type=float, default=1.0, help="fracción de los pasos (pruebas); 1 = receta completa")
    ap.add_argument("--lote", type=int, default=25, help="filas por paso")
    ap.add_argument("--micro", type=int, default=25, help="filas por pasada")
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--capas", type=int, default=12)
    ap.add_argument("--mlp", type=int, default=2176)
    ap.add_argument("--pares", type=int, default=65536, help="filas de la tabla de pares (0 = sin pares)")
    ap.add_argument("--puntero", type=int, default=64, help="dimensión de la copia (0 = sin copia)")
    ap.add_argument("--sin-doc-mask", action="store_true", help="el tronco atiende a documentos anteriores")
    ap.add_argument("--sin-xsa", action="store_true")
    ap.add_argument("--sin-puerta", action="store_true")
    ap.add_argument("--tau", type=float, default=0.0, help="pesos por lengua: 0 = sin ponderar (receta)")
    ap.add_argument("--lr", type=float, default=0.010, help="lr de Muon")
    ap.add_argument("--lr-emb", type=float, default=0.007)
    ap.add_argument("--lr-cabeza", type=float, default=0.0014)
    ap.add_argument("--lr-pares", type=float, default=0.006)
    ap.add_argument("--lr-escalas", type=float, default=0.008)
    ap.add_argument("--wd-muon", type=float, default=0.02)
    ap.add_argument("--cooldown", type=float, default=0.45, help="fracción final con bajada lineal")
    ap.add_argument("--floor", type=float, default=0.03)
    ap.add_argument("--ema", type=float, default=0.005, help="peso mínimo del paso nuevo en la media (0 = sin media)")
    ap.add_argument("--val-filas", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--sin-compilar", action="store_true")
    ap.add_argument("--reanudar", action="store_true", help="seguir desde resume.pt (último corte guardado)")
    a = ap.parse_args()
    assert a.lote % a.micro == 0, "el lote debe ser múltiplo del microlote"

    out = ROOT / "resultados" / a.nombre
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.semilla)
    torch.set_float32_matmul_precision("high")
    cfg = R5Config(hidden_size=a.d, num_hidden_layers=a.capas, intermediate_size=a.mlp, pairs=a.pares,
                   pointer=a.puntero, xsa=not a.sin_xsa, gated=not a.sin_puerta, doc_mask=not a.sin_doc_mask,
                   max_position_embeddings=CTX)
    net = R5LM(cfg).cuda().train()

    full = FILAS // a.lote
    total = max(1, int(full * a.frac))
    tokens_total = total * a.lote * CTX
    rows, lang, _ = load_train(total * a.lote)
    assert len(rows) == total * a.lote <= FILAS
    opt = Optim(net, a, total)
    info = budget(net, opt, FILAS // a.lote * a.lote * CTX, full, cfg)
    if max(info["flops"], info["flops_6nd"]) > PRESUPUESTO:
        raise SystemExit(f"fuera del presupuesto: {info}")

    table = bytes_per_token_table()
    bpt = [table[rows[:20000][lang[:20000] == i, 1:]].sum() / max((lang[:20000] == i).sum() * CTX, 1)
           for i in range(4)]
    mult = lang_multipliers(bpt, a.tau) if a.tau > 0 else np.ones(4)
    mult_t = torch.tensor(mult, dtype=torch.float32, device="cuda")
    val = load_val_long(a.val_filas, 4)
    receta = {"args": vars(a), **info, "pasos": total, "tokens_ejecutados": tokens_total, "contexto": CTX,
              "filas": total * a.lote, "semilla": a.semilla, "revision": REVISION,
              "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "bytes_por_token": [round(float(x), 3) for x in bpt], "multiplicadores": [round(float(x), 3) for x in mult],
              "codigo": {f.name: digest(f) for f in (HERE / "train_r5.py", HERE / "modeling_r5.py", HERE.parent / "data.py")}}
    print(json.dumps(receta), flush=True)
    (out / "receta.json").write_text(json.dumps(receta, indent=1) + "\n")

    if cfg.doc_mask:
        from torch.nn.attention.flex_attention import create_block_mask

        def make_mask(x):
            doc = doc_ids(x, EOS)
            return create_block_mask(lambda b, h, q, kv: (q >= kv) & (doc[b, q] == doc[b, kv]),
                                     x.size(0), None, x.size(1), x.size(1), device=x.device)
    else:
        def make_mask(x):
            return None
    nll = net.token_nll if a.sin_compilar else torch.compile(net.token_nll)

    ema = {k: v.detach().clone() for k, v in net.state_dict().items()} if a.ema else None
    params = list(net.state_dict().values())
    evalnet = R5LM(cfg).cuda().eval()

    def evaluate_ema():
        evalnet.load_state_dict(ema if ema is not None else net.state_dict())
        return evaluate(lambda x: evalnet(x).logits, val, table, CTX, micro_tokens=8000)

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
    for i in range(first, total):
        step = i + 1
        batch = torch.from_numpy(rows[i * a.lote : step * a.lote].astype(np.int64))
        blang = torch.from_numpy(lang[i * a.lote : step * a.lote].astype(np.int64))
        for chunk, cl in zip(batch.split(a.micro), blang.split(a.micro)):
            chunk, cl = chunk.cuda(non_blocking=True), cl.cuda(non_blocking=True)
            x, y = chunk[:, :-1], chunk[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                per_tok = nll(x, y, make_mask(x))
            row = per_tok.mean(1)
            ((row * mult_t[cl]).sum() / a.lote).backward()
            window += row.sum().detach() / a.lote
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        lr = opt.step(i)
        net.zero_grad(set_to_none=True)
        if ema is not None:
            torch._foreach_lerp_(list(ema.values()), params, max(1 / step, a.ema))
        nwin += 1
        if step % 25 == 0 or step in cuts or step <= 3:
            mean = window.item() / nwin
            if not math.isfinite(mean):
                raise RuntimeError(f"pérdida no finita en el paso {step}")
            line = {"paso": step, "tokens": step * a.lote * CTX, "perdida": round(mean, 4), "grad": round(grad.item(), 3),
                    "lr": round(lr, 5), "tokens_por_s": round(nwin * a.lote * CTX / (time.time() - mark))}
            if step in cuts:
                name = f"ck_{cuts[step]:03d}"
                line.update(evaluate_ema())
                line["corte"] = name
                tmp = out / (name + ".tmp")
                evalnet.save_pretrained(tmp)  # ya tiene cargada la media móvil
                tok.save_pretrained(tmp)
                shutil.copy(TOKENIZER, tmp / "tokenizer.json")  # el oficial, byte a byte
                if (out / name).exists():
                    shutil.rmtree(out / name)
                tmp.rename(out / name)
                torch.save({"args": vars(a), "paso": step, "segundos": time.time() - t0, "modelo": net.state_dict(),
                            "ema": ema, "opt": opt.state_dict()}, out / "resume.tmp")
                (out / "resume.tmp").replace(out / "resume.pt")
            line["segundos"] = round(time.time() - t0)
            print(json.dumps(line), file=log, flush=True)
            print(line, flush=True)
            window, nwin, mark = torch.zeros((), device="cuda"), 0, time.time()
    secs = time.time() - t0
    resumen = {**receta, **line, "segundos": round(secs), "horas_gpu": round(secs / 3600, 3),
               "tokens_por_s": round(tokens_total / secs),
               "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (out / "resumen.json").write_text(json.dumps(resumen, indent=1) + "\n")
    print(resumen, flush=True)


if __name__ == "__main__":
    main()
