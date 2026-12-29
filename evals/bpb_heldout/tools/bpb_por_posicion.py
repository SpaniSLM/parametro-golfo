#!/usr/bin/env python3
"""BPB por posición dentro de la ventana de 1.000 tokens y por longitud de documento.

Diagnóstico de contexto largo (complemento del issue #19): replica EXACTAMENTE el ventaneo de
lm-eval 0.4.13 loglikelihood_rolling (funciones verbatim en contexto_core.py) sobre el
examen held-out v1.2, pasa cada ventana por el checkpoint y agrega los bits por:
  - posición dentro de la ventana (deciles de 100 tokens),
  - contexto efectivo (tokens de contexto con los que se predice cada token),
  - longitud del documento (<=1000, 1001-2000, 2001-4000, >4000 tokens),
  - índice de ventana (0, 1, 2, 3+),
  - lengua y source_set.

Con esto se mide si el BPB empeora al final de la ventana (donde el modelo ya ha
"gastado" contexto) y cómo varía con la longitud del documento, sin cambiar el examen
ni la métrica oficial.

Requisitos: torch + transformers (el repo fija transformers>=4.57,<5) y `tokenizers`.
El tokenizador se carga del repo (tokenizer/spanislm-16k-baseline/tokenizer.json), el
mismo que acompaña a los checkpoints; solo se usan ids para el forward.

Uso (desde la raíz del repo):
  python evals/bpb_heldout/tools/bpb_por_posicion.py --modelo resultados/mi_ck_100 --repo . \
      [--salida pos.json] [--batch-size 16] [--device cuda] [--limite-docs 20] \
      [--prefix-token-id 1] [--csv-tokens tokens.csv] [--dtype float32] [--trust-remote-code]

Notas de fidelidad:
  - max_seq_len se resuelve como lm-eval: n_positions, luego max_position_embeddings,
    luego n_ctx (en el baseline, GPTNeoXConfig.max_position_embeddings=1000).
  - prefix_token_id=1 (<eos>) por defecto, como exige la guía (issue #13).
  - Por defecto el dtype se carga del checkpoint (--dtype auto, torch_dtype="auto"), como
    lm-eval; no se fuerza bf16 en GPU. --dtype float32|bfloat16|float16 lo fija a mano.
  - --trust-remote-code carga checkpoints con arquitectura propia (auto_map en config.json),
    como lm-eval con trust_remote_code=True. Ejecuta el código Python del checkpoint:
    revísalo antes.
  - La codificación no añade tokens especiales (post_procesador null del tokenizador),
    igual que tok_encode de lm-eval con este tokenizador.
  - Los bytes de cada token se reconstruyen con la tabla ByteLevel (validado en los
    600 docs: suman exactamente los bytes UTF-8 del documento).
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contexto_core import (CTX, LANGS, LN2, PREFIX_TOKEN_ID, cargar_run,  # noqa: F401
                           resumen_ventanas, tabla_bytes_token, ventanas_doc)


def resolver_max_len(config):
    """Mismo orden que resolve_max_length de lm-eval 0.4.13."""
    cfg = getattr(config, "text_config", None) or config
    for attr in ("n_positions", "max_position_embeddings", "n_ctx"):
        v = getattr(cfg, attr, None)
        if v is not None:
            return int(v)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, help="carpeta del checkpoint HF (config.json + pesos)")
    ap.add_argument("--repo", required=True, help="raíz del repo clonado")
    ap.add_argument("--salida", default=None, help="JSON de salida")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda" if _hay_cuda() else "cpu")
    ap.add_argument("--limite-docs", type=int, default=None, help="solo los primeros N docs por lengua (pruebas)")
    ap.add_argument("--prefix-token-id", type=int, default=PREFIX_TOKEN_ID)
    ap.add_argument("--csv-tokens", default=None, help="CSV por token (lang, doc, ventana, pos, ctx_eff, bits, bytes)")
    ap.add_argument("--dtype", default="auto", choices=["auto","float32","bfloat16","float16"])
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    repo = Path(args.repo)
    tok = Tokenizer.from_file(str(repo / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"))
    byte_len = tabla_bytes_token(tok)

    print(f"cargando modelo de {args.modelo} en {args.device} ...", flush=True)
    dtype = args.dtype if args.dtype == "auto" else getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.modelo, torch_dtype=dtype, trust_remote_code=args.trust_remote_code)
    model.to(args.device).eval()
    max_len = resolver_max_len(model.config)
    print(f"max_seq_len resuelto: {max_len} (baseline: {CTX}); prefix_token_id={args.prefix_token_id}")
    if max_len != CTX:
        print(f"AVISO: max_seq_len={max_len} != {CTX}; las ventanas serán de {max_len} tokens, no comparables con el baseline")

    # agregadores: clave -> [bits, bytes, n_tokens]
    agg = defaultdict(lambda: [0.0, 0, 0])
    filas_csv = []

    def agregar(claves, bits, nbytes):
        for c in claves:
            a = agg[c]
            a[0] += bits
            a[1] += nbytes
            a[2] += 1

    def bucket_longitud(n):
        return "<=1000" if n <= 1000 else "1001-2000" if n <= 2000 else "2001-4000" if n <= 4000 else ">4000"

    total_docs = 0
    for lang in LANGS:
        path = repo / "evals" / "bpb_heldout" / "data" / f"bpb_{lang}.jsonl"
        lineas = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.limite_docs:
            lineas = lineas[: args.limite_docs]
        # preparar ventanas de todos los docs de la lengua
        pendientes = []  # (doc_meta, ventana, ids_doc, byte_lens_doc)
        for linea in lineas:
            d = json.loads(linea)
            text = d["text"]
            enc = tok.encode(text)
            ids = enc.ids
            bl = [byte_len[t] for t in ids]
            assert sum(bl) == len(text.encode("utf-8")), f"bytes por token no cuadran en {d['id']}"
            ws = ventanas_doc(ids, max_seq_len=max_len, prefix_token=args.prefix_token_id)
            pendientes.append((d, ws, ids, bl))
            total_docs += 1

        # agrupar ventanas por longitud de entrada para batchear sin padding
        por_longitud = defaultdict(list)
        for d, ws, ids, bl in pendientes:
            for wi, w in enumerate(ws):
                full = w["ctx"] + w["cont"]
                inp = full[-(max_len + 1):][:-1]
                por_longitud[len(inp)].append((d, wi, w, inp, ids, bl))

        for longitud, items in sorted(por_longitud.items()):
            for i in range(0, len(items), args.batch_size):
                batch = items[i:i + args.batch_size]
                with torch.no_grad():
                    x = torch.tensor([it[3] for it in batch], dtype=torch.long, device=args.device)
                    logits = model(x).logits.float()
                    logprobs = torch.log_softmax(logits, dim=-1)
                for bi, (d, wi, w, inp, ids, bl) in enumerate(batch):
                    full = w["ctx"] + w["cont"]
                    start = max(0, len(full) - (max_len + 1))
                    c = len(w["ctx"])
                    lp = logprobs[bi]
                    for j, tid in enumerate(w["cont"]):
                        pos = c + j - 1 - start
                        assert pos >= 0, "token truncado fuera de la ventana (no debería pasar)"
                        nll = -float(lp[pos, tid])
                        bits = nll / LN2
                        gidx = w["ini"] + j
                        nbytes = bl[gidx]
                        ctx_eff = c + j  # tokens de contexto efectivos (<= max_len)
                        pos_bucket = min(j // 100, 9)
                        ctx_bucket = min((ctx_eff - 1) // 100, 9)
                        win_bucket = str(wi) if wi < 3 else "3+"
                        base = [
                            ("lang", lang),
                            ("lang/source_set", f"{lang}/{d.get('source_set')}"),
                            ("lang/pos_ventana", f"{lang}/pos{pos_bucket * 100}-{(pos_bucket + 1) * 100 - 1}"),
                            ("lang/ctx_efectivo", f"{lang}/ctx{ctx_bucket * 100 + 1}-{(ctx_bucket + 1) * 100}"),
                            ("lang/longitud_doc", f"{lang}/{bucket_longitud(len(ids))}"),
                            ("lang/ventana", f"{lang}/win{win_bucket}"),
                            ("lang/source_set/pos", f"{lang}/{d.get('source_set')}/pos{pos_bucket * 100}"),
                            ("total", "total"),
                        ]
                        agregar(base, bits, nbytes)
                        if args.csv_tokens:
                            filas_csv.append((lang, d["id"], wi, j, ctx_eff, len(ids), d.get("source_set"), bits, nbytes))
        print(f"  {lang}: {len(lineas)} docs procesados", flush=True)

    # --- salida ---
    def tabla(prefijo):
        out = {}
        for k, (bits, nbytes, n) in sorted(agg.items()):
            if k[0] == prefijo or (prefijo == "total" and k[0] == "total"):
                out[k[1]] = {"bits": bits, "bytes": nbytes, "n_tokens": n, "bpb": bits / nbytes if nbytes else None}
        return out

    resultado = {
        "modelo": args.modelo, "max_seq_len": max_len, "prefix_token_id": args.prefix_token_id,
        "docs_procesados": total_docs,
        "por_lengua": {l: tabla("lang").get(l) for l in LANGS},
        "por_lengua_source": {k: v for k, v in tabla("lang/source_set").items()},
        "por_posicion_ventana": {k: v for k, v in tabla("lang/pos_ventana").items()},
        "por_contexto_efectivo": {k: v for k, v in tabla("lang/ctx_efectivo").items()},
        "por_longitud_doc": {k: v for k, v in tabla("lang/longitud_doc").items()},
        "por_ventana": {k: v for k, v in tabla("lang/ventana").items()},
        "por_source_pos": {k: v for k, v in tabla("lang/source_set/pos").items()},
        "total": tabla("total").get("total"),
    }

    print("\n== BPB por posición dentro de la ventana (deciles) ==")
    print(f"{'grupo':28} {'bits':>12} {'bytes':>10} {'tokens':>8} {'BPB':>8}")
    for k, v in resultado["por_posicion_ventana"].items():
        print(f"{k:28} {v['bits']:12.1f} {v['bytes']:10} {v['n_tokens']:8} {v['bpb']:8.4f}")
    print("\n== BPB por longitud de documento ==")
    for k, v in resultado["por_longitud_doc"].items():
        print(f"{k:28} {v['bits']:12.1f} {v['bytes']:10} {v['n_tokens']:8} {v['bpb']:8.4f}")
    print("\n== BPB por lengua ==")
    for k, v in resultado["por_lengua"].items():
        if v:
            print(f"{k:28} {v['bits']:12.1f} {v['bytes']:10} {v['n_tokens']:8} {v['bpb']:8.4f}")
    t = resultado["total"]
    if t:
        print(f"\ntotal: {t['n_tokens']} tokens, {t['bytes']} bytes, BPB={t['bpb']:.4f}")

    if args.salida:
        Path(args.salida).parent.mkdir(parents=True, exist_ok=True)
        Path(args.salida).write_text(json.dumps(resultado, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"JSON guardado en {args.salida}")
    if args.csv_tokens:
        import csv
        with open(args.csv_tokens, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["lang", "doc_id", "ventana", "pos_en_ventana", "ctx_efectivo", "tokens_doc", "source_set", "bits", "bytes"])
            w.writerows(filas_csv)
        print(f"CSV por token guardado en {args.csv_tokens} ({len(filas_csv)} filas)")


def _hay_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
