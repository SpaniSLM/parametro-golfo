#!/usr/bin/env python3
"""Comprobacion de contaminacion del held-out BPB por 13-gramas.

Para cada documento del held-out calcula la fraccion de sus 13-gramas de palabras distintos
(NFC, casefold, \\w+) que aparecen en un corpus de entrenamiento. Marca los documentos con
fraccion > 0.01. No elimina nada. Memoria acotada: lee el corpus por lotes y solo guarda los
13-gramas del held-out.

Es la misma comprobacion que se hizo sobre v1 contra un corpus de entrenamiento en espanol
que tengo en local (informe en data/contaminacion_corpus_local_v1.json), y sirve para
repetirla contra el corpus del minigolfo cuando este cerrado.

Corpus admitido, por lengua:
  --corpus DIR --layout reserva   DIR/{wiki,web}-{lang}-train/parte-*.parquet (columna "text")
  --corpus DIR --layout plano     DIR/{lang}/ con ficheros .parquet, .jsonl, .jsonl.gz, .txt o .txt.gz
                                  (tambien DIR/{lang}-*.parquet|jsonl|txt directamente en DIR)
En los .jsonl se usa el campo "text" (o "content").

Nota: los 13-gramas se guardan como hash de 64 bits de blake2b; una colision es practicamente imposible
a esta escala, pero en teoria podria contar un 13-grama como visto sin serlo.

Uso:  python tools/check_bpb_contamination.py --corpus RUTA [--layout plano] [--heldout data] [--out informe.json]
"""
import argparse, gzip, hashlib, json, re, time, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANGS = ["es", "ca", "gl", "eu"]
N = 13
THR = 0.01
TOK = re.compile(r"\w+", re.UNICODE)


def h64(words) -> int:
    return int.from_bytes(hashlib.blake2b(" ".join(words).encode("utf-8"), digest_size=8).digest(), "little")


def doc_grams(text):
    w = TOK.findall(unicodedata.normalize("NFC", text).casefold())
    return {h64(w[i:i + N]) for i in range(len(w) - N + 1)}


def iter_texts(fp: Path):
    name = fp.name.lower()
    if name.endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
            yield from batch.column(0).to_pylist()
        return
    opener = gzip.open if name.endswith(".gz") else open
    with opener(fp, "rt", encoding="utf-8") as f:
        if ".jsonl" in name:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    yield d.get("text") or d.get("content")
        else:
            # texto plano: un documento por linea
            for line in f:
                yield line


def scan(files, index, seen):
    ndocs = 0
    for fp in files:
        for text in iter_texts(fp):
            if not text:
                continue
            ndocs += 1
            w = TOK.findall(unicodedata.normalize("NFC", text).casefold())
            for i in range(len(w) - N + 1):
                g = h64(w[i:i + N])
                if g in index:
                    seen.add(g)
    return ndocs


def corpus_files(corpus: Path, layout: str, lang: str):
    if layout == "reserva":
        return {src: sorted((corpus / f"{src}-{lang}-train").glob("parte-*.parquet")) for src in ("wiki", "web")}
    exts = (".parquet", ".jsonl", ".jsonl.gz", ".txt", ".txt.gz")
    files = []
    sub = corpus / lang
    if sub.is_dir():
        files += [p for p in sub.rglob("*") if p.is_file() and p.name.lower().endswith(exts)]
    files += [p for p in corpus.glob(f"{lang}-*") if p.is_file() and p.name.lower().endswith(exts)]
    files += [p for p in corpus.glob(f"{lang}.*") if p.is_file() and p.name.lower().endswith(exts)]
    return {"corpus": sorted(set(files))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="carpeta del corpus de entrenamiento")
    ap.add_argument("--layout", choices=["plano", "reserva"], default="plano")
    ap.add_argument("--heldout", default=str(ROOT / "data"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    corpus = Path(args.corpus)
    held = Path(args.heldout)
    out = Path(args.out) if args.out else held / "contamination_check.json"

    result = {
        "heldout": held.name,
        "corpus": corpus.name,
        "layout": args.layout,
        "method": f"fraccion de {N}-gramas de palabras distintos del documento presentes en el corpus",
        "threshold": THR,
        "note": "Comprobacion orientativa; hay que repetirla contra el corpus del minigolfo cuando este cerrado.",
        "languages": {},
    }
    for lang in LANGS:
        t0 = time.time()
        docs = [json.loads(l) for l in (held / f"bpb_{lang}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        dg = [doc_grams(d["text"]) for d in docs]
        index = set().union(*dg)
        per_source = {}
        seen_by_source = {}
        for src, files in corpus_files(corpus, args.layout, lang).items():
            seen = set()
            nd = scan(files, index, seen) if files else 0
            seen_by_source[src] = seen
            per_source[src] = {"files": len(files), "corpus_docs": nd}
        if not any(v["files"] for v in per_source.values()):
            print(f"AVISO {lang}: no encuentro ficheros del corpus para esta lengua", flush=True)
        both = set().union(*seen_by_source.values()) if seen_by_source else set()
        rows = []
        for d, g in zip(docs, dg):
            r = {"id": d["id"], "source_set": d.get("source_set"), "title": d.get("title"), "n_13grams": len(g)}
            for src in seen_by_source:
                r[f"overlap_{src}"] = round(len(g & seen_by_source[src]) / len(g), 4) if g else 0.0
            r["overlap_any"] = round(len(g & both) / len(g), 4) if g else 0.0
            r["flagged"] = r["overlap_any"] > THR
            rows.append(r)
        flagged = [r for r in rows if r["flagged"]]
        result["languages"][lang] = {
            "corpus": per_source,
            "n_docs": len(rows),
            "n_flagged": len(flagged),
            "n_overlap_ge_10pct": sum(1 for r in rows if r["overlap_any"] >= 0.10),
            "flagged": flagged,
            "top10_overlap": sorted(rows, key=lambda r: -r["overlap_any"])[:10],
            "seconds": round(time.time() - t0, 1),
        }
        print(f"{lang}: {len(rows)} docs, marcados {len(flagged)}, corpus {per_source}, {time.time()-t0:.0f}s", flush=True)
        for r in flagged:
            print("   FLAG", r["source_set"], r["id"], r["overlap_any"])
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("escrito", out)


if __name__ == "__main__":
    main()
