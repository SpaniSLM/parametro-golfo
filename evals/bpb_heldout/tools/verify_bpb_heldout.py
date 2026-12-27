#!/usr/bin/env python3
"""Comprueba que el held-out BPB v1.1 no ha cambiado: sha256 de cada fichero y de cada
documento, numero de documentos y bytes por lengua, todo contra data/manifest.json.
Solo usa la biblioteca estandar. No modifica nada.

Uso:  python tools/verify_bpb_heldout.py
"""
import hashlib, json, sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
LANGS = ["es", "ca", "gl", "eu"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    man = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    ok = man.get("version") == "v1.1-2026-12-27"
    print("version", man.get("version"))
    tot_docs = tot_bytes = 0
    for lang in LANGS:
        lv = man["languages"][lang]
        raw = (DATA / lv["file"]).read_bytes()
        docs = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
        checks = {
            "sha256_fichero": sha(raw) == lv["file_sha256"],
            "sha256_documentos": [sha(d["text"].encode("utf-8")) for d in docs] == lv["doc_sha256"]
                                 and all(d["sha256"] == sha(d["text"].encode("utf-8")) for d in docs),
            "n_docs": len(docs) == lv["n_docs"],
            "bytes": sum(len(d["text"].encode("utf-8")) for d in docs) == lv["bytes"],
            "lengua": all(d["lang"] == lang for d in docs),
            "ids_unicos": len({d["id"] for d in docs}) == len(docs),
        }
        tot_docs += len(docs)
        tot_bytes += lv["bytes"]
        ok = ok and all(checks.values())
        print(f"{lang}: {len(docs)} docs, {lv['bytes']} bytes, " + ", ".join(f"{k}={'ok' if v else 'FALLO'}" for k, v in checks.items()))
    totals_ok = tot_docs == man["totals"]["n_docs"] and tot_bytes == man["totals"]["bytes"]
    ok = ok and totals_ok
    print(f"total: {tot_docs} docs, {tot_bytes} bytes, totales={'ok' if totals_ok else 'FALLO'}")
    print("RESULTADO:", "ok" if ok else "FALLO")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
