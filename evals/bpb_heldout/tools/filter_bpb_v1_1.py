#!/usr/bin/env python3
"""Genera el held-out BPB v1.1-2026-12-27 a partir de v1 quitando los documentos
con overlap_any >= 0.10 frente a un corpus de entrenamiento en espanol que tengo en local.
Solo se modifica el examen; el corpus de entrenamiento no se toca.

Entradas (solo lectura, no incluidas en este repositorio):
  <v1>/bpb_{es,ca,gl,eu}.jsonl + manifest.json          held-out v1-2026-12-27
  <v1>/contaminacion_corpus_local_v1.json               informe de 13-gramas calculado sobre v1

Salida (por defecto data/v1_1_reconstruido/, para no sobrescribir el held-out publicado):
  bpb_{es,ca,gl,eu}.jsonl + manifest.json

Uso:  python tools/filter_bpb_v1_1.py --v1 data/bpb_heldout_v1 [--out data/v1_1_reconstruido]
"""
import argparse, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANGS = ["es", "ca", "gl", "eu"]
THRESH = 0.10


def sha(b): return hashlib.sha256(b).hexdigest()


def relabel_line(ln, d):
    s = d.get("source_set")
    if s in ("persus_v1", "boletines_v0"):
        return ln
    old = ('"source_set": ' + json.dumps(s, ensure_ascii=False)).encode("utf-8")
    assert ln.count(old) == 1, d.get("id")
    return ln.replace(old, b'"source_set": "boletines_v0"')


def label(s):
    # solo hay dos origenes: los textos de Persus y los boletines del v0.
    # Los boletines se etiquetan siempre como boletines_v0.
    return s if s == "persus_v1" else "boletines_v0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default=str(ROOT / "data" / "bpb_heldout_v1"))
    ap.add_argument("--out", default=str(ROOT / "data" / "v1_1_reconstruido"))
    args = ap.parse_args()
    B = Path(args.v1)
    D = Path(args.out)
    if D.resolve() == (ROOT / "data").resolve():
        raise SystemExit("La salida no puede ser data/: ahi esta el held-out v1.1 publicado.")
    D.mkdir(parents=True, exist_ok=True)

    man = json.loads((B / "manifest.json").read_text(encoding="utf-8"))
    assert man["version"] == "v1-2026-12-27"
    cont = json.loads((B / "contaminacion_corpus_local_v1.json").read_text(encoding="utf-8"))

    removed_all = []
    kept_flagged_all = []
    summary = {}
    for lang in LANGS:
        flagged = cont["languages"][lang]["flagged"]
        remove = {f["id"]: f for f in flagged if f["overlap_any"] >= THRESH}
        kept_flag = [f for f in flagged if 0.01 <= f["overlap_any"] < THRESH]
        src = (B / f"bpb_{lang}.jsonl").read_bytes()
        lines = src.splitlines(keepends=True)
        out, kept_docs, removed = [], [], []
        seen_removed = set()
        for ln in lines:
            d = json.loads(ln)
            if d["id"] in remove:
                f = remove[d["id"]]
                assert f["source_set"] == d["source_set"]
                removed.append({"id": d["id"], "source_set": label(d["source_set"]), "domain": d["domain"],
                                "overlap_wiki": f.get("overlap_wiki"), "overlap_web": f.get("overlap_web"),
                                "overlap_any": f["overlap_any"], "bytes": d["bytes"], "sha256": d["sha256"]})
                seen_removed.add(d["id"])
            else:
                # cualquier etiqueta de los boletines (incluida la antigua de los jsonl de v1)
                # se escribe como boletines_v0; solo se sustituye esa cadena, el resto de la linea
                # queda igual byte a byte
                ln = relabel_line(ln, d)
                d = json.loads(ln)
                out.append(ln)
                kept_docs.append((ln, d))
        assert seen_removed == set(remove), (lang, set(remove) - seen_removed)
        new = b"".join(out)
        (D / f"bpb_{lang}.jsonl").write_bytes(new)

        # remaining lines byte-identical (salvo la etiqueta de origen renombrada) and in the same order
        orig_kept = [ln for ln in lines if json.loads(ln)["id"] not in remove]
        orig_kept = [relabel_line(ln, json.loads(ln)) for ln in orig_kept]
        written = (D / f"bpb_{lang}.jsonl").read_bytes().splitlines(keepends=True)
        assert written == orig_kept
        for ln, d in kept_docs:
            assert sha(d["text"].encode("utf-8")) == d["sha256"], d["id"]
            assert len(d["text"].encode("utf-8")) == d["bytes"], d["id"]

        docs = [d for _, d in kept_docs]
        lv = man["languages"][lang]
        by_ss, by_dom = {}, {}
        for d in docs:
            for key, table in ((label(d["source_set"]), by_ss), (d["domain"], by_dom)):
                e = table.setdefault(key, {"n_docs": 0, "bytes": 0})
                e["n_docs"] += 1
                e["bytes"] += d["bytes"]
        lv["n_docs"] = len(docs)
        lv["bytes"] = sum(d["bytes"] for d in docs)
        lv["by_source_set"] = by_ss
        lv["by_domain"] = by_dom
        lv["file_sha256"] = sha(new)
        lv["doc_sha256"] = [d["sha256"] for d in docs]
        lv["docs"] = [{"id": d["id"], "source_set": label(d["source_set"]), "sha256": d["sha256"], "bytes": d["bytes"]} for d in docs]
        kf = [{"id": f["id"], "source_set": label(f["source_set"]), "overlap_any": f["overlap_any"]} for f in kept_flag]
        lv["flagged_kept_1_to_10pct"] = kf
        removed_all += [dict(lang=lang, **r) for r in removed]
        kept_flagged_all += [dict(lang=lang, **k) for k in kf]
        summary[lang] = {"before": len(lines), "removed": len(removed), "after": len(docs), "bytes": lv["bytes"],
                         "by_source_set": by_ss, "flagged_kept": len(kf)}

    srcs = man.get("sources", {})
    for k in [k for k in srcs if k not in ("persus_v1", "boletines_v0")]:
        srcs["boletines_v0"] = srcs.pop(k)
    man["version"] = "v1.1-2026-12-27"
    man["status"] = "congelado"
    man["frozen_at"] = "2026-12-27"
    man["previous_version"] = {"version": "v1-2026-12-27",
                               "manifest_sha256": sha((B / "manifest.json").read_bytes())}
    man["description"] = ("SpaniSLM BPB held-out v1.1: v1 (union del v0 de boletines oficiales de diciembre de 2026, SASa, "
                          "y del examen Wikipedia de Persus, articulos creados entre 2025-10-01 y 2026-12-20) menos los documentos "
                          "con un 10 % o mas de sus 13-gramas presentes en un corpus de entrenamiento en espanol que tengo en local.")
    man["decontamination_corpus_local"] = {
        "rule": "Se quita del examen todo documento cuyo overlap_any sea >= 0.10. Los documentos con overlap_any entre 0.01 y 0.10 se conservan y quedan anotados en languages.<lang>.flagged_kept_1_to_10pct.",
        "method": cont["method"],
        "flag_threshold_original": cont["threshold"],
        "removal_threshold": THRESH,
        "report": "informe de 13-gramas calculado sobre v1",
        "report_sha256": sha((B / "contaminacion_corpus_local_v1.json").read_bytes()),
        "training_data": "El corpus de entrenamiento local contra el que se hizo la comprobacion no se modifica.",
        "note": "Comprobacion orientativa sobre un corpus de entrenamiento en espanol que tengo en local; no sustituye la descontaminacion contra el corpus del minigolfo, que habra que repetir cuando este cerrado.",
        "removed_total": len(removed_all),
        "removed": removed_all,
        "flagged_kept_total": len(kept_flagged_all),
    }
    man["totals"] = {"n_docs": sum(man["languages"][l]["n_docs"] for l in LANGS),
                     "bytes": sum(man["languages"][l]["bytes"] for l in LANGS)}
    (D / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("totals", man["totals"])
    print("removed", len(removed_all), "flagged kept", len(kept_flagged_all))
    for r in removed_all:
        print(r["lang"], r["id"], r["source_set"], r["overlap_any"], r["bytes"])


if __name__ == "__main__":
    main()
