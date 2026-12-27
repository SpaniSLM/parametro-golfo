#!/usr/bin/env python3
"""Fusiona el held-out BPB v0 (boletines oficiales, SASa) con el examen Wikipedia de Persus.

Entradas (solo lectura):
  data/bpb_heldout_v0_backup/bpb_{es,ca,gl,eu}.jsonl   copia del v0
  data/persus_raw/bpb_{es,ca,gl,eu}.jsonl + manifest.json   ficheros de Persus tal cual

Salida (por defecto en data/v1_reconstruido/, para no sobrescribir el held-out v1.1 publicado):
  bpb_{es,ca,gl,eu}.jsonl + manifest.json   version v1-2026-12-27
  merge_report.json                         deduplicacion y comprobaciones

Las entradas intermedias (v0 y ficheros de Persus) no se incluyen en este repositorio.

Deduplicacion por idioma (union de ambas fuentes):
  1. texto identico (sha256 del texto UTF-8)
  2. mismo titulo normalizado (NFC, espacios colapsados, casefold), solo si afecta a un doc de Persus
  3. casi duplicados: Jaccard de 13-gramas de palabras > 0.5, solo si afecta a un doc de Persus
Los pares internos del v0 no se tocan: el v0 se conserva integro y esos pares solo se listan.
Cuando hay conflicto se conserva el doc del v0; entre docs de Persus, el primero.

Uso:  python tools/merge_bpb_heldout_persus.py [--out data/v1_reconstruido]
"""
import argparse, hashlib, json, re, unicodedata, itertools
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V0 = ROOT / "data" / "bpb_heldout_v0_backup"
PERSUS = ROOT / "data" / "persus_raw"
LANGS = ["es", "ca", "gl", "eu"]
VERSION = "v1-2026-12-27"
JACCARD_THR = 0.5
TOK = re.compile(r"\w+", re.UNICODE)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def norm_title(t: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t or "")).strip().casefold()


def grams(t: str, n: int = 13) -> set:
    w = TOK.findall(unicodedata.normalize("NFC", t).casefold())
    return {hash(tuple(w[i:i + n])) for i in range(len(w) - n + 1)}


def verify_inputs():
    rep = {"persus": {}, "v0": {}}
    pm = json.loads((PERSUS / "manifest.json").read_text(encoding="utf-8"))
    for lang in LANGS:
        fn = f"bpb_{lang}.jsonl"
        raw = (PERSUS / fn).read_bytes()
        fm = pm["files"][fn]
        docs = load(PERSUS / fn)
        bad = [d["id"] for d in docs if sha(d["text"].encode("utf-8")) != fm["docs"].get(d["id"])]
        ids = [d["id"] for d in docs]
        rep["persus"][lang] = {
            "file_sha256_ok": sha(raw) == fm["sha256"],
            "n_docs": len(docs), "n_docs_manifest": fm["documentos"],
            "doc_sha256_mismatch": bad,
            "ids_missing_in_manifest": [i for i in ids if i not in fm["docs"]],
            "ids_extra_in_manifest": [i for i in fm["docs"] if i not in set(ids)],
            "duplicate_ids": sorted({i for i in ids if ids.count(i) > 1}),
            "empty_texts": [d["id"] for d in docs if not d["text"].strip()],
            "wrong_lang": [d["id"] for d in docs if d["lang"] != lang],
            "dates_out_of_range": [d["id"] for d in docs if not ("2025-10-01" <= d["date"] <= "2026-12-31")],
            "text_bytes": sum(len(d["text"].encode("utf-8")) for d in docs),
            "text_bytes_manifest": fm["bytes_texto_utf8"],
        }
    v0m = json.loads((V0 / "manifest.json").read_text(encoding="utf-8"))
    for lang in LANGS:
        p = V0 / f"bpb_{lang}.jsonl"
        docs = load(p)
        rep["v0"][lang] = {
            "file_sha256_ok": sha(p.read_bytes()) == v0m["languages"][lang]["file_sha256"],
            "doc_sha256_ok": [sha(d["text"].encode("utf-8")) for d in docs] == v0m["languages"][lang]["doc_sha256"]
                              and all(d["sha256"] == sha(d["text"].encode("utf-8")) for d in docs),
            "n_docs": len(docs),
        }
    return rep, pm, v0m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "v1_reconstruido"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    checks, pm, v0m = verify_inputs()
    problems = []
    for lang in LANGS:
        c = checks["persus"][lang]
        if not c["file_sha256_ok"] or c["doc_sha256_mismatch"] or c["n_docs"] != c["n_docs_manifest"]:
            problems.append(f"persus {lang}: sha/recuento")
        if not checks["v0"][lang]["file_sha256_ok"] or not checks["v0"][lang]["doc_sha256_ok"]:
            problems.append(f"v0 {lang}: sha")
    if problems:
        raise SystemExit("Entradas no verificadas: " + "; ".join(problems))

    manifest = {
        "version": VERSION,
        "status": "congelado",
        "frozen_at": "2026-12-27",
        "description": ("SpaniSLM BPB held-out v1: union del v0 (boletines oficiales de diciembre de 2026, SASa) "
                        "y del examen Wikipedia de Persus (articulos creados entre 2025-10-01 y 2026-12-20)."),
        "sources": {
            "boletines_v0": {
                "description": v0m.get("description"),
                "license": v0m.get("license"),
                "path": "data/bpb_heldout_v0_backup/",
                "files": {f"bpb_{l}.jsonl": v0m["languages"][l]["file_sha256"] for l in LANGS},
            },
            "persus_v1": {
                "description": pm.get("criterio"),
                "license": pm.get("license"),
                "domain": pm.get("domain"),
                "decontamination": {"method": "solape de 13-gramas", "threshold": pm.get("umbral_13gramas"),
                                    "per_file": {f: {"quitados_por_contaminacion": pm["files"][f].get("quitados_por_contaminacion"),
                                                     "cobertura_descontaminacion": pm["files"][f].get("cobertura_descontaminacion")}
                                                 for f in pm["files"]}},
                "path": "data/persus_raw/",
                "manifest_sha256": sha((PERSUS / "manifest.json").read_bytes()),
                "files": {f"bpb_{l}.jsonl": pm["files"][f"bpb_{l}.jsonl"]["sha256"] for l in LANGS},
                "note": "Persus revisara la descontaminacion contra la muestra exacta de entrenamiento cuando Ruben la cierre.",
            },
        },
        "license": ("Mixto: boletines oficiales excluidos de propiedad intelectual (art. 13 TRLPI); "
                    "textos de Wikipedia bajo CC BY-SA 4.0 (hay que citar autoria y mantener la licencia al redistribuir)."),
        "doc_fields": "id, lang, domain, source, date, title, text, sha256 (del texto UTF-8), bytes (UTF-8 del texto), source_set; url y truncated solo en docs del v0",
        "dedup_rules": {
            "exact_text": "sha256 del texto",
            "title": "titulo normalizado; solo se elimina si interviene un doc de Persus",
            "near_duplicate": f"Jaccard de conjuntos de 13-gramas de palabras (NFC, casefold, \\w+) > {JACCARD_THR}; solo se elimina si interviene un doc de Persus",
            "priority": "se conserva el doc del v0; entre docs de Persus, el primero en su fichero",
        },
        "languages": {},
    }
    report = {"version": VERSION, "input_checks": checks, "languages": {}}

    for lang in LANGS:
        a = load(V0 / f"bpb_{lang}.jsonl")
        b = load(PERSUS / f"bpb_{lang}.jsonl")
        for d in a:
            d["source_set"] = "boletines_v0"
        for d in b:
            d["source_set"] = "persus_v1"
        docs = a + b
        G = [grams(d["text"]) for d in docs]
        removed = []
        drop = set()
        v0_internal = {"same_title": [], "near_duplicates": []}
        cross_pairs_with_overlap = 0
        max_cross_jaccard = 0.0
        for i, j in itertools.combinations(range(len(docs)), 2):
            di, dj = docs[i], docs[j]
            both_v0 = di["source_set"] == dj["source_set"] == "boletines_v0"
            hi, hj = sha(di["text"].encode()), sha(dj["text"].encode())
            same_text = hi == hj
            same_title = norm_title(di["title"]) == norm_title(dj["title"])
            A, B = G[i], G[j]
            jac = len(A & B) / len(A | B) if (A and B) else 0.0
            if not both_v0 and A & B:
                cross_pairs_with_overlap += 1
                max_cross_jaccard = max(max_cross_jaccard, jac)
            if both_v0:
                if same_title:
                    v0_internal["same_title"].append([di["id"], dj["id"]])
                if jac > JACCARD_THR:
                    v0_internal["near_duplicates"].append([di["id"], dj["id"], round(jac, 4)])
                continue
            reason = "exact_text" if same_text else "same_title" if same_title else "near_duplicate" if jac > JACCARD_THR else None
            if reason and j not in drop:
                drop.add(j)
                removed.append({"removed": dj["id"], "removed_set": dj["source_set"], "kept": di["id"],
                                "kept_set": di["source_set"], "reason": reason, "jaccard": round(jac, 4)})
        kept = [d for k, d in enumerate(docs) if k not in drop]
        ids = [d["id"] for d in kept]
        assert len(ids) == len(set(ids)), f"ids duplicados en {lang}"

        path = out / f"bpb_{lang}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for d in kept:
                d["sha256"] = sha(d["text"].encode("utf-8"))
                d["bytes"] = len(d["text"].encode("utf-8"))
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

        by_set = {}
        for s in ("boletines_v0", "persus_v1"):
            ds = [d for d in kept if d["source_set"] == s]
            by_set[s] = {"n_docs": len(ds), "bytes": sum(d["bytes"] for d in ds)}
        by_dom = {}
        for d in kept:
            e = by_dom.setdefault(d["domain"], {"n_docs": 0, "bytes": 0})
            e["n_docs"] += 1
            e["bytes"] += d["bytes"]
        manifest["languages"][lang] = {
            "file": path.name,
            "n_docs": len(kept),
            "bytes": sum(d["bytes"] for d in kept),
            "by_source_set": by_set,
            "by_domain": by_dom,
            "file_sha256": sha(path.read_bytes()),
            "doc_sha256": [d["sha256"] for d in kept],
            "docs": [{"id": d["id"], "source_set": d["source_set"], "sha256": d["sha256"], "bytes": d["bytes"]} for d in kept],
        }
        report["languages"][lang] = {
            "input_boletines_v0": len(a), "input_persus_v1": len(b), "kept": len(kept),
            "removed": removed,
            "pairs_involving_persus_sharing_any_13gram": cross_pairs_with_overlap,
            "max_jaccard_pairs_involving_persus": round(max_cross_jaccard, 4),
            "v0_internal_pairs_kept": v0_internal,
        }
        print(f"{lang}: v0 {len(a)} + persus {len(b)} -> {len(kept)} docs, "
              f"{manifest['languages'][lang]['bytes']} B, eliminados {len(removed)}")

    manifest["totals"] = {"n_docs": sum(v["n_docs"] for v in manifest["languages"].values()),
                          "bytes": sum(v["bytes"] for v in manifest["languages"].values())}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "merge_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
