"""BPB y diferencias a partir de los JSON completos de lm-eval, sin redondeo intermedio."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from evals.bpb_heldout.tools.bpb_ponderado import MANIFEST, PESOS, validar_bpb

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "leaderboard/referencia/baseline/bpb"
CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def single(folder, pattern):
    files = list(folder.rglob(pattern))
    if len(files) != 1:
        raise ValueError(f"{folder} necesita exactamente un archivo {pattern}, encontrados {len(files)}")
    return files[0]


def score(path):
    if path.is_dir():
        path = single(path, "results_*.json")
    bpb = validar_bpb(read(path), read(MANIFEST))
    return {**bpb, "ponderado": sum(PESOS[lang] * bpb[lang] for lang in PESOS)}


def rows(folder, cut, dory=None):
    data = {"GPT-98M": score(BASE / f"{cut}.json")}
    if dory:
        data["Dory 2.0"] = score(dory / f"results_{cut}.json")
    data["DoryNeon"] = score(folder / "eval_bpb" / cut)
    return data


def number(x, digits=4, signed=False):
    return format(x, f"{'+' if signed else ''}.{digits}f").replace(".", ",").replace("-", "−")


def table(data):
    base = data["GPT-98M"]["ponderado"]
    lines = [
        "| Modelo | ES | CA | GL | EU | Ponderado | Δ vs GPT-98M |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in data.items():
        w = result["ponderado"]
        delta = w - base
        change = (
            "—"
            if name == "GPT-98M"
            else f"{number(delta, signed=True)} ({number(100 * delta / base, 2, True)} %)"
        )
        languages = " | ".join(number(result[lang]) for lang in PESOS)
        lines.append(f"| {name} | {languages} | **{number(w)}** | {change} |")
    return "\n".join(lines)


def samples(folder, lang, expected):
    """Comprobar documentos, bytes y suma de log-verosimilitudes contra el agregado independiente."""
    path = single(folder, f"samples_spanislm_bpb_{lang}_*.jsonl")
    frozen = [json.loads(line) for line in (MANIFEST.parent / f"bpb_{lang}.jsonl").read_text().splitlines()]
    result = {}
    for line in path.read_text().splitlines():
        obj = json.loads(line)
        i = obj["doc_id"]
        if type(i) is not int or i in result or not 0 <= i < len(frozen):
            raise ValueError(f"Índice de muestra inválido en {path}")
        doc = frozen[i]
        raw = obj["doc"]["text"].encode()
        ll, n = obj["bits_per_byte"]
        if (
            obj["doc"]["id"] != doc["id"]
            or hashlib.sha256(raw).hexdigest() != doc["sha256"]
            or n != len(raw)
            or not math.isfinite(ll)
        ):
            raise ValueError(f"Documento o puntuación divergente en {path}, muestra {i}")
        result[i] = (-ll / math.log(2), n, doc["domain"])
    if len(result) != len(frozen):
        raise ValueError(f"Examen incompleto en {path}")
    bits, size, domains = zip(*(result[i] for i in range(len(frozen))))
    if abs(sum(bits) / sum(size) - expected) > 1e-8:
        raise ValueError(f"Los bits por documento no reproducen el agregado en {path}")
    return np.array(bits), np.array(size), np.array(domains)


def paired(first, second, repeats=10000, seed=101):
    """Diferencia primero − segundo. Remuestreo pareado de documentos dentro de cada lengua."""
    rng = np.random.default_rng(seed)
    scores = [score(folder) for folder in (first, second)]
    aggregate = np.zeros(repeats)
    domains = {}
    per_lang = {}
    for lang, weight in PESOS.items():
        bits_a, n, domain = samples(first, lang, scores[0][lang])
        bits_b, _, _ = samples(second, lang, scores[1][lang])
        diff = bits_a - bits_b
        idx = rng.integers(len(n), size=(repeats, len(n)), dtype=np.int32)
        boot = diff[idx].sum(1) / n[idx].sum(1)
        aggregate += weight * boot
        per_lang[lang] = {
            "delta": diff.sum() / n.sum(),
            "ic95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "documentos_mejor": int((diff < 0).sum()),
            "documentos_igual": int((diff == 0).sum()),
            "documentos_peor": int((diff > 0).sum()),
            "documentos": len(diff),
        }
        for kind in np.unique(domain):
            keep = domain == kind
            domains[str(kind)] = domains.get(str(kind), 0.0) + weight * diff[keep].sum() / n[keep].sum()
    return {
        "delta": scores[0]["ponderado"] - scores[1]["ponderado"],
        "ic95": np.quantile(aggregate, [0.025, 0.975]).tolist(),
        "repeticiones": repeats,
        "semilla": seed,
        "lenguas": per_lang,
        "delta_por_dominio": domains,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Carpeta que contiene eval_bpb")
    parser.add_argument("--dory", type=Path, help="Carpeta con results_ck_*.json publicados en la PR 54")
    parser.add_argument("--corte", choices=CUTS)
    parser.add_argument("--pares", action="store_true", help="Comparar ck_100 frente a eval_k1 y eval_dory")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.pares and args.corte not in (None, "ck_100"):
        parser.error("--pares solo se aplica al corte final")
    output = {}
    for cut in [args.corte] if args.corte else CUTS:
        output[cut] = rows(args.folder, cut, args.dory)
        print(cut, table(output[cut]), sep="\n")
    if args.pares:
        controls = {"GPT-98M": output["ck_100"]["GPT-98M"]}
        for alt, model in (("eval_k1", "DoryNeon k=1"), ("eval_dory", "Dory 2.0 k=4 (reevaluado)")):
            controls[model] = score(args.folder / alt / "ck_100")
            key = "delta_vs_" + alt
            output[key] = paired(args.folder / "eval_bpb/ck_100", args.folder / alt / "ck_100")
            print(key, json.dumps(output[key], ensure_ascii=False))
        controls["DoryNeon k=4"] = output["ck_100"]["DoryNeon"]
        output["controles"] = controls
        print("Controles finales", table(controls), sep="\n")
    if args.json:
        args.json.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
