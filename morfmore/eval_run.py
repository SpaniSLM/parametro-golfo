# SPDX-License-Identifier: Apache-2.0
"""Resumable final-first BPB evaluation. Draft adapted from Golfo MoE."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from evals.bpb_heldout.tools.bpb_ponderado import MANIFEST, PESOS, validar_bpb

from .budget import CUTS, ROOT


def evaluate(run, output, batch_size="auto"):
    run, output = run.resolve(), output.resolve()
    summary = json.loads((run / "resumen.json").read_text(encoding="utf-8"))
    if summary["parcial"]:
        raise ValueError("A complete production run is required")
    base = ROOT / "evals/bpb_heldout"
    frozen = json.loads(MANIFEST.read_text(encoding="utf-8"))
    scores = {}
    for pct in (100, *CUTS[:-1]):
        name = f"ck_{pct:03d}"
        dst = output / name
        model = run / name
        args = f"pretrained={model},prefix_token_id=1,trust_remote_code=True"
        results = list(dst.rglob("results_*.json"))
        if not results:
            dst.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [sys.executable, "-m", "lm_eval", "--model", "hf", "--model_args", args,
                 "--tasks", "spanislm_bpb_heldout", "--include_path", str(base / "tasks"),
                 "--batch_size", str(batch_size), "--output_path", str(dst)],
                cwd=ROOT, check=True,
            )
            results = list(dst.rglob("results_*.json"))
        if len(results) != 1:
            raise ValueError(f"Expected one result under {dst}")
        raw = json.loads(results[0].read_text(encoding="utf-8"))
        values = validar_bpb(raw, frozen)
        recorded = raw["config"]["model_args"]
        if isinstance(recorded, str):
            recorded = dict(kv.split("=", 1) for kv in recorded.split(",") if "=" in kv)
        if Path(recorded.get("pretrained", "")).resolve() != model:
            raise ValueError(f"Result belongs to another checkpoint: {dst}")
        scores[name] = {
            "tokens": summary["tokens"] * pct // 100, **values,
            "ponderado": sum(PESOS[lang] * values[lang] for lang in PESOS),
        }
        table = ["| Corte | Tokens | ES | CA | GL | EU | Ponderado |", "|---|---:|---:|---:|---:|---:|---:|"]
        for ck, row in sorted(scores.items()):
            cols = " | ".join(f"{row[key]:.6f}" for key in (*PESOS, "ponderado"))
            table.append(f"| {ck} | {row['tokens']} | {cols} |")
        (output / "tabla_bpb.md").write_text("\n".join(table) + "\n", encoding="utf-8")
        (output / "evolucion_bpb.json").write_text(
            json.dumps(dict(sorted(scores.items())), indent=2) + "\n", encoding="utf-8"
        )
    return scores


def draft(run, output, name):
    """Keep the official BPB filtering and replace only the dense-model defaults."""
    dst = output.resolve() / "borrador" / name
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "leaderboard/preparar_envio.py"),
            "--nombre",
            name,
            "--run",
            str(run.resolve()),
            "--eval",
            str(output.resolve()),
            "--salida",
            str(dst),
        ],
        cwd=ROOT,
        check=True,
    )
    summary = json.loads((run / "resumen.json").read_text(encoding="utf-8"))
    path = dst / "envio.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["parametros"]["activos"] = summary["parametros_activos"]
    for key in ("flops", "como_se_cuentan_los_flops", "hiperparametros"):
        result[key] = summary[key]
    result["hiperparametros"]["preset"] = summary["variante"]
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", default="auto")
    parser.add_argument("--draft", metavar="NOMBRE", help="Prepare a local submission draft under --out")
    args = parser.parse_args()
    evaluate(args.run, args.out, args.batch_size)
    if args.draft:
        draft(args.run, args.out, args.draft)
