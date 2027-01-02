#!/usr/bin/env python3
"""Evalúa checkpoints HF de exp04 con lm_eval oficial (`spanislm_bpb_heldout` v1.2)."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
TASKS_DIR = ROOT / "evals/bpb_heldout/tasks"
MANIFEST = ROOT / "evals/bpb_heldout/data/manifest.json"
TOOLS_DIR = ROOT / "evals/bpb_heldout/tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from bpb_ponderado import PESOS, validar_bpb  # noqa: E402


def eval_checkpoint(ck_dir: Path, out_json: Path, work_dir: Path, limit: int | None = None) -> dict | None:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    lm_eval_bin = Path(sys.executable).parent / "lm_eval"
    prefix = [str(lm_eval_bin)] if lm_eval_bin.is_file() else [sys.executable, "-m", "lm_eval"]
    cmd = [
        *prefix,
        "--model", "hf",
        "--model_args", f"pretrained={ck_dir.resolve()},trust_remote_code=True,prefix_token_id=1",
        "--tasks", "spanislm_bpb_heldout",
        "--include_path", str(TASKS_DIR),
        "--batch_size", "auto",
        "--output_path", str(work_dir),
    ]
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    print("RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    found = list(work_dir.rglob("results_*.json"))
    if len(found) != 1:
        raise RuntimeError(f"Se esperaba 1 results_*.json en {work_dir}, encontrados: {found}")
    shutil.copy2(found[0], out_json)
    if limit is not None:
        return None
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    frozen = json.loads(MANIFEST.read_text(encoding="utf-8"))
    bpb = validar_bpb(raw, frozen)
    ponderado = sum(PESOS[l] * bpb[l] for l in PESOS)
    return {**{k: round(float(v), 6) for k, v in bpb.items()}, "ponderado": round(float(ponderado), 6)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--cortes", nargs="*", default=["ck_010", "ck_025", "ck_050", "ck_075", "ck_100"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--limpiar-pesos-intermedios", action="store_true")
    args = ap.parse_args(argv)

    run_dir = args.run_dir.resolve()
    eval_tmp = run_dir / "_eval_tmp"
    report: dict[str, dict] = {}
    if (run_dir / "bpb_minigolfo.json").exists() and args.limit is None:
        report = json.loads((run_dir / "bpb_minigolfo.json").read_text(encoding="utf-8"))

    for ck in args.cortes:
        ck_dir = run_dir / ck
        if not ck_dir.is_dir():
            print(f"Saltando {ck} (no existe en {run_dir})", flush=True)
            continue
        out_name = f"results_{ck}_limit{args.limit}.json" if args.limit is not None else f"results_{ck}.json"
        out_json = run_dir / out_name
        if out_json.exists() and args.limit is None and ck in report:
            print(f"Ya evaluado {ck}: {report[ck]}", flush=True)
            continue
        scores = eval_checkpoint(ck_dir, out_json, eval_tmp / ck, limit=args.limit)
        if scores is not None:
            report[ck] = scores
            (run_dir / "bpb_minigolfo.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"EVAL {ck}: {scores}", flush=True)
        if args.limpiar_pesos_intermedios and ck != "ck_100" and args.limit is None:
            shutil.rmtree(ck_dir, ignore_errors=True)
            print(f"Limpiados pesos intermedios de {ck}", flush=True)

    shutil.rmtree(eval_tmp, ignore_errors=True)
    if args.limit is None:
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
