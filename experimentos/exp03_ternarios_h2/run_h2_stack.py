#!/usr/bin/env python3
"""Orquestador resiliente e idempotente de la pila experimental H2 en RunPod (presupuesto <= $4,00).

Fase 1 (completada en 300 pasos): P0-ste-altmin, P1-proxquant, P2a-admm-pure, P2b-admm-ste, P3-admm-babai.
Fase 2 (calibración + runs completos MiniGolfo 3.906 pasos = 500M tokens, 5 checkpoints oficiales):
  - 2.0: 2 sondas rápidas calibradas (250 pasos): P1b-proxquant-cal y P3b-admm-babai-cal (verifica fixes y overhead <2%)
  - 2.1: H2-L2-ADMM (3.906 pasos, 5 checkpoints, ADMM amortiguado β_u=0.15, ρ_max=15, cierre 70->100%)
  - 2.2: H2-L3-ADMM-Babai (3.906 pasos, 5 checkpoints, ADMM + Babai bloqueado BLAS-3 cada K=50 pasos + final_curv_polish)
  - 2.3 (si queda margen < max_hours): H2-L1-ProxQuant-cal (o rama tardía desde H2-L2 @ ck_075)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
OUT_BASE = ROOT / "resultados" / "exp03_ternarios_h2" / "minigolfo"
EVAL_BASE = ROOT / "resultados" / "exp03_ternarios_h2" / "evals"
SUMMARY_PATH = ROOT / "resultados" / "exp03_ternarios_h2" / "h2_results_summary.json"


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Comando falló ({proc.returncode}): {' '.join(cmd)}")


def parse_bpb_output(stdout: str) -> dict:
    parsed = {}
    for line in stdout.splitlines():
        m = re.search(r"ponderado:\s*([0-9]+[.,][0-9]+)", line, re.IGNORECASE)
        if m:
            parsed["ponderado"] = float(m.group(1).replace(",", "."))
        for key in ("es", "ca", "gl", "eu"):
            ml = re.search(rf"^\s*{key}\s*:\s*([0-9]+[.,][0-9]+)", line, re.IGNORECASE)
            if ml and key not in parsed:
                parsed[key] = float(ml.group(1).replace(",", "."))
    return parsed


def eval_checkpoint(ck_dir: Path, eval_name: str, batch_size: str = "auto") -> dict:
    eval_dir = EVAL_BASE / eval_name
    bpb_cache = eval_dir / "bpb_parsed.json"
    if bpb_cache.exists():
        cached = json.loads(bpb_cache.read_text(encoding="utf-8"))
        if "ponderado" in cached:
            print(f"[skip-eval] {eval_name} ya evaluado ({cached['ponderado']:.4f}).", flush=True)
            return cached

    eval_dir.mkdir(parents=True, exist_ok=True)
    has_results = list(eval_dir.rglob("results_*.json"))
    if not has_results:
        run_cmd([
            sys.executable, "-m", "lm_eval",
            "--model", "hf",
            "--model_args", f"pretrained={ck_dir},prefix_token_id=1",
            "--tasks", "spanislm_bpb_heldout",
            "--include_path", str(ROOT / "evals/bpb_heldout/tasks"),
            "--batch_size", batch_size,
            "--output_path", str(eval_dir),
        ])

    proc = subprocess.run(
        [sys.executable, str(ROOT / "evals/bpb_heldout/tools/bpb_ponderado.py"), str(eval_dir)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    print(proc.stdout.strip(), flush=True)

    res_files = sorted(eval_dir.rglob("results_*.json"))
    exact = {}
    if res_files:
        data = json.loads(res_files[-1].read_text(encoding="utf-8"))
        res = data.get("results", {})
        for tname, short in [
            ("spanislm_bpb_es", "es"), ("spanislm_bpb_heldout_es", "es"),
            ("spanislm_bpb_ca", "ca"), ("spanislm_bpb_heldout_ca", "ca"),
            ("spanislm_bpb_gl", "gl"), ("spanislm_bpb_heldout_gl", "gl"),
            ("spanislm_bpb_eu", "eu"), ("spanislm_bpb_heldout_eu", "eu"),
        ]:
            if tname in res and short not in exact:
                val = res[tname].get("bits_per_byte,none", res[tname].get("bits_per_byte"))
                if val is not None:
                    exact[short] = round(float(val), 6)
        if all(k in exact for k in ("es", "ca", "gl", "eu")):
            exact["ponderado"] = round(
                0.4 * exact["es"] + 0.2 * exact["ca"] + 0.2 * exact["gl"] + 0.2 * exact["eu"], 6
            )

    if "ponderado" not in exact:
        exact.update(parse_bpb_output(proc.stdout))

    assert "ponderado" in exact, f"No se pudo extraer BPB ponderado de {eval_dir}:\n{proc.stdout}"
    exact["eval_dir"] = str(eval_dir)
    exact["checkpoint"] = str(ck_dir)
    bpb_cache.write_text(json.dumps(exact, indent=2) + "\n", encoding="utf-8")
    return exact


def train_variant(variante: str, extra_args: list[str], out_dir: Path) -> Path:
    if (out_dir / "resumen.json").exists() and (out_dir / "ck_100").exists():
        print(f"[skip-train] {variante} ya completado en {out_dir}", flush=True)
        return out_dir
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "train.py"),
        "--variante", variante,
        "--salida", str(out_dir),
        *extra_args,
    ]
    run_cmd(cmd)
    return out_dir


def save_summary(summary: dict) -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-hours", type=float, default=2.65, help="Horas máximas de esta fase (presupuesto <= $4)")
    ap.add_argument("--skip-cal-probes", action="store_true")
    args = ap.parse_args()

    t_global = time.time()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else {
        "seed": args.seed,
        "probes": {},
        "runs": {},
    }

    common_wsd = [
        "--semilla", str(args.seed),
        "--lr", "6e-4", "--schedule", "wsd", "--cooldown-frac", "0.25", "--floor", "0.05",
        "--wd", "0.1", "--cooldown-wd", "0.0",
    ]

    def hours_elapsed() -> float:
        return (time.time() - t_global) / 3600.0

    # --- FASE 2.0: 2 sondas rápidas calibradas (300 pasos para comparar directo con P0=2.1841 y P2a=2.2926) ---
    if not args.skip_cal_probes:
        cal_probes = [
            ("p1b-proxquant-cal", [
                *common_wsd, "--pasos", "300", "--metodo", "proxquant", "--projector", "altmin",
                "--prox-start", "0.15", "--prox-lock", "0.70", "--tau-max", "0.012", "--tau-cool", "0.0",
            ]),
            ("p3b-admm-babai-cal", [
                *common_wsd, "--pasos", "300", "--metodo", "admm_curv", "--projector", "altmin",
                "--admm-fwd", "smooth_to_discrete", "--admm-start", "0.10", "--admm-lock", "0.70",
                "--rho-min", "0.5", "--rho-max", "15.0", "--rho-cool", "0.0",
                "--beta-u", "0.15", "--z-every", "25", "--curv-every", "25", "--curv-start", "0.10",
                "--curv-mu", "0.25", "--hessian-ema", "0.7", "--curv-block-size", "128",
                "--icd-sweeps", "0", "--final-curv-polish",
            ]),
        ]
        for pname, pargs in cal_probes:
            pdir = OUT_BASE / f"{pname}-s{args.seed}-p300"
            train_variant(pname, pargs, pdir)
            bpb = eval_checkpoint(pdir / "ck_100", f"{pname}-s{args.seed}-p300-ck100")
            resumen = json.loads((pdir / "resumen.json").read_text(encoding="utf-8"))
            summary["probes"][pname] = {
                "bpb_ck100": bpb,
                "segundos": resumen["segundos"],
                "tokens_por_s": resumen["tokens_por_s"],
                "vram_max_gb": resumen["vram_max_gb"],
                "curv_overhead_pct": resumen.get("curv_overhead_pct", 0.0),
            }
            save_summary(summary)

    # --- FASE 2.1: Nivel 2 completo (H2-L2-ADMM: 3.906 pasos = 500M tokens, 5 checkpoints oficiales) ---
    l2_dir = OUT_BASE / f"h2-l2-admm-s{args.seed}"
    if hours_elapsed() < args.max_hours - 1.1:
        train_variant("h2-l2-admm", [
            *common_wsd,
            "--metodo", "admm", "--projector", "altmin",
            "--admm-fwd", "smooth_to_discrete", "--admm-start", "0.10", "--admm-lock", "0.70",
            "--rho-min", "0.5", "--rho-max", "15.0", "--rho-cool", "0.0",
            "--beta-u", "0.15", "--z-every", "5", "--save-branch-at", "0.70",
        ], l2_dir)
        l2_evals = {
            ck: eval_checkpoint(l2_dir / ck, f"h2-l2-admm-s{args.seed}-{ck}")
            for ck in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
        }
        l2_res = json.loads((l2_dir / "resumen.json").read_text(encoding="utf-8"))
        summary["runs"]["H2-L2-ADMM"] = {
            "dir": str(l2_dir),
            "segundos": l2_res["segundos"],
            "tokens_por_s": l2_res["tokens_por_s"],
            "vram_max_gb": l2_res["vram_max_gb"],
            "evals": l2_evals,
        }
        save_summary(summary)

    # --- FASE 2.2: Nivel 3 completo (H2-L3-ADMM-Babai: 3.906 pasos = 500M tokens, 5 checkpoints oficiales) ---
    l3_dir = OUT_BASE / f"h2-l3-admm-babai-s{args.seed}"
    if hours_elapsed() < args.max_hours - 1.1:
        train_variant("h2-l3-admm-babai", [
            *common_wsd,
            "--metodo", "admm_curv", "--projector", "altmin",
            "--admm-fwd", "smooth_to_discrete", "--admm-start", "0.10", "--admm-lock", "0.70",
            "--rho-min", "0.5", "--rho-max", "15.0", "--rho-cool", "0.0",
            "--beta-u", "0.15", "--z-every", "50", "--curv-every", "50", "--curv-start", "0.10",
            "--curv-mu", "0.25", "--hessian-ema", "0.7", "--curv-block-size", "128",
            "--icd-sweeps", "0", "--final-curv-polish",
        ], l3_dir)
        l3_evals = {
            ck: eval_checkpoint(l3_dir / ck, f"h2-l3-admm-babai-s{args.seed}-{ck}")
            for ck in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
        }
        l3_res = json.loads((l3_dir / "resumen.json").read_text(encoding="utf-8"))
        summary["runs"]["H2-L3-ADMM-Babai"] = {
            "dir": str(l3_dir),
            "segundos": l3_res["segundos"],
            "tokens_por_s": l3_res["tokens_por_s"],
            "vram_max_gb": l3_res["vram_max_gb"],
            "curv_overhead_pct": l3_res.get("curv_overhead_pct", 0.0),
            "evals": l3_evals,
        }
        save_summary(summary)

    # --- FASE 2.3 (opcional si queda margen): Nivel 1 ProxQuant calibrado completo ---
    l1_dir = OUT_BASE / f"h2-l1-proxquant-s{args.seed}"
    if hours_elapsed() < args.max_hours - 1.15:
        train_variant("h2-l1-proxquant", [
            *common_wsd,
            "--metodo", "proxquant", "--projector", "altmin",
            "--prox-start", "0.15", "--prox-lock", "0.70", "--tau-max", "0.012", "--tau-cool", "0.0",
        ], l1_dir)
        l1_evals = {
            ck: eval_checkpoint(l1_dir / ck, f"h2-l1-proxquant-s{args.seed}-{ck}")
            for ck in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
        }
        l1_res = json.loads((l1_dir / "resumen.json").read_text(encoding="utf-8"))
        summary["runs"]["H2-L1-ProxQuant"] = {
            "dir": str(l1_dir),
            "segundos": l1_res["segundos"],
            "tokens_por_s": l1_res["tokens_por_s"],
            "vram_max_gb": l1_res["vram_max_gb"],
            "evals": l1_evals,
        }
        save_summary(summary)

    summary["phase2_elapsed_s"] = round(time.time() - t_global, 1)
    save_summary(summary)
    print("\n=== PILA H2 FASE 2 FINALIZADA ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
