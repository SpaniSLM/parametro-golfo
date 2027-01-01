#!/usr/bin/env python3
"""Orquestador final H2 (Fase 2B): cierra H2-L2-ADMM (5 checkpoints) y ramifica H2-L3a/L3b desde ck_070.

Incluye limpieza automática de pesos pesados ya evaluados para no llenar nunca el volumen de 30 GB
y guarda de tiempo para mantener el coste total del pod estrictamente por debajo de $4,00.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_h2_stack import OUT_BASE, SUMMARY_PATH, eval_checkpoint, save_summary, train_variant


def free_ck_weights(run_dir: Path, keep_ck100: bool = False) -> None:
    """Elimina .safetensors/.bin ya evaluados manteniendo JSONs, logs y ternary_stats.json."""
    for p in run_dir.glob("ck_*"):
        if keep_ck100 and p.name == "ck_100":
            continue
        for f in list(p.glob("*.safetensors")) + list(p.glob("*.bin")):
            f.unlink(missing_ok=True)
    (run_dir / "resume.pt").unlink(missing_ok=True)
    (run_dir / "resume.tmp.pt").unlink(missing_ok=True)


def main():
    t0 = time.time()
    seed = 101
    max_hours = 1.25  # 2.36h ya usadas + 1.25h max = 3.61h <= $3.94 < $4.00
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else {
        "seed": seed, "probes": {}, "runs": {},
    }
    common_wsd = [
        "--semilla", str(seed),
        "--lr", "6e-4", "--schedule", "wsd", "--cooldown-frac", "0.25", "--floor", "0.05",
        "--wd", "0.1", "--cooldown-wd", "0.0",
    ]

    # 1) Completar H2-L2-ADMM (reanuda desde step 2930 -> 3906) y evaluar los 5 checkpoints oficiales
    l2_dir = OUT_BASE / f"h2-l2-admm-s{seed}"
    train_variant("h2-l2-admm", [
        *common_wsd,
        "--metodo", "admm", "--projector", "altmin",
        "--admm-fwd", "smooth_to_discrete", "--admm-start", "0.10", "--admm-lock", "0.70",
        "--rho-min", "0.5", "--rho-max", "15.0", "--rho-cool", "0.0",
        "--beta-u", "0.15", "--z-every", "5", "--save-branch-at", "0.70",
    ], l2_dir)
    l2_evals = {
        ck: eval_checkpoint(l2_dir / ck, f"h2-l2-admm-s{seed}-{ck}")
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
    free_ck_weights(l2_dir, keep_ck100=False)

    branch_resume = l2_dir / "resume_070.pt"
    assert branch_resume.exists(), f"Falta {branch_resume}"

    def hours_elapsed() -> float:
        return (time.time() - t0) / 3600.0

    # 2) H2-L3a-Babai-Lock: proyección informada por curvatura (Babai+ICD) justo en el lock-in (70%) + cooldown WSD limpio
    if hours_elapsed() < max_hours - 0.35:
        l3a_dir = OUT_BASE / f"h2-l3a-babai-lock-s{seed}"
        train_variant("h2-l3a-babai-lock", [
            *common_wsd,
            "--metodo", "admm", "--projector", "altmin",
            "--admm-fwd", "smooth_to_discrete", "--admm-start", "0.10", "--admm-lock", "0.70",
            "--rho-min", "0.5", "--rho-max", "15.0", "--rho-cool", "0.0",
            "--beta-u", "0.15", "--z-every", "5",
            "--babai-on-lock", "--curv-mu", "0.25", "--hessian-ema", "0.0",
            "--curv-block-size", "128", "--icd-sweeps", "1", "--curv-pull", "0.25",
            "--final-curv-polish",
            "--desde-resume", str(branch_resume),
        ], l3a_dir)
        l3a_evals = {
            ck: eval_checkpoint(l3a_dir / ck, f"h2-l3a-babai-lock-s{seed}-{ck}")
            for ck in ("ck_075", "ck_100")
        }
        l3a_res = json.loads((l3a_dir / "resumen.json").read_text(encoding="utf-8"))
        summary["runs"]["H2-L3a-Babai-Lock"] = {
            "dir": str(l3a_dir),
            "segundos": l3a_res["segundos"],
            "tokens_por_s": l3a_res["tokens_por_s"],
            "vram_max_gb": l3a_res["vram_max_gb"],
            "curv_overhead_pct": l3a_res.get("curv_overhead_pct", 0.0),
            "evals": l3a_evals,
        }
        save_summary(summary)
        free_ck_weights(l3a_dir, keep_ck100=False)

    # 3) H2-L3b-Babai-Periodic: Babai bloqueado BLAS-3 cada K=100 pasos durante 70%->95% + cierre limpio 95%->100%
    if hours_elapsed() < max_hours - 0.35:
        l3b_dir = OUT_BASE / f"h2-l3b-babai-periodic-s{seed}"
        train_variant("h2-l3b-babai-periodic", [
            *common_wsd,
            "--metodo", "admm_curv", "--projector", "altmin",
            "--admm-fwd", "smooth_to_discrete", "--admm-start", "0.10", "--admm-lock", "0.70",
            "--rho-min", "0.5", "--rho-max", "15.0", "--rho-cool", "0.0",
            "--beta-u", "0.15", "--z-every", "5",
            "--babai-on-lock", "--curv-every", "100", "--curv-start", "0.70", "--curv-end", "0.95",
            "--curv-mu", "0.25", "--hessian-ema", "0.7", "--curv-block-size", "128",
            "--icd-sweeps", "0", "--curv-pull", "0.15",
            "--final-curv-polish",
            "--desde-resume", str(branch_resume),
        ], l3b_dir)
        l3b_evals = {
            ck: eval_checkpoint(l3b_dir / ck, f"h2-l3b-babai-periodic-s{seed}-{ck}")
            for ck in ("ck_075", "ck_100")
        }
        l3b_res = json.loads((l3b_dir / "resumen.json").read_text(encoding="utf-8"))
        summary["runs"]["H2-L3b-Babai-Periodic"] = {
            "dir": str(l3b_dir),
            "segundos": l3b_res["segundos"],
            "tokens_por_s": l3b_res["tokens_por_s"],
            "vram_max_gb": l3b_res["vram_max_gb"],
            "curv_overhead_pct": l3b_res.get("curv_overhead_pct", 0.0),
            "evals": l3b_evals,
        }
        save_summary(summary)
        free_ck_weights(l3b_dir, keep_ck100=False)

    branch_resume.unlink(missing_ok=True)
    summary["phase2b_elapsed_s"] = round(time.time() - t0, 1)
    save_summary(summary)
    print("\n=== PILA H2 FASE 2B FINALIZADA ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
