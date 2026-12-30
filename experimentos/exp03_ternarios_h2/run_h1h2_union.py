#!/usr/bin/env python3
"""Orquestador de la unión H1+H2 en RunPod: NorMuon++ + wsd_1sqrt + ADMM Dual + AltMin + Babai-Lock.

Diseñado para saldo ~$2,04:
  1) Sonda rápida 400 pasos (~4 min, ~$0,06): verifica estabilidad, r_p, snapping gap y compara directo con
     H1 `e2-normuon_plus-wsd-p400` (1,5974 BPB).
  2) Run completo oficial MiniGolfo 3.906 pasos = 500 M tokens (~1,08 h en RTX 4090 / ~1,20 h en Ada):
     evalúa los 5 checkpoints oficiales (`ck_010..ck_100`) en `lm_eval` v1.2 (`prefix_token_id=1`) y
     limpia pesos pesados evaluados automáticamente.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_h2_phase2b import free_ck_weights
from run_h2_stack import OUT_BASE, eval_checkpoint, train_variant

UNION_SUMMARY = SCRIPT_DIR.parent.parent / "resultados" / "exp03_ternarios_h2" / "h1h2_union_summary.json"


def save_union(data: dict) -> None:
    UNION_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    UNION_SUMMARY.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    t0 = time.time()
    seed = 101
    summary = json.loads(UNION_SUMMARY.read_text(encoding="utf-8")) if UNION_SUMMARY.exists() else {
        "seed": seed,
        "probe": {},
        "full": {},
    }

    # Receta unificada H1 (NorMuon++ Polar5 + Split QKV + CWD + wsd_1sqrt 35% wd=0)
    # + H2 (ADMM Dual smooth_to_discrete + AltMin exacto + Babai-Lock al 55%)
    # Nota de escala: con lr_2d=0.02, rho_min=0.015..rho_max=0.45 produce gamma = lr*rho = 0.0003..0.009,
    # exactamente equivalente al regimen ganador de AdamW (6e-4 * 15 = 0.009).
    union_args = [
        "--semilla", str(seed),
        "--opt", "normuon_plus",
        "--lr-2d", "0.02",
        "--wd-2d", "0.01",
        "--schedule", "wsd_1sqrt",
        "--floor", "0.0",
        "--cooldown-frac", "0.35",
        "--cooldown-wd", "0.0",
        "--metodo", "admm",
        "--projector", "altmin",
        "--admm-fwd", "smooth_to_discrete",
        "--admm-start", "0.10",
        "--admm-lock", "0.55",
        "--rho-min", "0.015",
        "--rho-max", "0.45",
        "--rho-cool", "0.0",
        "--beta-u", "0.15",
        "--z-every", "5",
        "--babai-on-lock",
        "--curv-mu", "0.25",
        "--hessian-ema", "0.0",
        "--curv-block-size", "128",
        "--icd-sweeps", "1",
        "--curv-pull", "0.20",
        "--final-curv-polish",
    ]

    # 1) Sonda rápida 400 pasos (~4 min)
    p_dir = OUT_BASE / f"h1h2-normuon-admm-babai-s{seed}-p400"
    train_variant("h1h2-normuon-admm-babai-p400", [*union_args, "--pasos", "400"], p_dir)
    p_bpb = eval_checkpoint(p_dir / "ck_100", f"h1h2-normuon-admm-babai-s{seed}-p400-ck100")
    p_res = json.loads((p_dir / "resumen.json").read_text(encoding="utf-8"))
    summary["probe"] = {
        "dir": str(p_dir),
        "segundos": p_res["segundos"],
        "tokens_por_s": p_res["tokens_por_s"],
        "vram_max_gb": p_res["vram_max_gb"],
        "bpb_ck100": p_bpb,
    }
    save_union(summary)
    free_ck_weights(p_dir, keep_ck100=False)
    print(f"\n[sonda-h1h2] 400 pasos BPB={p_bpb['ponderado']:.4f} (ref H1 e2-normuon-wsd=1.5974)", flush=True)

    # 2) Run oficial completo MiniGolfo (3.906 pasos = 500 M tokens, 5 checkpoints oficiales)
    f_dir = OUT_BASE / f"h1h2-normuon-admm-babai-s{seed}"
    train_variant("h1h2-normuon-admm-babai", union_args, f_dir)
    f_evals = {}
    for ck in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
        f_evals[ck] = eval_checkpoint(f_dir / ck, f"h1h2-normuon-admm-babai-s{seed}-{ck}")
    f_res = json.loads((f_dir / "resumen.json").read_text(encoding="utf-8"))
    summary["full"] = {
        "dir": str(f_dir),
        "segundos": f_res["segundos"],
        "horas_gpu": f_res["horas_gpu"],
        "tokens_por_s": f_res["tokens_por_s"],
        "vram_max_gb": f_res["vram_max_gb"],
        "curv_overhead_pct": f_res.get("curv_overhead_pct", 0.0),
        "evals": f_evals,
    }
    summary["total_elapsed_s"] = round(time.time() - t0, 1)
    save_union(summary)
    free_ck_weights(f_dir, keep_ck100=False)
    print("\n=== UNION H1+H2 COMPLETADA ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
