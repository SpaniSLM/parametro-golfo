#!/usr/bin/env python3
"""Orquestador resiliente e idempotente de la pila completa H3 en MiniGolfo.

Ejecuta en orden:
  Fase 0: Sonda de LR (400 pasos: 6e-4 vs 1.5e-3) + control negativo A1-early (δ=0.08 desde paso 0)
  Fase 1:
    - A0      : STE limpio (lr=6e-4, coseno, wd=0.1) — 5 checkpoints evaluados
    - A0b     : STE + WSD 75/25 (lr óptimo de sonda, wd=0 en cooldown) + resume_075.pt — 5 checkpoints
    - A1a/A1b : Histéresis Schmitt tardía (δ=0.05 y δ=0.10) ramificadas desde A0b @ ck_075
    - A2a     : Branch-and-Fix solo (4 rondas: 40/65/80/90 %) ramificado desde A0b @ ck_075
    - A2b     : Mejor histéresis A1 + Branch-and-Fix ramificado desde A0b @ ck_075
    - A3-iso  : RINS + ICD sobre A0b
    - A3-full : RINS + ICD sobre A2b (y versión con --refit-alpha + sobre el mejor pre-RINS si difiere)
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
OUT_BASE = ROOT / "resultados" / "exp03_ternarios_h3" / "minigolfo"
EVAL_BASE = ROOT / "resultados" / "exp03_ternarios_h3" / "evals"
SUMMARY_PATH = ROOT / "resultados" / "exp03_ternarios_h3" / "h3_results_summary.json"
FIX_ROUNDS = "0.80:0.40,0.85:0.65,0.90:0.80,0.95:0.90"


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> str:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Comando falló ({proc.returncode}): {' '.join(cmd)}")
    return ""


def parse_bpb_output(stdout: str) -> dict:
    """Extrae ES, CA, GL, EU y ponderado de la salida de bpb_ponderado.py."""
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

    # Extraer directamente del JSON de lm-eval para máxima precisión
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


def run_rins(resume_path: Path, out_dir: Path, extra_args: list[str] | None = None) -> dict:
    summary_file = out_dir / "rins_summary.json"
    if summary_file.exists() and (out_dir / "ck_100").exists():
        print(f"[skip-rins] {out_dir.name} ya completado.", flush=True)
        return json.loads(summary_file.read_text(encoding="utf-8"))
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "rins_icd.py"),
        "--resume", str(resume_path),
        "--salida", str(out_dir),
        *(extra_args or []),
    ]
    run_cmd(cmd)
    return json.loads(summary_file.read_text(encoding="utf-8"))


def save_summary(summary: dict) -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--skip-probes", action="store_true")
    ap.add_argument("--force-lr", type=float, default=0.0, help="Si >0 salta selección automática de LR en A0b")
    args = ap.parse_args()

    t_global = time.time()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else {
        "seed": args.seed,
        "probes": {},
        "runs": {},
        "rins": {},
    }

    # --- FASE 0: Sonda de LR (400 pasos) + control negativo A1-early ---
    best_lr = args.force_lr if args.force_lr > 0 else 1.5e-3
    if not args.skip_probes:
        probe_configs = [
            ("probe-lr6e4", ["--pasos", "400", "--lr", "6e-4", "--schedule", "wsd", "--cooldown-frac", "0.25", "--floor", "0.05", "--wd", "0.1", "--cooldown-wd", "0.0"]),
            ("probe-lr15e4", ["--pasos", "400", "--lr", "1.5e-3", "--schedule", "wsd", "--cooldown-frac", "0.25", "--floor", "0.05", "--wd", "0.1", "--cooldown-wd", "0.0"]),
            ("probe-a1-early", ["--pasos", "400", "--lr", "1.5e-3", "--schedule", "wsd", "--cooldown-frac", "0.25", "--floor", "0.05", "--wd", "0.1", "--cooldown-wd", "0.0", "--hyst-start", "0.0", "--hyst-ramp", "0.0", "--hyst-delta", "0.08"]),
        ]
        for pname, pargs in probe_configs:
            pdir = OUT_BASE / f"{pname}-s{args.seed}-p400"
            train_variant(pname, ["--semilla", str(args.seed), *pargs], pdir)
            bpb = eval_checkpoint(pdir / "ck_100", f"{pname}-s{args.seed}-p400-ck100")
            summary["probes"][pname] = {"bpb_ck100": bpb}
            save_summary(summary)

        if args.force_lr <= 0:
            b6 = summary["probes"]["probe-lr6e4"]["bpb_ck100"]["ponderado"]
            b15 = summary["probes"]["probe-lr15e4"]["bpb_ck100"]["ponderado"]
            best_lr = 1.5e-3 if b15 < b6 else 6e-4
            print(f"\n[sonda-lr] BPB(6e-4)={b6:.4f} vs BPB(1.5e-3)={b15:.4f} -> seleccionado lr={best_lr}", flush=True)
    summary["selected_lr"] = best_lr
    save_summary(summary)

    # --- FASE 1A: A0 (Baseline STE exacto: lr=6e-4, cosine, wd=0.1) ---
    a0_dir = OUT_BASE / f"a0-ste-cosine-s{args.seed}"
    train_variant("a0-ste-cosine", [
        "--semilla", str(args.seed),
        "--lr", "6e-4", "--schedule", "cosine", "--floor", "0.1", "--wd", "0.1", "--cooldown-wd", "0.1",
    ], a0_dir)
    a0_evals = {}
    for ck in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
        a0_evals[ck] = eval_checkpoint(a0_dir / ck, f"a0-ste-cosine-s{args.seed}-{ck}")
    summary["runs"]["A0"] = {"dir": str(a0_dir), "evals": a0_evals}
    save_summary(summary)

    # --- FASE 1B: A0b (STE + WSD 75/25 + wd=0 en cooldown + punto de ramificación ck_075) ---
    a0b_dir = OUT_BASE / f"a0b-ste-wsd-s{args.seed}"
    train_variant("a0b-ste-wsd", [
        "--semilla", str(args.seed),
        "--lr", str(best_lr), "--schedule", "wsd", "--cooldown-frac", "0.25", "--floor", "0.05",
        "--wd", "0.1", "--cooldown-wd", "0.0", "--save-branch-at", "0.75",
    ], a0b_dir)
    a0b_evals = {}
    for ck in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
        a0b_evals[ck] = eval_checkpoint(a0b_dir / ck, f"a0b-ste-wsd-s{args.seed}-{ck}")
    summary["runs"]["A0b"] = {"dir": str(a0b_dir), "lr": best_lr, "evals": a0b_evals}
    save_summary(summary)

    branch_resume = a0b_dir / "resume_075.pt"
    assert branch_resume.exists(), f"Falta punto de ramificación {branch_resume}"
    common_branch = [
        "--semilla", str(args.seed),
        "--lr", str(best_lr), "--schedule", "wsd", "--cooldown-frac", "0.25", "--floor", "0.05",
        "--wd", "0.1", "--cooldown-wd", "0.0", "--desde-resume", str(branch_resume),
    ]

    # --- FASE 1C: A1a y A1b (Histéresis tardía δ=0.05 y δ=0.10) ---
    a1a_dir = OUT_BASE / f"a1a-hyst005-s{args.seed}"
    train_variant("a1a-hyst005", [*common_branch, "--hyst-start", "0.75", "--hyst-ramp", "0.05", "--hyst-delta", "0.05"], a1a_dir)
    a1a_bpb = eval_checkpoint(a1a_dir / "ck_100", f"a1a-hyst005-s{args.seed}-ck_100")
    summary["runs"]["A1a"] = {"dir": str(a1a_dir), "delta": 0.05, "evals": {"ck_100": a1a_bpb}}
    save_summary(summary)

    a1b_dir = OUT_BASE / f"a1b-hyst010-s{args.seed}"
    train_variant("a1b-hyst010", [*common_branch, "--hyst-start", "0.75", "--hyst-ramp", "0.05", "--hyst-delta", "0.10"], a1b_dir)
    a1b_bpb = eval_checkpoint(a1b_dir / "ck_100", f"a1b-hyst010-s{args.seed}-ck_100")
    summary["runs"]["A1b"] = {"dir": str(a1b_dir), "delta": 0.10, "evals": {"ck_100": a1b_bpb}}
    save_summary(summary)

    best_delta = 0.05 if a1a_bpb["ponderado"] <= a1b_bpb["ponderado"] else 0.10
    summary["selected_delta"] = best_delta
    print(f"\n[histeresis] BPB(δ=0.05)={a1a_bpb['ponderado']:.4f} vs BPB(δ=0.10)={a1b_bpb['ponderado']:.4f} -> δ={best_delta}", flush=True)

    # --- FASE 1D: A2a (Branch-and-Fix solo) y A2b (Histéresis + Branch-and-Fix) ---
    a2a_dir = OUT_BASE / f"a2a-bfix-s{args.seed}"
    train_variant("a2a-bfix", [*common_branch, "--fix-rounds", FIX_ROUNDS, "--fix-lambda", "10.0"], a2a_dir)
    a2a_bpb = eval_checkpoint(a2a_dir / "ck_100", f"a2a-bfix-s{args.seed}-ck_100")
    summary["runs"]["A2a"] = {"dir": str(a2a_dir), "evals": {"ck_100": a2a_bpb}}
    save_summary(summary)

    a2b_dir = OUT_BASE / f"a2b-hyst-bfix-s{args.seed}"
    train_variant("a2b-hyst-bfix", [
        *common_branch,
        "--hyst-start", "0.75", "--hyst-ramp", "0.05", "--hyst-delta", str(best_delta),
        "--fix-rounds", FIX_ROUNDS, "--fix-lambda", "10.0",
    ], a2b_dir)
    a2b_bpb = eval_checkpoint(a2b_dir / "ck_100", f"a2b-hyst-bfix-s{args.seed}-ck_100")
    summary["runs"]["A2b"] = {"dir": str(a2b_dir), "delta": best_delta, "evals": {"ck_100": a2b_bpb}}
    save_summary(summary)

    # --- FASE 1E: A3 (Pulido discreto RINS + ICD) ---
    rins_jobs = [
        ("A3-iso-a0b", a0b_dir / "resume.pt", OUT_BASE / f"a3-iso-rins-a0b-s{args.seed}", []),
        ("A3-full-a2b", a2b_dir / "resume.pt", OUT_BASE / f"a3-full-rins-a2b-s{args.seed}", []),
        ("A3-full-a2b-alpha", a2b_dir / "resume.pt", OUT_BASE / f"a3-full-rins-a2b-alpha-s{args.seed}", ["--refit-alpha"]),
    ]

    # Si otro pre-RINS (A1a/A1b/A2a) batió a A2b, aplicar RINS+ICD también a ese ganador
    pre_candidates = {
        "A0b": (a0b_evals["ck_100"]["ponderado"], a0b_dir),
        "A1a": (a1a_bpb["ponderado"], a1a_dir),
        "A1b": (a1b_bpb["ponderado"], a1b_dir),
        "A2a": (a2a_bpb["ponderado"], a2a_dir),
        "A2b": (a2b_bpb["ponderado"], a2b_dir),
    }
    best_pre_name, (_, best_pre_dir) = min(pre_candidates.items(), key=lambda kv: kv[1][0])
    if best_pre_name not in ("A0b", "A2b"):
        rins_jobs.append((
            f"A3-best-{best_pre_name}",
            best_pre_dir / "resume.pt",
            OUT_BASE / f"a3-best-{best_pre_name.lower()}-s{args.seed}",
            [],
        ))

    for rname, rpath, rout, rextra in rins_jobs:
        rsum = run_rins(rpath, rout, rextra)
        rbpb = eval_checkpoint(rout / "ck_100", f"{rname.lower()}-s{args.seed}-ck_100")
        summary["rins"][rname] = {
            "dir": str(rout),
            "ce_val_inicial": rsum["ce_val_inicial"],
            "ce_val_final": rsum["ce_val_final"],
            "bloques_aceptados": rsum["bloques_aceptados"],
            "flips_totales": rsum["flips_totales"],
            "pct_flips_sobre_libres": rsum["pct_flips_sobre_libres"],
            "flops_extra_est": rsum["flops_extra_est"],
            "bpb_ck100": rbpb,
        }
        save_summary(summary)

    summary["total_elapsed_s"] = round(time.time() - t_global, 1)
    save_summary(summary)
    print("\n=== PILA H3 COMPLETA FINALIZADA ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
