#!/usr/bin/env python3
"""Ejecuta un experimento EXP-02 Fase 2 + evaluación oficial BPB v1.2 en los 5 checkpoints.

Reanudable y autónomo: si un checkpoint ya tiene su JSON de lm_eval en `salida/results_ck_XXX.json`,
no repite la evaluación. Al final calcula el BPB ponderado oficial y lo guarda en `bpb_minigolfo.json`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
WEIGHTS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")

# Presets limpios de la batería factorial EXP-02 Fase 2 (baseline/model.py intacto, semilla 101)
PRESETS: dict[str, list[str]] = {
    "e1a": [
        "--variante", "e1a-soap-full-b64",
        "--optimizador", "soap", "--calendario", "wsd_1sqrt", "--decay-frac", "0.35",
        "--lote", "64", "--microbatch", "16",
        "--soap-max-dim", "4096", "--soap-freq", "20",
        "--lr-2d", "0.0014", "--lr-emb", "0.00105", "--lr-1d", "0.0007",
        "--wd-2d", "0.1", "--wd-emb", "0.0", "--cautious-wd", "on", "--split-qkv", "on",
        "--qk-clip", "--qk-tau", "100.0",
        "--log-every", "50",
    ],
    "e1b": [
        "--variante", "e1b-soap-1024-b64",
        "--optimizador", "soap", "--calendario", "wsd_1sqrt", "--decay-frac", "0.35",
        "--lote", "64", "--microbatch", "16",
        "--soap-max-dim", "1024", "--soap-freq", "20",
        "--lr-2d", "0.0014", "--lr-emb", "0.00105", "--lr-1d", "0.0007",
        "--wd-2d", "0.1", "--wd-emb", "0.0", "--cautious-wd", "on", "--split-qkv", "on",
        "--qk-clip", "--qk-tau", "100.0",
        "--log-every", "50",
    ],
    "e2_full": [
        "--variante", "e2-soap-full-b64-ademamix-aux",
        "--optimizador", "soap", "--calendario", "wsd_1sqrt", "--decay-frac", "0.35",
        "--lote", "64", "--microbatch", "16",
        "--soap-max-dim", "4096", "--soap-freq", "20",
        "--lr-2d", "0.0014", "--lr-emb", "0.00105", "--lr-1d", "0.0007",
        "--wd-2d", "0.1", "--wd-emb", "0.0", "--cautious-wd", "on", "--split-qkv", "on",
        "--aux-optimizador", "ademamix", "--aux-beta1", "0.9", "--aux-beta2", "0.95",
        "--aux-beta3", "0.998", "--aux-alpha", "5.0", "--aux-ademamix-warmup-frac", "0.25",
        "--qk-clip", "--qk-tau", "100.0",
        "--log-every", "50",
    ],
    "e2_1024": [
        "--variante", "e2-soap-1024-b64-ademamix-aux",
        "--optimizador", "soap", "--calendario", "wsd_1sqrt", "--decay-frac", "0.35",
        "--lote", "64", "--microbatch", "16",
        "--soap-max-dim", "1024", "--soap-freq", "20",
        "--lr-2d", "0.0014", "--lr-emb", "0.00105", "--lr-1d", "0.0007",
        "--wd-2d", "0.1", "--wd-emb", "0.0", "--cautious-wd", "on", "--split-qkv", "on",
        "--aux-optimizador", "ademamix", "--aux-beta1", "0.9", "--aux-beta2", "0.95",
        "--aux-beta3", "0.998", "--aux-alpha", "5.0", "--aux-ademamix-warmup-frac", "0.25",
        "--qk-clip", "--qk-tau", "100.0",
        "--log-every", "50",
    ],
    "e3_full": [
        "--variante", "e3-soap-full-ademamix2d-b64",
        "--optimizador", "soap", "--calendario", "wsd_1sqrt", "--decay-frac", "0.35",
        "--lote", "64", "--microbatch", "16",
        "--soap-max-dim", "4096", "--soap-freq", "20",
        "--lr-2d", "0.0014", "--lr-emb", "0.00105", "--lr-1d", "0.0007",
        "--wd-2d", "0.1", "--wd-emb", "0.0", "--cautious-wd", "on", "--split-qkv", "on",
        "--aux-optimizador", "ademamix", "--aux-beta1", "0.9", "--aux-beta2", "0.95",
        "--aux-beta3", "0.998", "--aux-alpha", "5.0", "--aux-ademamix-warmup-frac", "0.25",
        "--soap-alpha", "1.5", "--soap-beta3", "0.998", "--soap-ademamix-warmup-frac", "0.25",
        "--qk-clip", "--qk-tau", "100.0",
        "--log-every", "50",
    ],
    "e3_1024": [
        "--variante", "e3-soap-1024-ademamix2d-b64",
        "--optimizador", "soap", "--calendario", "wsd_1sqrt", "--decay-frac", "0.35",
        "--lote", "64", "--microbatch", "16",
        "--soap-max-dim", "1024", "--soap-freq", "20",
        "--lr-2d", "0.0014", "--lr-emb", "0.00105", "--lr-1d", "0.0007",
        "--wd-2d", "0.1", "--wd-emb", "0.0", "--cautious-wd", "on", "--split-qkv", "on",
        "--aux-optimizador", "ademamix", "--aux-beta1", "0.9", "--aux-beta2", "0.95",
        "--aux-beta3", "0.998", "--aux-alpha", "5.0", "--aux-ademamix-warmup-frac", "0.25",
        "--soap-alpha", "1.5", "--soap-beta3", "0.998", "--soap-ademamix-warmup-frac", "0.25",
        "--qk-clip", "--qk-tau", "100.0",
        "--log-every", "50",
    ],
    "e4_1024_aux": [
        "--variante", "e4-soap-1024-b32-ademamix-aux",
        "--optimizador", "soap", "--calendario", "wsd_1sqrt", "--decay-frac", "0.35",
        "--lote", "32", "--microbatch", "16",
        "--soap-max-dim", "1024", "--soap-freq", "40",
        "--lr-2d", "0.0010", "--lr-emb", "0.00075", "--lr-1d", "0.0005",
        "--wd-2d", "0.1", "--wd-emb", "0.0", "--cautious-wd", "on", "--split-qkv", "on",
        "--aux-optimizador", "ademamix", "--aux-beta1", "0.9", "--aux-beta2", "0.95",
        "--aux-beta3", "0.999", "--aux-alpha", "5.0", "--aux-ademamix-warmup-frac", "0.25",
        "--qk-clip", "--qk-tau", "100.0",
        "--log-every", "100",
    ],
    "e4_1024_2d": [
        "--variante", "e4-soap-1024-b32-ademamix2d",
        "--optimizador", "soap", "--calendario", "wsd_1sqrt", "--decay-frac", "0.35",
        "--lote", "32", "--microbatch", "16",
        "--soap-max-dim", "1024", "--soap-freq", "40",
        "--lr-2d", "0.0010", "--lr-emb", "0.00075", "--lr-1d", "0.0005",
        "--wd-2d", "0.1", "--wd-emb", "0.0", "--cautious-wd", "on", "--split-qkv", "on",
        "--aux-optimizador", "ademamix", "--aux-beta1", "0.9", "--aux-beta2", "0.95",
        "--aux-beta3", "0.999", "--aux-alpha", "5.0", "--aux-ademamix-warmup-frac", "0.25",
        "--soap-alpha", "1.5", "--soap-beta3", "0.999", "--soap-ademamix-warmup-frac", "0.25",
        "--qk-clip", "--qk-tau", "100.0",
        "--log-every", "100",
    ],
    "e5_full_b32_aux": [
        "--variante", "e5-soap-full-b32-ademamix-aux",
        "--optimizador", "soap", "--calendario", "wsd_1sqrt", "--decay-frac", "0.35",
        "--lote", "32", "--microbatch", "16",
        "--soap-max-dim", "4096", "--soap-freq", "40",
        "--lr-2d", "0.0010", "--lr-emb", "0.00075", "--lr-1d", "0.0005",
        "--wd-2d", "0.1", "--wd-emb", "0.0", "--cautious-wd", "on", "--split-qkv", "on",
        "--aux-optimizador", "ademamix", "--aux-beta1", "0.9", "--aux-beta2", "0.95",
        "--aux-beta3", "0.999", "--aux-alpha", "5.0", "--aux-ademamix-warmup-frac", "0.25",
        "--qk-clip", "--qk-tau", "100.0",
        "--log-every", "100",
    ],
    "e5_full_b32_2d": [
        "--variante", "e5-soap-full-b32-ademamix2d",
        "--optimizador", "soap", "--calendario", "wsd_1sqrt", "--decay-frac", "0.35",
        "--lote", "32", "--microbatch", "16",
        "--soap-max-dim", "4096", "--soap-freq", "40",
        "--lr-2d", "0.0010", "--lr-emb", "0.00075", "--lr-1d", "0.0005",
        "--wd-2d", "0.1", "--wd-emb", "0.0", "--cautious-wd", "on", "--split-qkv", "on",
        "--aux-optimizador", "ademamix", "--aux-beta1", "0.9", "--aux-beta2", "0.95",
        "--aux-beta3", "0.999", "--aux-alpha", "5.0", "--aux-ademamix-warmup-frac", "0.25",
        "--soap-alpha", "1.5", "--soap-beta3", "0.999", "--soap-ademamix-warmup-frac", "0.25",
        "--qk-clip", "--qk-tau", "100.0",
        "--log-every", "100",
    ],
}


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def parse_eval_json(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    res = data["results"]
    out = {}
    for lang in ("es", "ca", "gl", "eu"):
        key = f"spanislm_bpb_{lang}"
        out[lang] = float(res[key]["bits_per_byte,none"])
    out["ponderado"] = sum(WEIGHTS[k] * out[k] for k in WEIGHTS)
    return out


def eval_checkpoints(out_dir: Path, skip_missing: bool = False) -> dict:
    bpb_summary = {}
    for cut in CUTS:
        ck_dir = out_dir / cut
        if not ck_dir.exists():
            if skip_missing:
                continue
            raise FileNotFoundError(f"Falta checkpoint {ck_dir}")
        dst_json = out_dir / f"results_{cut}.json"
        if not dst_json.exists():
            eval_out = out_dir / f"eval_{cut}"
            if eval_out.exists():
                shutil.rmtree(eval_out)
            run_cmd([
                sys.executable, "-m", "lm_eval",
                "--model", "hf",
                "--model_args", f"pretrained={ck_dir},prefix_token_id=1",
                "--tasks", "spanislm_bpb_heldout",
                "--include_path", str(ROOT / "evals/bpb_heldout/tasks"),
                "--batch_size", "auto",
                "--output_path", str(eval_out),
            ])
            matches = sorted(glob.glob(str(eval_out / "**" / "results_*.json"), recursive=True))
            if not matches:
                raise RuntimeError(f"No se encontró results_*.json en {eval_out}")
            shutil.copy2(matches[-1], dst_json)
            # Valida también con el agregador oficial del repo
            run_cmd([sys.executable, str(ROOT / "evals/bpb_heldout/tools/bpb_ponderado.py"), str(eval_out)])
        bpb_summary[cut] = parse_eval_json(dst_json)

    (out_dir / "bpb_minigolfo.json").write_text(json.dumps(bpb_summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== RESUMEN BPB MINIGOLFO ===", flush=True)
    for cut, vals in bpb_summary.items():
        print(
            f"  {cut}: pond={vals['ponderado']:.4f} "
            f"(ES={vals['es']:.4f}, CA={vals['ca']:.4f}, GL={vals['gl']:.4f}, EU={vals['eu']:.4f})",
            flush=True,
        )
    return bpb_summary


def main():
    ap = argparse.ArgumentParser(description="Runner autónomo EXP-02 Fase 2 (train + lm_eval v1.2)")
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--pasos", type=int, default=None, help="override pasos (solo para smoke test)")
    ap.add_argument("--solo-eval", action="store_true")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="flags adicionales para train.py")
    args = ap.parse_args()

    out_dir = args.salida.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.solo_eval:
        cmd = [
            sys.executable,
            str(ROOT / "experimentos/exp02_optimizadores/train.py"),
            "--etapa", "minigolfo",
            "--semilla", str(args.semilla),
            "--salida", str(out_dir),
            *PRESETS[args.preset],
        ]
        if args.pasos is not None:
            cmd.extend(["--pasos", str(args.pasos), "--solo-ultimo-ck"])
        if args.extra:
            cmd.extend(args.extra)
        run_cmd(cmd)

    eval_checkpoints(out_dir, skip_missing=(args.pasos is not None))


if __name__ == "__main__":
    main()
