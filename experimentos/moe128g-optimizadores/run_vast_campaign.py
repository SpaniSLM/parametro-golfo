#!/usr/bin/env python3
"""Remote campaign runner for Vast.ai: environment check, smoke tests, M1 -> M2 training,
official lm-eval 0.4.13 FP32 evaluations, PR #149 ck_100 causality verification, and
comparison against published M0 official JSONs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent

# Official published M0 reference (Neorichi/parametro-golfo PR #212, seed 101, H200 NVL, EMA)
M0_OFFICIAL_S101 = {
    "ck_010": {"es": 1.0614728490332326, "ca": 1.1845217788247098, "gl": 1.2380695445499605, "eu": 1.353074526367375},
    "ck_025": {"es": 0.952218712755758, "ca": 1.0504536105054683, "gl": 1.109190945859548, "eu": 1.206184174611465},
    "ck_050": {"es": 0.9044715948181566, "ca": 0.9903560449705717, "gl": 1.049616664392498, "eu": 1.1362891577890024},
    "ck_075": {"es": 0.8808267700738257, "ca": 0.9578114406872724, "gl": 1.0162271658002344, "eu": 1.0969710961771044},
    "ck_100": {"es": 0.8665618443813697, "ca": 0.9381266561389473, "gl": 0.9974606217629878, "eu": 1.0736885209856961},
}
PESOS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}


def weighted_bpb(d: dict[str, float]) -> float:
    return sum(PESOS[k] * d[k] for k in PESOS)


def run_cmd(cmd: list[str], cwd: Path = REPO_ROOT, log_file: Path | None = None) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(f"\n=== CMD: {' '.join(cmd)} ===\n")
            f.flush()
            proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                f.write(line)
                f.flush()
            rc = proc.wait()
            if rc != 0:
                raise subprocess.CalledProcessError(rc, cmd)
    else:
        subprocess.run(cmd, cwd=str(cwd), check=True)


def eval_checkpoint(ck_dir: Path, eval_out: Path, batch_size: str = "auto") -> dict:
    existing = list(eval_out.rglob("results_*.json")) if eval_out.is_dir() else []
    if not existing:
        eval_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "lm_eval",
            "--model", "hf",
            "--model_args", f"pretrained={ck_dir},prefix_token_id=1,trust_remote_code=True,dtype=float32",
            "--tasks", "spanislm_bpb_heldout",
            "--include_path", str(REPO_ROOT / "evals/bpb_heldout/tasks"),
            "--batch_size", batch_size,
            "--output_path", str(eval_out),
        ]
        run_cmd(cmd, cwd=REPO_ROOT, log_file=eval_out / "lm_eval.log")
    # Validate with official bpb_ponderado.py
    val_cmd = [sys.executable, str(REPO_ROOT / "evals/bpb_heldout/tools/bpb_ponderado.py"), str(eval_out)]
    res = subprocess.run(val_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    print(f"[bpb_ponderado {ck_dir.name}]\n{res.stdout.strip()}", flush=True)
    json_files = list(eval_out.rglob("results_*.json"))
    assert len(json_files) == 1, f"Expected 1 results_*.json in {eval_out}, got {json_files}"
    data = json.loads(json_files[0].read_text(encoding="utf-8"))
    langs = {lang: float(data["results"][f"spanislm_bpb_{lang}"]["bits_per_byte,none"]) for lang in PESOS}
    langs["ponderado"] = weighted_bpb(langs)
    langs["lm_eval_version"] = data.get("lm_eval_version")
    langs["json_path"] = str(json_files[0])
    return langs


def check_pr149_checkpoint(ck_dir: Path) -> dict:
    """Verify PR #149 future causality, batch independence, and logsumexp error on exported ck_100 in FP32."""
    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(ck_dir, trust_remote_code=True, torch_dtype=torch.float32).to(device).eval()
    torch.manual_seed(149)
    seq_a = torch.randint(2, model.config.vocab_size, (2, 64), device=device)
    seq_b = seq_a.clone()
    seq_b[:, 32:] = torch.randint(2, model.config.vocab_size, (2, 32), device=device)
    with torch.no_grad():
        la = model(seq_a).logits
        lb = model(seq_b).logits
        l_b1 = model(seq_a[:1]).logits
    future_diff = float((la[:, :32] - lb[:, :32]).abs().max().item())
    batch_diff = float((la[:1] - l_b1).abs().max().item())
    lse_err = float(la.logsumexp(dim=-1).abs().max().item())
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    out = {
        "future_diff": future_diff,
        "batch_diff": batch_diff,
        "logsumexp_err": lse_err,
        "passed": future_diff < 1e-5 and batch_diff < 1e-4 and lse_err < 1e-5,
    }
    print(f"[PR #149 {ck_dir}] {json.dumps(out)}", flush=True)
    return out


def eval_run(run_dir: Path, eval_root: Path, batch_size: str = "auto") -> dict:
    cuts = ["ck_010", "ck_025", "ck_050", "ck_075", "ck_100", "ck_100_raw"]
    results = {}
    for ck in cuts:
        ck_dir = run_dir / ck
        if ck_dir.is_dir():
            results[ck] = eval_checkpoint(ck_dir, eval_root / ck, batch_size=batch_size)
    if (run_dir / "ck_100").is_dir():
        results["pr149_ck_100"] = check_pr149_checkpoint(run_dir / "ck_100")
    summary_file = eval_root / "eval_summary.json"
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def main():
    ap = argparse.ArgumentParser(description="Vast.ai MoE-128g M1 -> M2 campaign orchestrator")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--phase", choices=("smoke", "m1", "m2", "eval_m1", "eval_m2", "all"), required=True)
    ap.add_argument("--eval-batch", type=str, default="auto")
    ap.add_argument("--smoke-steps", type=int, default=25)
    args = ap.parse_args()

    train_py = str(SCRIPT_DIR / "train_w7.py")
    common = [
        "--cache-dir", str(args.cache_dir),
        "--preset", "alberti_v4_b_moe128g",
        "--seed", "101",
        "--max-rows", "765000",
        "--wrap-rows", "500000",
        "--batch", "64",
        "--micro", "32",
        "--cuts", "10,25,50,75,100",
        "--save-raw-ck100",
        "--ema-rate", "0.0020",
    ]

    if args.phase in ("smoke",):
        # 1) Integrity test on GPU
        run_cmd([sys.executable, str(SCRIPT_DIR / "test_integrity_w7.py")])
        # 2) Short smoke test of M0 control (10 steps), M1 (25 steps), M2 (25 steps crossing QR at step 20)
        for name, extra, nsteps in [
            ("smoke_m0", ["--opt-2d", "normuon", "--ademamix"], 10),
            ("smoke_m1", ["--opt-2d", "normuon"], args.smoke_steps),
            (
                "smoke_m2",
                [
                    "--opt-2d", "soap", "--ademamix",
                    "--lr-soap", "0.0014", "--wd-soap", "0.025",
                    "--soap-beta1", "0.95", "--soap-beta2", "0.95",
                    "--soap-shampoo-beta", "0.95", "--soap-freq", "20", "--soap-max-dim", "4096",
                ],
                args.smoke_steps,
            ),
        ]:
            out_d = args.out_root / name
            run_cmd(
                [sys.executable, train_py, "--out", str(out_d), *common, *extra, "--stop-after-step", str(nsteps)],
                log_file=out_d / "stdout.log",
            )
        return

    if args.phase in ("m1", "all"):
        out_m1 = args.out_root / "m1_no_ademamix_s101"
        run_cmd(
            [sys.executable, train_py, "--out", str(out_m1), *common, "--opt-2d", "normuon"],
            log_file=out_m1 / "stdout.log",
        )
        eval_run(out_m1, args.out_root / "eval_m1_s101", batch_size=args.eval_batch)

    if args.phase == "eval_m1":
        eval_run(args.out_root / "m1_no_ademamix_s101", args.out_root / "eval_m1_s101", batch_size=args.eval_batch)

    if args.phase in ("m2", "all"):
        out_m2 = args.out_root / "m2_soap2d_s101"
        run_cmd(
            [
                sys.executable, train_py, "--out", str(out_m2), *common,
                "--opt-2d", "soap", "--ademamix",
                "--lr-soap", "0.0014", "--wd-soap", "0.025",
                "--soap-beta1", "0.95", "--soap-beta2", "0.95",
                "--soap-shampoo-beta", "0.95", "--soap-freq", "20", "--soap-max-dim", "4096",
            ],
            log_file=out_m2 / "stdout.log",
        )
        eval_run(out_m2, args.out_root / "eval_m2_s101", batch_size=args.eval_batch)

    if args.phase == "eval_m2":
        eval_run(args.out_root / "m2_soap2d_s101", args.out_root / "eval_m2_s101", batch_size=args.eval_batch)

    # Write combined comparison JSON if both/either exist
    comp = {
        "m0_official_s101": {
            ck: {**vals, "ponderado": round(weighted_bpb(vals), 6)} for ck, vals in M0_OFFICIAL_S101.items()
        }
    }
    for tag, d in (("m1_s101", args.out_root / "eval_m1_s101"), ("m2_s101", args.out_root / "eval_m2_s101")):
        sf = d / "eval_summary.json"
        if sf.is_file():
            comp[tag] = json.loads(sf.read_text(encoding="utf-8"))
    (args.out_root / "campaign_comparison.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    print("\n=== CAMPAIGN COMPARISON WRITTEN ===", flush=True)


if __name__ == "__main__":
    main()
