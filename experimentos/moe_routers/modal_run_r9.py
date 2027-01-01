#!/usr/bin/env python3
"""Runner de Modal para verificación, benchmark y entrenamiento Minigolfo completo de r9_ternary_experts_null."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

VOL_NAME = "pg-r9-ternary-vol"
VOL_PATH = "/vol"
REMOTE_REPO = "/repo"
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path(REMOTE_REPO)

app = modal.App("pg-minigolfo-r9-ternary")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "lm_eval[hf]==0.4.13",
        "transformers>=4.57,<5",
        "datasets<4.5",
        "pyarrow",
        "huggingface_hub",
        "numpy",
    )
    .env(
        {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HOME": f"{VOL_PATH}/hf_cache",
        }
    )
)
if modal.is_local():
    image = (
        image
        .add_local_dir(str(REPO_ROOT / "experimentos" / "moe_routers"), remote_path=f"{REMOTE_REPO}/experimentos/moe_routers")
        .add_local_dir(str(REPO_ROOT / "tokenizer"), remote_path=f"{REMOTE_REPO}/tokenizer")
        .add_local_dir(str(REPO_ROOT / "evals"), remote_path=f"{REMOTE_REPO}/evals")
        .add_local_dir(str(REPO_ROOT / "tests"), remote_path=f"{REMOTE_REPO}/tests")
        .add_local_dir(str(REPO_ROOT / "baseline"), remote_path=f"{REMOTE_REPO}/baseline")
    )


def _run(cmd: list[str], cwd: str = REMOTE_REPO) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


@app.function(
    gpu="H100",
    image=image,
    volumes={VOL_PATH: vol},
    timeout=1800,
)
def verify_and_bench() -> dict:
    import json
    import shutil
    import time

    import lm_eval
    import torch
    import transformers

    os.chdir(REMOTE_REPO)
    sys.path.insert(0, f"{REMOTE_REPO}/experimentos/moe_routers")

    gpu_name = str(torch.cuda.get_device_name(0))
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(
        f"[ENV] GPU={gpu_name} ({vram_gb} GiB) | torch={torch.__version__} | "
        f"transformers={transformers.__version__} | lm_eval={lm_eval.__version__}",
        flush=True,
    )

    # 1. Verificaciones oficiales del repositorio
    _run([sys.executable, "tokenizer/spanislm-16k-baseline/verify.py"])
    _run([sys.executable, "evals/bpb_heldout/tools/verify_bpb_heldout.py"])
    _run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])

    # 2. Suite de integridad de routers MoE (incluyendo r9 ternario puro en eval y recarga HF)
    _run([sys.executable, "experimentos/moe_routers/test_integrity.py"])

    # 3. Pre-cachear dataset Minigolfo en el Volume + benchmark de 80 pasos + test de reanudación + lm_eval --limit 2
    import train as moe_train

    bench_dir = Path("/tmp/bench_r9_resume")
    if bench_dir.exists():
        shutil.rmtree(bench_dir)
    cache_dir = Path(f"{VOL_PATH}/pg_cache")

    print("\n>>> BENCH PART 1: 40 pasos (pre-cache dataset + guardar train_state.pt)", flush=True)
    moe_train.main(
        [
            "--preset", "M",
            "--router", "r9_ternary_experts_null",
            "--semilla", "101",
            "--batch", "64",
            "--microbatch", "16",
            "--pasos", "80",
            "--log-every", "20",
            "--state-every", "40",
            "--cache-dir", str(cache_dir),
            "--salida", str(bench_dir),
        ],
        on_checkpoint=vol.commit,
    )
    vol.commit()

    # Leer throughput steady-state de los últimos logs (paso 60 y 80, tras torch.compile)
    lines = [json.loads(l) for l in (bench_dir / "log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    steady_tps = [r["tok_s"] for r in lines if r["paso"] >= 40]
    avg_tps = round(sum(steady_tps) / max(len(steady_tps), 1))
    vram_peak = max(r["vram_gb"] for r in lines)
    est_hours = round((14800 * 64 * 1000) / max(avg_tps, 1) / 3600.0, 2)

    # Verificar que lm_eval --limit 2 carga y puntúa el checkpoint HF exportado
    ev_smoke = bench_dir / "eval_smoke"
    _run(
        [
            sys.executable, "-m", "lm_eval",
            "--model", "hf",
            "--model_args", f"pretrained={bench_dir / 'ck_100'},prefix_token_id=1,trust_remote_code=True,dtype=float32",
            "--tasks", "spanislm_bpb_heldout",
            "--include_path", f"{REMOTE_REPO}/evals/bpb_heldout/tasks",
            "--batch_size", "16",
            "--limit", "2",
            "--output_path", str(ev_smoke),
        ]
    )

    # Test rápido de reanudación real desde train_state.pt (paso 80 -> 80 skip train, o 40 -> 80)
    # Truncamos train_state.pt no es necesario; ejecutamos 40 pasos y luego reanudamos hasta 60
    resume_dir = Path("/tmp/bench_r9_resume2")
    if resume_dir.exists():
        shutil.rmtree(resume_dir)
    # Paso A: 20 pasos con state-every 20, luego paso B con --resume hasta 20 (y verificamos que carga y guarda)
    moe_train.main(
        [
            "--preset", "M",
            "--router", "r9_ternary_experts_null",
            "--semilla", "101",
            "--batch", "64",
            "--microbatch", "16",
            "--pasos", "20",
            "--log-every", "10",
            "--state-every", "10",
            "--no-compile",
            "--cache-dir", str(cache_dir),
            "--salida", str(resume_dir),
        ]
    )
    # Verificar que reanudar cuando step==total_steps funciona sin error
    moe_train.main(
        [
            "--preset", "M",
            "--router", "r9_ternary_experts_null",
            "--semilla", "101",
            "--batch", "64",
            "--microbatch", "16",
            "--pasos", "20",
            "--log-every", "10",
            "--resume",
            "--no-compile",
            "--cache-dir", str(cache_dir),
            "--salida", str(resume_dir),
        ]
    )

    shutil.rmtree(bench_dir, ignore_errors=True)
    shutil.rmtree(resume_dir, ignore_errors=True)

    return {
        "gpu": gpu_name,
        "vram_gb": float(vram_gb),
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "lm_eval": str(lm_eval.__version__),
        "steady_tok_s": int(avg_tps),
        "vram_peak_gb": float(vram_peak),
        "est_train_hours_h100": float(est_hours),
        "est_cost_usd_h100": round(est_hours * 3.95, 2),
    }


@app.function(
    gpu="H100",
    image=image,
    volumes={VOL_PATH: vol},
    timeout=36000,  # 10 horas (H100 ~3-4h para 14.800 pasos + 5 evals)
)
def train_full_r9(pasos: int = 14800, gpu_label: str = "H100") -> dict:
    import datetime
    import json

    os.chdir(REMOTE_REPO)
    sys.path.insert(0, f"{REMOTE_REPO}/experimentos/moe_routers")
    import train as moe_train

    out_base = Path(f"{VOL_PATH}/resultados/moe_full_M")
    run_dir = out_base / "r9_ternary_experts_null"
    cache_dir = Path(f"{VOL_PATH}/pg_cache")
    done_flag = out_base / "r9_ternary_experts_null.done"
    log_file = out_base / "r9_ternary_experts_null.log"
    out_base.mkdir(parents=True, exist_ok=True)

    class Tee:
        def __init__(self, stream, fp):
            self.stream = stream
            self.fp = fp

        def write(self, data):
            self.stream.write(data)
            self.fp.write(data)

        def flush(self):
            self.stream.flush()
            self.fp.flush()

    orig_out, orig_err = sys.stdout, sys.stderr
    with open(log_file, "a", encoding="utf-8") as lfp:
        sys.stdout = Tee(orig_out, lfp)
        sys.stderr = Tee(orig_err, lfp)
        try:
            print(
                f"=== START FULL r9_ternary_experts_null (preset=M, pasos={pasos}, gpu={gpu_label}) "
                f"{datetime.datetime.now(datetime.timezone.utc).isoformat()} ===",
                flush=True,
            )
            def _commit():
                lfp.flush()
                vol.commit()

            moe_train.main(
                [
                    "--preset", "M",
                    "--router", "r9_ternary_experts_null",
                    "--semilla", "101",
                    "--batch", "64",
                    "--microbatch", "16",
                    "--pasos", str(pasos),
                    "--log-every", "100",
                    "--eval-all-cuts",
                    "--eval-batch", "16",
                    "--resume",
                    "--state-every", "500",
                    "--cache-dir", str(cache_dir),
                    "--salida", str(run_dir),
                ],
                on_checkpoint=_commit,
            )
            done_flag.write_text(
                f"DONE {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n",
                encoding="utf-8",
            )
            print(
                f"=== DONE FULL r9_ternary_experts_null {datetime.datetime.now(datetime.timezone.utc).isoformat()} ===",
                flush=True,
            )
            _commit()
        finally:
            sys.stdout = orig_out
            sys.stderr = orig_err

    resumen = json.loads((run_dir / "resumen.json").read_text(encoding="utf-8"))
    return {
        "status": "DONE",
        "horas_gpu": float(resumen.get("horas_gpu", 0.0)),
        "tok_s_medio": int(resumen.get("tok_s_medio", 0)),
        "vram_max_gb": float(resumen.get("vram_max_gb", 0.0)),
        "eval_summary": dict(resumen.get("eval_summary", {})),
    }


@app.local_entrypoint()
def main(mode: str = "verify", pasos: int = 14800):
    if mode == "verify":
        res = verify_and_bench.remote()
        print("VERIFY_AND_BENCH_OK:", res)
    elif mode == "train":
        res = train_full_r9.remote(pasos=pasos)
        print("TRAIN_FULL_OK:", res)
    else:
        raise ValueError(f"Modo desconocido: {mode}. Usa 'verify' o 'train'.")
