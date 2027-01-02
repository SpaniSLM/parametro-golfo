"""From the repository root, use modal run mome/modal_app.py::run_experiment."""

import json
import re
import shlex
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import modal

app = modal.App("minigolfo-mome")
volume = modal.Volume.from_name("minigolfo-mome-vol", create_if_missing=True)
VOL, CODE = Path("/vol"), Path("/code")
LOCAL = Path(__file__).resolve().parent
EVAL = CODE / "evals/bpb_heldout"
TOKENIZER = CODE / "tokenizer/spanislm-16k-baseline/tokenizer.json"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install(
        "torch==2.9.1",
        "transformers==4.57.6",
        "lm_eval[hf]==0.4.13",
        "datasets==4.4.2",
        "huggingface_hub",
        "pyarrow",
        "safetensors",
        "accelerate",
        "numpy",
    )
    .add_local_dir(LOCAL, remote_path="/code/mome", ignore=["**/__pycache__/**", "*.pyc"])
    .add_local_dir(LOCAL.parent / "evals/bpb_heldout", remote_path=str(EVAL))
    .add_local_dir(LOCAL.parent / "tokenizer/spanislm-16k-baseline", remote_path=str(TOKENIZER.parent))
)


def python(*args, capture=False, env=None):
    import os

    run_env = os.environ.copy()
    run_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if env:
        run_env.update(env)
    return subprocess.run(
        [sys.executable, *map(str, args)], cwd=CODE, check=True, text=True, capture_output=capture, env=run_env
    )


@app.function(image=image, volumes={"/vol": volume}, cpu=4, memory=8192, timeout=1800)
def prepare_data():
    sys.path.insert(0, str(CODE))
    from mome.data import SHARD, get_shard

    volume.reload()
    dest = VOL / SHARD
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        shutil.copyfile(get_shard(), tmp)
        tmp.replace(dest)
    get_shard(VOL)
    python(TOKENIZER.parent / "verify.py")
    python(EVAL / "tools/verify_bpb_heldout.py")
    volume.commit()
    return str(dest)


def evaluate(checkpoint, dest, batch):
    existing = list(dest.rglob("results_*.json"))
    if not existing:
        python(
            "-m",
            "lm_eval",
            "--model",
            "hf",
            "--model_args",
            f"pretrained={checkpoint},prefix_token_id=1,trust_remote_code=True,dtype=float32",
            "--tasks",
            "spanislm_bpb_heldout",
            "--include_path",
            EVAL / "tasks",
            "--batch_size",
            batch,
            "--output_path",
            dest,
        )
    (result,) = dest.rglob("results_*.json")
    proc = python(EVAL / "tools/bpb_ponderado.py", result, capture=True)
    scores = {}
    for line in proc.stdout.splitlines():
        key, value = line.split(":", 1)
        scores[key] = float(value)
    print(checkpoint.name, scores, flush=True)
    return scores, result


@app.function(image=image, gpu="H100", volumes={"/vol": volume}, cpu=8, memory=32768, timeout=86400)
def experiment(run_name, args, eval_batch):
    volume.reload()
    out = VOL / "runs" / run_name
    python(
        "-m",
        "mome.train",
        *args,
        "--salida",
        out,
        "--data-dir",
        VOL,
        "--tokenizer",
        TOKENIZER,
        "--device",
        "cuda",
    )
    volume.commit()
    summary = {
        "run_name": run_name,
        "training": json.loads((out / "resumen.json").read_text()),
        "scores": {},
        "results": {},
    }
    for ck in summary["training"]["checkpoints"]:
        scores, result = evaluate(out / ck, out / "eval" / ck, eval_batch)
        summary["scores"][ck] = scores
        summary["results"][ck] = str(result.relative_to(out))
        (out / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        volume.commit()
    return summary


def validate_name(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", name):
        raise ValueError("Invalid run name")


def download(name):
    validate_name(name)
    out = LOCAL.parent / "resultados/mome" / name

    def fetch(relative):
        if not (out / relative).resolve().is_relative_to(out.resolve()):
            raise ValueError("Invalid result path")
        dest = out / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"".join(volume.read_file(f"runs/{name}/{relative}")))
        return dest

    summary = json.loads(fetch("eval_summary.json").read_text())
    for path in ["log.jsonl", "resumen.json", "flops_audit.json", *summary["results"].values()]:
        fetch(path)
    print(name, summary["scores"], flush=True)
    return summary


def launch(presets, max_rows, seed, gpu_name, batch, microbatch, cuts, extra_args, eval_batch, run_name=""):
    if gpu_name not in ("H100", "H200") or not 1 <= batch <= max_rows <= 500000:
        raise ValueError("Expected H100 or H200 and valid Minigolfo batch and row counts")
    if min(microbatch, eval_batch) < 1:
        raise ValueError("Batch sizes must be positive")
    jobs = []
    prepare_data.remote()
    for preset in presets:
        name = run_name or f"{preset}-s{seed}-r{max_rows}-{uuid.uuid4().hex[:8]}"
        validate_name(name)
        args = [
            "--preset",
            preset,
            "--max-rows",
            max_rows,
            "--semilla",
            seed,
            "--cuts",
            cuts,
            "--batch",
            batch,
            "--microbatch",
            microbatch,
            *shlex.split(extra_args),
        ]
        print(f"Launching {name}", flush=True)
        jobs.append(experiment.with_options(gpu=gpu_name).spawn(name, args, eval_batch))
    return [download(job.get()["run_name"]) for job in jobs]


@app.local_entrypoint()
def run_experiment(
    preset: str = "mome_super",
    max_rows: int = 500000,
    seed: int = 101,
    gpu_name: str = "H100",
    batch: int = 128,
    microbatch: int = 8,
    cuts: str = "10,25,50,75,100",
    extra_args: str = "",
    eval_batch: int = 8,
    run_name: str = "",
):
    return launch(
        [preset], max_rows, seed, gpu_name, batch, microbatch, cuts, extra_args, eval_batch, run_name
    )[0]


@app.local_entrypoint()
def run_ablation_suite(
    max_rows: int = 50000,
    seed: int = 101,
    gpu_name: str = "H100",
    batch: int = 128,
    microbatch: int = 8,
    extra_args: str = "",
    eval_batch: int = 8,
):
    presets = [
        "baseline_ref",
        "baseline_mome",
        "baseline_mome_adamw_uniform",
        "mome_super_dense_ablation",
        "mome_super_noptr",
        "mome_super",
    ]
    return launch(presets, max_rows, seed, gpu_name, batch, microbatch, "100", extra_args, eval_batch)


@app.local_entrypoint()
def run_full_suite(
    seed: int = 101,
    gpu_name: str = "H100",
    batch: int = 128,
    microbatch: int = 8,
    extra_args: str = "",
    eval_batch: int = 8,
):
    return launch(
        ["baseline_ref", "baseline_mome", "mome_super"],
        500000,
        seed,
        gpu_name,
        batch,
        microbatch,
        "10,25,50,75,100",
        extra_args,
        eval_batch,
    )


@app.function(image=image, volumes={"/vol": volume}, cpu=4, memory=16384, timeout=3600)
def _upload_hf_remote(run_name, repo_id, hf_token):
    from huggingface_hub import HfApi

    volume.reload()
    out = VOL / "runs" / run_name
    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    commit_info = api.upload_folder(
        folder_path=str(out),
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=[
            "ck_*/*",
            "eval/**/results_*.json",
            "resumen.json",
            "flops_audit.json",
            "eval_summary.json",
            "log.jsonl",
        ],
        ignore_patterns=["resume*.pt"],
        commit_message=f"Upload Minigolfo 5 checkpoints and eval artifacts for {run_name}",
    )
    print("HF upload complete:", commit_info.oid, commit_info.commit_url, flush=True)
    return {"repo_id": repo_id, "oid": commit_info.oid, "commit_url": commit_info.commit_url}


@app.local_entrypoint()
def upload_hf(run_name: str, repo_id: str):
    validate_name(run_name)
    token_path = Path.home() / ".cache/huggingface/token"
    hf_token = token_path.read_text().strip()
    return _upload_hf_remote.remote(run_name, repo_id, hf_token)


@app.local_entrypoint()
def download_results(run_name: str):
    return download(run_name)
