"""From the repository root, use modal run tlm/modal_app.py::prepare_data,
::run_experiment --preset baseline_tlm --gpu-name H100, ::run_taper_sweep,
or ::run_full_suite --include-uniform. All entrypoints prepare the cache.
"""
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import modal

app = modal.App("minigolfo-tlm")
volume = modal.Volume.from_name("minigolfo-tlm-vol", create_if_missing=True)
VOL = Path("/vol")
CODE = Path("/code")
LOCAL = Path(__file__).resolve().parent
EVAL = VOL / "evals/bpb_heldout"
TOKENIZER = VOL / "tokenizer/spanislm-16k-baseline/tokenizer.json"
CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
VALID_PRESETS = (
    "baseline_tlm", "baseline_uniform",
    "tlm_gated_16l", "tlm_gated_16l_uniform",
    "tlm_v2_16l", "tlm_v2_16l_uniform",
    "tlm_moe_16l", "tlm_moe_16l_uniform",
)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install("torch==2.9.1", "transformers==4.57.6", "lm_eval[hf]==0.4.13",
                 "datasets==4.4.2", "pyarrow>=17", "accelerate>=1.2", "numpy>=1.26")
    .add_local_dir(LOCAL, remote_path="/code/tlm", ignore=["**/__pycache__/**", "*.pyc"])
    .add_local_dir(LOCAL.parent / "evals/bpb_heldout", remote_path="/code/evals/bpb_heldout")
    .add_local_dir(LOCAL.parent / "tokenizer/spanislm-16k-baseline",
                   remote_path="/code/tokenizer/spanislm-16k-baseline")
)


def python(*args, capture=False, env=None):
    return subprocess.run([sys.executable, *map(str, args)], cwd=CODE, check=True,
                          text=True, capture_output=capture, env=env)


@app.function(image=image, volumes={"/vol": volume}, cpu=4, memory=8192, timeout=1800)
def prepare_data():
    sys.path.insert(0, str(CODE))
    from tlm.data import SHARD, get_shard

    volume.reload()
    shard = VOL / SHARD
    if not shard.exists():
        tmp = shard.with_suffix(".tmp")
        shutil.copyfile(get_shard(), tmp)
        tmp.replace(shard)
    get_shard(shard)
    # Use the exact version from this checkout, including the frozen manifest.
    for directory in (EVAL, TOKENIZER.parent):
        shutil.copytree(CODE / directory.relative_to(VOL), directory, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    python(TOKENIZER.parent / "verify.py")
    python(EVAL / "tools/verify_bpb_heldout.py")
    volume.commit()
    return str(shard)


def evaluate(checkpoint, dest, env=None):
    python("-m", "lm_eval", "--model", "hf", "--model_args",
           f"pretrained={checkpoint},prefix_token_id=1,trust_remote_code=True,dtype=float32",
           "--include_path", EVAL / "tasks", "--tasks", "spanislm_bpb_heldout",
           "--batch_size", 16, "--output_path", dest, env=env)
    results, = dest.rglob("results_*.json")
    proc = python(EVAL / "tools/bpb_ponderado.py", results, capture=True, env=env)
    (dest / "bpb.txt").write_text(proc.stdout)
    scores = {}
    for line in proc.stdout.splitlines():
        key, value = line.split(":", 1)
        scores[key] = float(value)
    print(checkpoint.name, scores, flush=True)
    return scores, results


def _check_grouped_mm_on_gpu():
    """Verify _grouped_swiglu forward+backward parity with _sorted_swiglu on this GPU."""
    sys.path.insert(0, str(CODE))
    import torch
    from tlm.modeling_tlm import _grouped_swiglu, _sorted_swiglu

    if not (torch.cuda.is_available() and hasattr(torch, "_grouped_mm")
            and torch.cuda.get_device_capability()[0] >= 9):
        return False
    try:
        torch.manual_seed(0)
        x = torch.randn(96, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        counts = torch.tensor([0, 17, 32, 47], device="cuda", dtype=torch.long)
        g = torch.randn(4, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        u = torch.randn(4, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        d = torch.randn(4, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y1 = _grouped_swiglu(x, counts, g, u, d)
        y1.float().sum().backward()
        gx1, gg1 = x.grad.detach().clone(), g.grad.detach().clone()
        x.grad = g.grad = u.grad = d.grad = None
        y2 = _sorted_swiglu(x, counts.tolist(), g, u, d)
        y2.float().sum().backward()
        ok = (torch.allclose(y1, y2, atol=2e-1, rtol=5e-2)
              and torch.allclose(gx1, x.grad, atol=5e-1, rtol=1e-1)
              and torch.allclose(gg1, g.grad, atol=5e-1, rtol=1e-1))
        print(f"Pre-flight _grouped_mm check on {torch.cuda.get_device_name()}: ok={ok}", flush=True)
        return ok
    except Exception as exc:
        print(f"Pre-flight _grouped_mm disabled ({type(exc).__name__}: {exc})", flush=True)
        return False


@app.function(image=image, volumes={"/vol": volume}, gpu="H100", cpu=8, memory=32768, timeout=21600)
def experiment(preset, schedule, taper_start, taper_end, seed, pasos, batch, run_name,
               reverse=False, microbatch=32, ema_decay=0.0, moe_count_schedule="",
               moe_count_start=1.5, moe_count_end=0.5, extra_args=()):
    volume.reload()
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if preset.startswith("tlm_moe") and not _check_grouped_mm_on_gpu():
        env["TLM_DISABLE_GROUPED_MM"] = "1"
    out = VOL / "runs" / run_name
    cmd = ["-m", "tlm.train", "--preset", preset, "--taper-start", taper_start,
           "--taper-end", taper_end, "--semilla", seed, "--batch", batch,
           "--microbatch", microbatch, "--salida", out, "--data-path", VOL,
           "--tokenizer", TOKENIZER, "--device", "cuda"]
    if schedule:
        cmd.extend(["--schedule", schedule])
    if reverse:
        cmd.append("--reverse")
    if ema_decay:
        cmd.extend(["--ema-decay", ema_decay])
    if preset.startswith("tlm_moe"):
        if moe_count_schedule:
            cmd.extend(["--moe-count-schedule", moe_count_schedule])
        cmd.extend(["--moe-count-start", moe_count_start, "--moe-count-end", moe_count_end])
    if pasos:
        cmd.extend(["--pasos", pasos])
    cmd.extend(extra_args)
    python(*cmd, env=env)
    volume.commit()
    summary = {"run_name": run_name, "training": json.loads((out / "resumen.json").read_text()),
               "scores": {}, "novelty": {}, "results": {}}
    for ck in CUTS:
        dest = out / "eval" / ck
        scores, result = evaluate(out / ck, dest, env=env)
        summary["scores"][ck] = scores
        summary["results"][ck] = str(result.relative_to(out))
        novelty = dest / "novelty.json"
        python("-m", "tlm.novelty", out / ck, "--data-path", VOL, "--output", novelty, env=env)
        summary["novelty"][ck] = json.loads(novelty.read_text())
        volume.commit()
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    volume.commit()
    return summary


def launch(preset, schedule, start, end, seed, pasos, gpu_name, batch=128, *,
           reverse=False, microbatch=32, ema_decay=0.0, moe_count_schedule="",
           moe_count_start=1.5, moe_count_end=0.5, run_name=""):
    if gpu_name not in ("H100", "H200"):
        raise ValueError("Choose H100 or H200")
    if pasos < 0 or pasos * batch > 499_968:
        raise ValueError("Invalid training length or validation overlap")
    if preset not in VALID_PRESETS:
        raise ValueError("Invalid preset")
    if schedule not in ("", "uniform", "linear", "cosine", "sigmoid"):
        raise ValueError("Invalid schedule")
    name = run_name or f"{preset}-{schedule or 'default'}-{start}-{end}{'-rev' if reverse else ''}-s{seed}-p{pasos}-{uuid.uuid4().hex[:8]}"
    return experiment.with_options(gpu=gpu_name).spawn(
        preset, schedule, start, end, seed, pasos, batch, name,
        reverse=reverse, microbatch=microbatch, ema_decay=ema_decay,
        moe_count_schedule=moe_count_schedule, moe_count_start=moe_count_start,
        moe_count_end=moe_count_end)


def collect(jobs):
    summaries = []
    for job in jobs:
        summary = job.get()
        summaries.append(summary)
        name = summary["run_name"]
        out = LOCAL.parent / "resultados/tlm" / name
        files = ["eval_summary.json", "resumen.json", "flops_audit.json", "log.jsonl",
                 *summary["results"].values(),
                 *(f"eval/{ck}/bpb.txt" for ck in CUTS),
                 *(f"eval/{ck}/novelty.json" for ck in CUTS)]
        for relative in files:
            dest = out / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"".join(volume.read_file(f"runs/{name}/{relative}")))
    print(f"{'run':80} {'tokens':>10} " + " ".join(f"{ck:>8}" for ck in CUTS) + "   Δ1.1688")
    for s in sorted(summaries, key=lambda x: x["scores"]["ck_100"]["ponderado"]):
        scores = [s["scores"][ck]["ponderado"] for ck in CUTS]
        print(f"{s['run_name']:80} {s['training']['tokens']:10d} " +
              " ".join(f"{score:8.4f}" for score in scores) + f" {scores[-1] - 1.1688:+9.4f}")
    return summaries


@app.local_entrypoint()
def run_experiment(preset: str = "tlm_gated_16l", schedule: str = "", taper_start: float = 1.5,
                   taper_end: float = 0.5, seed: int = 101, pasos: int = 0, gpu_name: str = "H100",
                   reverse: bool = False, microbatch: int = 32, ema_decay: float = 0.0,
                   moe_count_schedule: str = "", moe_count_start: float = 1.5,
                   moe_count_end: float = 0.5, run_name: str = ""):
    prepare_data.remote()
    return collect([launch(preset, schedule, taper_start, taper_end, seed, pasos, gpu_name,
                           reverse=reverse, microbatch=microbatch, ema_decay=ema_decay,
                           moe_count_schedule=moe_count_schedule, moe_count_start=moe_count_start,
                           moe_count_end=moe_count_end, run_name=run_name)])[0]


@app.local_entrypoint()
def run_taper_sweep(preset: str = "baseline_tlm", seed: int = 101, gpu_name: str = "H100"):
    prepare_data.remote()
    variants = [("uniform", 1.0), ("linear", 1.5), ("cosine", 1.375),
                ("cosine", 1.5), ("cosine", 1.625)]
    # Exactly 125,000 rows, with equal batch sizes for every treatment.
    return collect([launch(preset, schedule, start, 2 - start, seed, 1000, gpu_name, batch=125)
                    for schedule, start in variants])


@app.local_entrypoint()
def run_full_suite(seed: int = 101, gpu_name: str = "H100", include_uniform: bool = False):
    prepare_data.remote()
    presets = ["baseline_tlm", "tlm_gated_16l"]
    if include_uniform:
        presets.append("baseline_uniform")
    return collect([launch(preset, "", 1.5, 0.5, seed, 0, gpu_name) for preset in presets])
