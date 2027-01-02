"""Pack or run one private Kaggle job for the five cuts of Mega-Fusion NS5.

Packing is local. It neither uploads data nor starts a job. Each GPU runs one
cut at a time. The only persisted weights are the small fitted corrections.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from recipe import (
    CUTS,
    HERE,
    ROOT,
    TOKENIZER,
    TOKENIZER_SHA,
    phrase_file,
    source_files,
    training_file,
    verify,
)

EXAM = ROOT / "evals/bpb_heldout"
FILES = (
    "modeling_megafusion.py",
    "train_megafusion.py",
    "ngram_memory.py",
    "test_megafusion.py",
    "recipe.py",
    "flops_audit_megafusion.py",
    "evaluate.py",
    "kaggle_job.py",
    "NOTICE",
    "NOTICE-ns5",
    "NOTICE-moe128-memoria",
    "NOTICE-baciyelmo-v2",
)
# Keep the platform's CUDA-enabled torch, numpy, scipy, sklearn and pyarrow.
# The separate target below takes precedence over Kaggle's transformers 5.x.
DEPENDENCIES = [
    "lm_eval==0.4.13",
    "transformers==4.57.6",
    "datasets==4.4.2",
    "huggingface_hub==0.36.2",
    "tokenizers==0.22.2",
    "fsspec==2025.10.0",
    "dill==0.4.0",
    "multiprocess==0.70.18",
    "accelerate==1.16.0",
    "peft==0.22.0",
    "evaluate==0.4.6",
    "safetensors==0.8.0",
    "sacrebleu==2.6.0",
    "rouge_score==0.1.2",
    "sqlitedict==2.1.0",
    "word2number==1.1",
    "pytablewriter==1.2.1",
    "tabledata==1.3.5",
    "typepy==1.3.5",
    "tcolorpy==0.1.7",
    "DataProperty==1.1.1",
    "pathvalidate==3.3.1",
    "mbstrdecoder==1.1.5",
    "portalocker==4.5.0",
    "more_itertools==11.2.1",
    "xxhash==3.6.0",
]


def packed_code() -> bytes:
    # Explicit allowlist. No credentials, weights, dataset shards, exam text or training caches.
    files = [ROOT / "LICENSE", *(HERE / name for name in FILES)]
    files += [EXAM / "tools" / name for name in ("bpb_ponderado.py", "verify_bpb_heldout.py")]
    files += [EXAM / "tasks/bpb_data.py"]
    files += sorted((EXAM / "tasks").glob("spanislm_bpb_*.yaml"))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for path in files:
            info = zipfile.ZipInfo(path.relative_to(ROOT).as_posix())
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return buf.getvalue()


def pack(folder: Path, owner: str, dataset: str):
    if not re.fullmatch(r"[a-z0-9_-]+", owner):
        raise ValueError("Invalid Kaggle account name")
    folder.mkdir(parents=True, exist_ok=False)
    metadata = {
        "id": f"{owner}/mega-fusion-ns5",
        "title": "Mega Fusion NS5",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [dataset],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    payload = packed_code()
    digest = hashlib.sha256(payload).hexdigest()
    script = f"""import base64, hashlib, io, subprocess, sys, tempfile, zipfile
from pathlib import Path
src = base64.b64decode({base64.b64encode(payload).decode("ascii")!r})
if hashlib.sha256(src).hexdigest() != {digest!r}:
    raise ValueError("Corrupt code archive")
with tempfile.TemporaryDirectory(prefix="ns5-", dir="/tmp") as work:
    with zipfile.ZipFile(io.BytesIO(src)) as archive:
        archive.extractall(work)
    job = Path(work) / "experimentos/mega-fusion/kaggle_job.py"
    subprocess.run([sys.executable, "-u", str(job), "--execute"], cwd=work, check=True)
"""
    (folder / "run.py").write_text(script)
    print(f"Private script in {folder}, code SHA256 {digest}")


def copy_official_inputs(mount: Path):
    from evaluate import MANIFEST_SHA

    # Reuse only data files from the private dataset. No imported Python from that mount.
    paths = list(mount.rglob("bpb_heldout/data/bpb_es.jsonl"))
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one expanded private BPB dataset, found {len(paths)}")
    base = paths[0].parents[2]
    TOKENIZER.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(verify(base / "tokenizer/tokenizer.json", TOKENIZER_SHA), TOKENIZER)
    (EXAM / "data").mkdir(parents=True, exist_ok=True)
    manifest = verify(paths[0].with_name("manifest.json"), MANIFEST_SHA)
    shutil.copyfile(manifest, EXAM / "data/manifest.json")
    for lang in ("es", "ca", "gl", "eu"):
        name = f"bpb_{lang}.jsonl"
        shutil.copyfile(paths[0].with_name(name), EXAM / "data" / name)
    subprocess.run([sys.executable, str(EXAM / "tools/verify_bpb_heldout.py")], check=True)


def environment(lib: Path) -> dict:
    return dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(lib), str(HERE))),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        USE_TF="0",
        USE_FLAX="0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONUNBUFFERED="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HOME=str(ROOT / "hf"),
    )


def setup() -> dict:
    probe = (
        "import torch; names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())];"
        "print(torch.__version__,names);"
        "assert len(names)==2 and all('T4' in n for n in names), names"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)
    copy_official_inputs(Path("/kaggle/input"))
    lib = ROOT / "library"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-cache-dir",
            "--no-deps",
            "--target",
            str(lib),
            "--retries",
            "4",
            *DEPENDENCIES,
        ],
        check=True,
    )
    env = environment(lib)
    # Validate imports, the local HF round-trip and numerical tests before any large transfer.
    checked = (
        "from lm_eval.models.huggingface import HFLM; import torch, transformers, datasets; "
        "print('Ready',torch.__version__,transformers.__version__,datasets.__version__)"
    )
    subprocess.run([sys.executable, "-c", checked], env=env, check=True)
    subprocess.run([sys.executable, str(HERE / "test_megafusion.py")], env=env, check=True)
    for gpu in range(2):
        probe = f"from test_megafusion import check_device; print(check_device('cuda:{gpu}'))"
        subprocess.run([sys.executable, "-c", probe], env=env, check=True)
    return env


def run_logged(args: list[str], env: dict, log_file: Path, label: str):
    """Keep full errors and limit tqdm chatter in the Kaggle log."""
    last = 0.0
    with (
        log_file.open("w") as log,
        subprocess.Popen(
            args,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as process,
    ):
        for line in process.stdout:
            log.write(line)
            if not line.strip():
                continue
            if "%|" in line or "it/s]" in line or "s/it]" in line:
                if time.monotonic() - last < 30:
                    continue
                last = time.monotonic()
            print(f"[{label}] {line.rstrip()}", flush=True)
        status = process.wait()
        if status:
            raise RuntimeError(f"{label} exited with code {status}")


def run_cuts(env: dict, out: Path, cache: Path, work: Path) -> dict:
    pending = queue.Queue()
    for cut in reversed(CUTS):
        pending.put(cut)
    guard = threading.Lock()
    consumers = {cut: 1 for cut in CUTS}
    consumers["ck_075"] += 1
    errors = {}
    scores = {}
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def done_with_source(cut: str):
        with guard:
            consumers[cut] -= 1
            if consumers[cut] == 0:
                (cache / "ns5" / cut / "model.safetensors").unlink(missing_ok=True)

    def worker(gpu: int):
        local = dict(env, CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(ROOT / f"hf-{gpu}"))
        while True:
            try:
                cut = pending.get_nowait()
            except queue.Empty:
                return
            destination = work / cut
            label = f"T4-{gpu} {cut}"
            try:
                print(f"[{label}] Starting", flush=True)
                run_logged(
                    [
                        sys.executable,
                        str(HERE / "train_megafusion.py"),
                        "--cut",
                        cut,
                        "--out",
                        str(out),
                        "--device",
                        "cuda",
                        "--cache",
                        str(cache),
                        "--checkpoint",
                        str(destination),
                    ],
                    local,
                    logs / f"{cut}-fit.log",
                    label,
                )
                done_with_source(cut)
                if cut == "ck_100":
                    done_with_source("ck_075")
                run_logged(
                    [
                        sys.executable,
                        str(HERE / "evaluate.py"),
                        "--checkpoint",
                        str(destination),
                        "--out",
                        str(out),
                        "--device",
                        "cuda",
                    ],
                    local,
                    logs / f"{cut}-eval.log",
                    label,
                )
                with guard:
                    scores[cut] = json.loads((out / "eval" / cut / "score.json").read_text())
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                detail = traceback.format_exc()
                print(f"[{label}] FAILED\n{detail}", flush=True)
                with guard:
                    errors[cut] = detail
                # Both workers failing before any result usually means an
                # environment error. Preserve logs instead of consuming hours.
                if len(errors) >= 2 and not scores:
                    return
            finally:
                # Exclusively inside this job's private temporary directory.
                if destination.exists():
                    shutil.rmtree(destination)
                pending.task_done()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker, gpu) for gpu in (0, 1)]
        for future in futures:
            future.result()
    return {"complete": set(scores) == set(CUTS) and not errors, "scores": scores, "errors": errors}


def execute():
    if not (Path("/kaggle/input").is_dir() and Path("/kaggle/working").is_dir()):
        raise RuntimeError("--execute runs only inside the private Kaggle job")
    output = Path("/kaggle/working/mega-fusion")
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    report = {"complete": False}
    try:
        env = setup()
        cache = ROOT / "cache"
        # ck_100 and ck_075 share this source. Fetch once before launching the workers.
        training_file(cache)
        source_files(cache, "ck_075")
        phrase_file(cache, "ck_075")
        print(f"Free temporary GiB {shutil.disk_usage(ROOT).free / 2**30:.1f}", flush=True)
        # Keep temporary checkpoints next to the read-only phrase indices. This
        # allows both workers to hardlink the 4 GB final index without copying.
        with tempfile.TemporaryDirectory(dir=ROOT, prefix="hf-") as work:
            report = run_cuts(env, output, cache, Path(work))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        report["setup_error"] = traceback.format_exc()
        print(report["setup_error"], flush=True)
    report["wall_seconds"] = time.monotonic() - started
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    # Return the report and any completed fits even for an interrupted evaluation.
    print("COMPLETE" if report["complete"] else "INCOMPLETE, inspect run.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--pack", type=Path)
    parser.add_argument("--owner")
    parser.add_argument("--dataset")
    options = parser.parse_args()
    if options.execute:
        execute()
    elif options.owner and options.dataset:
        pack(options.pack, options.owner, options.dataset)
    else:
        parser.error("--pack requires --owner and --dataset")
