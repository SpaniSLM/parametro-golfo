import base64
import concurrent.futures
import hashlib
import io
import json
import re
import secrets
import sys
import time
import zipfile
from pathlib import Path

import httpx
import huggingface_hub as hf

HERE = Path(__file__).parent.resolve()
DEST = HERE.parent / "resultados/kan_v3"
PILOT = "pilot" in sys.argv
if PILOT:
    DEST = DEST / "pilot"
CACHE = DEST / ".private"
PORT = 8321


def pack():
    required = {}
    for root in ("tokenizer/spanislm-16k-baseline", "evals/bpb_heldout"):
        if PILOT and root.startswith("evals"):
            continue
        for p in Path(root).rglob("*"):
            if (
                p.is_file()
                and "__pycache__" not in p.parts
                and p.suffix in (".py", ".json", ".jsonl", ".yaml")
            ):
                required[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("required.json", json.dumps(required))
        for n in ("server.py", "get_data.py"):
            z.write(HERE / n, n)
        for n in ("model.py", "train.py", "audit.py", "requirements.txt"):
            z.write("kan_v3/" + n)
        if PILOT:
            z.write("kan_v3/pilot.py")
            for n in ("model.py", "train.py", "audit.py"):
                z.write("kan_v2/" + n)
    return base64.b64encode(data.getvalue()).decode()


def launch():
    DEST.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(32)
    CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
    job = hf.run_job(
        image="pytorch/pytorch:2.16.0-cuda13.2-cudnn9-devel",
        command=["python", "-u", "-c", (HERE / "bootstrap.py").read_text()],
        env={
            "PAYLOAD": pack(),
            "PILOT": str(int(PILOT)),
            "OMP_NUM_THREADS": "4",
            "PIP_BREAK_SYSTEM_PACKAGES": "1",
            "TRITON_DEFAULT_FP_FUSION": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            "TORCHINDUCTOR_COMPILE_THREADS": "6",
        },
        secrets={"TRANSFER_KEY": key},
        flavor="h200",
        timeout=1200 if PILOT else 6500,
        attempts=1,
        name="kan-v3-pilot" if PILOT else "kan-v3-s101",
        expose=[PORT],
        namespace="EduardGM",
    )
    print(job.id, job.url, job.status.stage, job.expose, job.expose_public, flush=True)
    path = CACHE / job.id
    path.touch(mode=0o600, exist_ok=False)
    path.write_text(key)
    (DEST / "job-id").write_text(job.id)
    return job.id


def digest(p):
    with p.open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def collect(jid):
    assert re.fullmatch("[a-f0-9]{24}", jid)
    key = (CACHE / jid).read_text()
    dest = DEST
    dest.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(
        base_url=f"https://{jid}--{PORT}.hf.jobs",
        headers={"Authorization": "Bearer " + hf.get_token(), "X-Transfer-Key": key},
        timeout=60,
        follow_redirects=False,
    )

    def get(path):
        r = client.get(path)
        r.raise_for_status()
        return r.content

    def load(name, pair, block):
        size, sha = pair
        assert re.fullmatch("[a-f0-9]{64}", sha)
        p = dest / name
        assert p.resolve().is_relative_to(dest.resolve()) and not p.is_symlink()
        if p.exists() and p.stat().st_size == size and digest(p) == sha:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name("." + p.name + ".part")

        def chunk(i):
            for retries in range(5):
                try:
                    val = get("/block/" + sha + "/" + str(i))
                    # An appended log may already include a newer step. Verify the indexed prefix.
                    if name == "s101/log.jsonl":
                        val = val[: size - i * block]
                    if len(val) != min(size - i * block, block):
                        raise ValueError("chunk size")
                    return val
                except Exception:
                    if retries == 4:
                        raise
                    time.sleep(2**retries)

        with tmp.open("wb") as f:
            if size > 1e6:
                print("downloading", name, size, flush=True)
            if size > block:
                with concurrent.futures.ThreadPoolExecutor(20) as pool:
                    for part in (
                        pool.map(
                            chunk, range((size + block - 1) // block), buffersize=6
                        )
                        if sys.version_info >= (3, 14)
                        else pool.map(chunk, range((size + block - 1) // block))
                    ):
                        f.write(part)
            elif size:
                f.write(chunk(0))
        if digest(tmp) != sha:
            raise ValueError(f"checksum {name}")
        tmp.replace(p)
        if size > 1e6 or "results_" in name or p.name == "resumen.json":
            print("verified", name, sha, flush=True)

    prev = {}
    stage = None
    last_progress = None
    errors = 0
    while True:
        try:
            index = json.loads(get("/index"))
            if index["stage"] != stage:
                stage = index["stage"]
                print("stage", stage, time.asctime(), flush=True)
            files = index["files"]
            for name, pair in sorted(files.items(), key=lambda x: x[1][0]):
                if prev.get(name) == pair:
                    continue
                load(name, pair, index["block"])
                prev[name] = pair
            if (dest / "s101/log.jsonl").is_file():
                lines = (dest / "s101/log.jsonl").read_text().splitlines()
                if lines and lines[-1] != last_progress:
                    last_progress = lines[-1]
                    print(last_progress, flush=True)
            if index["done"]:
                for name, pair in files.items():
                    if digest(dest / name) != pair[1]:
                        raise ValueError(name)
                (DEST / ("manifest-" + jid + ".json")).write_text(
                    json.dumps(index, indent=2)
                )
                print("ALL VERIFIED", len(files), stage, flush=True)
                client.post("/confirm").raise_for_status()
                return
            errors = 0
            time.sleep(7 if stage == "train" else 3)
        except (httpx.HTTPError, OSError, ValueError) as e:
            errors += 1
            if errors in (1, 3) or errors % 6 == 0:
                print("retry", type(e).__name__, str(e)[:230], flush=True)
                try:
                    job = hf.inspect_job(job_id=jid, namespace="EduardGM")
                    print("HF", job.status.stage, flush=True)
                    if job.status.stage in (
                        "COMPLETED",
                        "ERROR",
                        "FAILED",
                        "CANCELED",
                        "DELETED",
                    ):
                        return
                except Exception as exc:  # noqa: BLE001 - optional Hub status during a transfer retry
                    print("status unavailable", type(exc).__name__, flush=True)
            time.sleep(min(2 + errors, 5))


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        print(len(pack()))
    elif sys.argv[1] == "launch":
        if (DEST / "job-id").exists():
            raise ValueError("Ya se ha enviado un trabajo")
        collect(launch())
    elif sys.argv[1] == "collect":
        collect((DEST / "job-id").read_text().strip())
    elif sys.argv[1] == "status":
        jid = (DEST / "job-id").read_text().strip()
        job = hf.inspect_job(job_id=jid, namespace="EduardGM")
        print(job.status.stage, job.started_at, job.finished_at, job.status.message)
        for x in hf.fetch_job_logs(
            job_id=jid,
            namespace="EduardGM",
            tail=int(sys.argv[2]) if len(sys.argv) > 2 else 8,
        ):
            print(x[:500])
