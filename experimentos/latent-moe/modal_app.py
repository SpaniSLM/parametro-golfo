"""Modal Minigolfo runner adapted from Iznardo's alberti-v3 (PR #159).

From the repository root, use modal run experimentos/latent-moe/modal_app.py
with one of the following suffixes:
    ::prepare_data
    ::run_ablation --max-rows 50000
    ::run_full --preset stable_latentmoe_pp_full
    ::download_results --run-name full_stable_latentmoe_pp_full_s101
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("minigolfo-latentmoe")
vol = modal.Volume.from_name("minigolfo-latentmoe", create_if_missing=True)
LOCAL = Path(__file__).resolve().parent
ROOT = LOCAL.parent.parent
CODE = Path("/project/experimentos/latent-moe")
CACHE = Path("/vol/cache")
EVAL = CACHE / "evals/bpb_heldout"
RUNS = Path("/vol/runs")
PRESETS = (
    "alberti_v3",
    "latentmoe_a4",
    "latentmoe_a25",
    "latentmoe_a2",
    "stable_v2_fixed",
    "latentmoe_pp_e4",
    "latentmoe_pp_e1",
    "latentmoe_pp_e1e4",
    "stable_latentmoe_pp_full",
)
CUTS = (10, 25, 50, 75, 100)

image_fast = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.9.0", "transformers==4.57.6", "lm_eval[hf]==0.4.13",
        "datasets==4.4.2", "pyarrow>=17", "safetensors", "accelerate", "numpy",
    )
    .add_local_dir(ROOT / "evals/bpb_heldout", "/project/evals/bpb_heldout", ignore=["**/__pycache__/**"])
    .add_local_file(ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json",
                    "/project/tokenizer/spanislm-16k-baseline/tokenizer.json")
)
for filename in ("modeling_latentmoe.py", "optim_latentmoe.py", "train_latentmoe.py", "flops_audit.py"):
    image_fast = image_fast.add_local_file(LOCAL / filename, str(CODE / filename))


@app.function(image=image_fast, volumes={"/vol": vol}, cpu=4, memory=16384, timeout=3600)
def prepare_remote():
    vol.reload()
    sys.path.insert(0, str(CODE))
    from train_latentmoe import ensure_shard_cache, ensure_tokenizer, ensure_val_proxy

    tok = ensure_tokenizer(CACHE)
    _, _, _, rows = ensure_shard_cache(CACHE)
    if rows != 500_000:
        raise ValueError(f"Unexpected shard 0 length {rows}")
    vol.commit()
    proxy = ensure_val_proxy(CACHE, tok)
    # Use this checkout's frozen exam and scoring script, never a moving branch.
    shutil.copytree("/project/evals/bpb_heldout", EVAL, dirs_exist_ok=True)
    version = json.loads((EVAL / "data/manifest.json").read_text())["version"]
    if version.split("-")[0] != "v1.2":
        raise ValueError(f"Expected BPB v1.2, got {version}")
    subprocess.run([sys.executable, str(EVAL / "tools/verify_bpb_heldout.py")], check=True)
    vol.commit()
    return dict(train_rows=rows, proxy_rows=len(proxy["tokens"]), exam=version)


def official_eval(out: Path, ck: str):
    target = out / "eval_bpb" / ck
    target.mkdir(parents=True, exist_ok=True)
    results = list(target.rglob("results_*.json"))
    if not results:
        subprocess.run([
            sys.executable, "-m", "lm_eval", "--model", "hf",
            "--model_args", f"pretrained={out / ck},prefix_token_id=1,trust_remote_code=True,dtype=float32",
            "--tasks", "spanislm_bpb_heldout", "--include_path", str(EVAL / "tasks"),
            "--batch_size", "32", "--output_path", str(target),
        ], check=True)
        results = list(target.rglob("results_*.json"))
    if len(results) != 1:
        raise RuntimeError(f"Expected a single lm-eval result under {target}, found {results}")
    result = results[0]
    proc = subprocess.run([sys.executable, str(EVAL / "tools/bpb_ponderado.py"), str(result)],
                          text=True, capture_output=True, check=True)
    scores = {k.strip(): float(v) for k, v in (line.split(":", 1) for line in proc.stdout.splitlines())}
    return {**scores, "results_json": str(result.relative_to(out))}


def write_sha256sums(out: Path):
    lines = []
    for p in sorted(out.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS" or "_resume" in p.parts:
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {p.relative_to(out)}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


@app.function(image=image_fast, volumes={"/vol": vol}, gpu=["B200", "H200"], cpu=8,
              memory=32768, timeout=24 * 3600, max_containers=4)
def train_remote(preset: str, rows: int, seed: int, micro: int, batch: int = 50):
    import torch

    vol.reload()
    sys.path.insert(0, str(CODE))
    import modeling_latentmoe as model

    if model._grouped_mm_fn() is None or torch.cuda.get_device_capability()[0] < 9:
        raise RuntimeError("This runner requires BF16 grouped_mm on Hopper or Blackwell")
    if preset not in PRESETS or rows not in (50_000, 75_000, 100_000, 500_000) or micro <= 0 or batch % micro:
        raise ValueError("Check preset, rows, batch and microbatch (must divide batch)")
    print(torch.cuda.get_device_name(), torch.__version__, model._grouped_mm_fn(), flush=True)

    # Quick CUDA SM90/SM100 grouped_mm BF16 parity check on the exact preset architecture before step 1.
    torch.manual_seed(17)
    cfg_t = model.make_preset_config(preset)
    cfg_t.update(dict(
        vocab_size=256, hidden_size=128, num_hidden_layers=2, moe_layers=(0, 1),
        attn_dim=64, head_dim=32, num_kv_heads=2, pointer=16, pointer_heads=1,
        lex_v4_tables=0, rosa_layer0=False, rosa_mid_canon=False, canon_kernel=4,
        moe_latent_dim=32, moe_experts=16, moe_topk=4, moe_expert_dim=32, moe_shared_dim=64,
        max_position_embeddings=64,
    ))
    blk = model.LatentMoEBlock(cfg_t, 1).cuda().bfloat16()
    x = torch.randn(2, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_gmm, _ = blk._route_moe(x)
    y_gmm.sum().backward()
    g_gmm = x.grad.detach().clone()
    blk._force_exact_dispatch = True
    x2 = x.detach().clone().requires_grad_(True)
    blk.zero_grad(set_to_none=True)
    y_fb, _ = blk._route_moe(x2)
    y_fb.sum().backward()
    dy = (y_gmm.detach() - y_fb.detach()).abs().max().item()
    dg = (g_gmm - x2.grad.detach()).abs().max().item()
    print(f"CUDA_PARITY {preset}: diff_y={dy:.3e} diff_g={dg:.3e}", flush=True)
    if not (dy < 5e-2 and dg < 5e-2):
        raise RuntimeError(f"CUDA grouped_mm parity failed for {preset}: dy={dy}, dg={dg}")
    del blk, x, x2, y_gmm, y_fb, g_gmm
    torch.cuda.empty_cache()

    full = rows == 500_000
    cuts = CUTS if full else (100,)
    prefix = "full" if full else f"proxy{rows}"
    out = RUNS / f"{prefix}_{preset}_s{seed}"
    summary = out / "resumen.json"
    if not summary.exists():
        cmd = [
            sys.executable, str(CODE / "train_latentmoe.py"), "--preset", preset,
            "--out", str(out), "--cache-dir", str(CACHE), "--max-rows", str(rows),
            "--batch", str(batch), "--micro", str(micro), "--seed", str(seed),
            "--cuts", ",".join(map(str, cuts)), "--smooth-ramp", "--eval-proxy",
            "--save-raw-ck100",
        ]
        if preset == "stable_latentmoe_pp_full":
            cmd.extend(["--router-no-slow-mom", "--no-ademamix-slow-v"])
        subprocess.run(cmd, check=True)
        vol.commit()
    info = json.loads(summary.read_text())
    if info["tokens"] != rows * 1000:
        raise ValueError(f"Incompatible previous run in {out}")
    scores = {}
    for cut in cuts:
        ck = f"ck_{cut:03d}"
        scores[ck] = official_eval(out, ck)
        print(f"OFFICIAL_EVAL {ck}: {json.dumps(scores[ck])}", flush=True)
        (out / "official_eval_summary.json").write_text(json.dumps(scores, indent=2) + "\n")
        vol.commit()
    if (out / "ck_100_raw").is_dir():
        scores["ck_100_raw"] = official_eval(out, "ck_100_raw")
        print(f"OFFICIAL_EVAL ck_100_raw: {json.dumps(scores['ck_100_raw'])}", flush=True)
        (out / "official_eval_summary.json").write_text(json.dumps(scores, indent=2) + "\n")
        vol.commit()
    write_sha256sums(out)
    vol.commit()
    return dict(
        run_name=out.name,
        gpu=info.get("gpu"),
        horas_gpu=info.get("horas_gpu"),
        vram_max_gb=info.get("vram_max_gb"),
        tokens=info["tokens"],
        flops=info["budget_run"]["flops_reported"],
        tokens_per_s=info["tokens_por_s"],
        official_eval=scores,
    )


@app.local_entrypoint()
def prepare_data():
    print(prepare_remote.remote())


@app.local_entrypoint()
def run_ablation(max_rows: int = 50_000, seed: int = 101, micro: int = 10):
    if max_rows not in (50_000, 75_000):
        raise ValueError("Choose 50000 or 75000 rows")
    prepare_data()
    jobs = [(name, max_rows, seed, micro, 50) for name in PRESETS[:4]]
    for result in train_remote.starmap(jobs, order_outputs=False):
        print(json.dumps(result, indent=2))


@app.local_entrypoint()
def run_full(preset: str = "stable_latentmoe_pp_full", seed: int = 101, micro: int = 0, batch: int = 50):
    if preset not in PRESETS:
        raise ValueError(f"Choose one of {PRESETS}")
    prepare_data()
    micro = micro or (25 if preset == "stable_latentmoe_pp_full" else (50 if preset == "alberti_v3" else 10))
    print(json.dumps(train_remote.remote(preset, 500_000, seed, micro, batch), indent=2))


@app.local_entrypoint()
def download_results(run_name: str, output: str = "resultados/latent-moe", include_weights: bool = False):
    if not run_name or Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("Expected a run name")
    dst = Path(output) / run_name

    def pull(name: str):
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid volume path {path}")
        local = dst / path
        local.parent.mkdir(exist_ok=True, parents=True)
        local.write_bytes(b"".join(vol.read_file(f"runs/{run_name}/{path}")))
        print(local)
        return local

    for name in ("resumen.json", "receta.json", "log.jsonl", "SHA256SUMS", "proxy_eval.json"):
        try:
            pull(name)
        except Exception as e:
            print(f"skip {name}: {e}")
    summary = json.loads(pull("official_eval_summary.json").read_text())
    for ck, scores in summary.items():
        result = Path(scores["results_json"])
        if result.parts[:2] != ("eval_bpb", ck) or not result.match("results_*.json"):
            raise ValueError(f"Unexpected evaluation path {result}")
        pull(str(result))
    if include_weights:
        for cut in CUTS:
            ck = f"ck_{cut:03d}"
            for fn in ("config.json", "model.safetensors", "modeling_latentmoe.py", "tokenizer.json", "tokenizer_config.json"):
                pull(f"{ck}/{fn}")
