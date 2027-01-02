"""Full offline, causality, invariance, subfolder, and 24 GB GPU mode verification suite.

Must pass 100% BEFORE uploading ck_100 to Hugging Face.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from safetensors import safe_open

EXPECTED_TOK_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
MAX_SHARD_BYTES = 4_050_000_000
FORBIDDEN_STRICT = (
    r"\bhf_hub_download\b",
    r"\brestore_prefix\b",
    r"\bmkdtemp\b",
    r"\bos\.symlink\b",
    r"\bcached_file\b",
    r"parametro-golfo-train",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def static_audit(ck_dir: Path) -> int:
    print("=== [1/4] Static audit of ck_100/ ===", flush=True)
    # 1. Flat layout
    for p in ck_dir.iterdir():
        if p.is_dir():
            raise AssertionError(f"Non-flat directory inside ck_100/: {p}")
    # 2. Forbidden strings in all .py files
    for py in sorted(ck_dir.glob("*.py")):
        txt = py.read_text(encoding="utf-8")
        for pat in FORBIDDEN_STRICT:
            if re.search(pat, txt):
                raise AssertionError(f"Forbidden pattern {pat!r} found in {py.name}")
    # 3. Config checks
    cfg = json.loads((ck_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["vocab_size"] == 16384
    assert cfg["max_position_embeddings"] == 1000
    assert cfg["bos_token_id"] == 0
    assert cfg["eos_token_id"] == 1
    assert cfg["use_cache"] is False
    assert cfg["torch_dtype"] == "float32"
    assert "--" not in json.dumps(cfg["auto_map"])
    # 4. Tokenizer SHA-256
    assert sha256_file(ck_dir / "tokenizer.json") == EXPECTED_TOK_SHA256
    # 5. Shards <= 4 GB and exact param count
    elems = 0
    for sf in sorted(ck_dir.glob("*.safetensors")):
        sz = sf.stat().st_size
        assert sz > 0 and sz <= MAX_SHARD_BYTES, f"Shard {sf.name} size {sz} > {MAX_SHARD_BYTES}"
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                shape = f.get_slice(k).get_shape()
                elems += math.prod(shape) if shape else 1
    print(f"    PASS: flat layout, 0 forbidden calls, shards <=4GB, parametros.totales={elems:,}", flush=True)
    return elems


def run_offline_subprocess(root_dir: Path) -> None:
    print("=== [2/4] Strict offline + subfolder + TMPDIR + causality + 24GB CPU-table tests ===", flush=True)
    empty_hf = tempfile.mkdtemp(prefix="empty_hf_")
    watch_tmp = tempfile.mkdtemp(prefix="watch_tmp_")
    code = r"""
import gc, os, sys, tempfile
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM

root = Path(sys.argv[1])
ck = root / "ck_100"
watch_tmp = Path(sys.argv[2])
before_tmp = set(watch_tmp.iterdir())

# A. Load directly from ck_100/
m = AutoModelForCausalLM.from_pretrained(str(ck), trust_remote_code=True).eval()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
m = m.to(dev)
if dev.type == "cuda":
    print(f"    [GPU auto] allocated={torch.cuda.memory_allocated()/1e9:.2f} GB, tables_on_cpu={m._tables_on_cpu(dev)}", flush=True)

# B. Causality, EOS boundary, batch invariance, logsumexp, extra kwargs
torch.manual_seed(42)
x = torch.randint(2, 16384, (2, 128), device=dev)
x[:, 30] = 1  # <eos>

out2 = m(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits
assert torch.isfinite(out2).all(), "Non-finite logits!"
lse_err = float(out2.logsumexp(-1).abs().max().item())
assert lse_err < 1e-5, f"logsumexp error too high: {lse_err}"

# Short sequence (1 and 2 tokens)
out_s1 = m(x[:1, :1]).logits
out_s2 = m(x[:1, :2]).logits
assert float(out_s1.logsumexp(-1).abs().max().item()) < 1e-5
assert float(out_s2.logsumexp(-1).abs().max().item()) < 1e-5

# Batch invariance
out1 = m(x[:1]).logits
batch_diff = float((out2[:1] - out1).abs().max().item())
assert batch_diff < 5e-5, f"batch_diff too high: {batch_diff}"

# Strict future causality
x_fut = x[:1].clone()
x_fut[:, 64:] = torch.randint(2, 16384, (1, 64), device=dev)
out_fut = m(x_fut).logits
future_diff = float((out1[:, :64] - out_fut[:, :64]).abs().max().item())
assert future_diff == 0.0, f"CAUSALITY VIOLATION future_diff={future_diff}"

# Strict EOS isolation
x_past = x[:1].clone()
x_past[:, :30] = torch.randint(2, 16384, (1, 30), device=dev)
out_past = m(x_past).logits
eos_diff = float((out1[:, 30:] - out_past[:, 30:]).abs().max().item())
assert eos_diff == 0.0, f"EOS ISOLATION VIOLATION eos_diff={eos_diff}"

if dev.type == "cuda":
    peak_auto = torch.cuda.max_memory_allocated() / 1e9
    print(f"    [GPU auto] peak={peak_auto:.2f} GB | future_diff={future_diff} eos_diff={eos_diff} batch_diff={batch_diff:.2e} lse_err={lse_err:.2e}", flush=True)

# C. Explicit 24 GB worker simulation: force posthoc_table_device='cpu'
m.config.posthoc_table_device = "cpu"
m._sync_aux_devices(dev)
if dev.type == "cuda":
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
out_cpu_tbl = m(x[:1]).logits
cpu_tbl_diff = float((out1 - out_cpu_tbl).abs().max().item())
assert cpu_tbl_diff < 1e-6, f"cpu_table_diff too high: {cpu_tbl_diff}"
if dev.type == "cuda":
    peak_24g = torch.cuda.max_memory_allocated() / 1e9
    print(f"    [24GB sim tables_on_cpu=True] peak={peak_24g:.2f} GB (MUST be <22 GB) | cpu_table_diff={cpu_tbl_diff:.2e}", flush=True)
    assert peak_24g < 22.0, f"24GB mode VRAM too high: {peak_24g:.2f} GB"

# D. Subfolder + device_map='auto' loading test on the class directly
# (transformers 4.57 dynamic_module_utils resolves auto_map relative to pretrained_model_name_or_path,
#  while verifying our own _resolve_model_dir(..., subfolder='ck_100') and device_map='auto' path!)
cls = m.__class__
del m, out1, out2, out_fut, out_past, out_cpu_tbl
gc.collect()
if dev.type == "cuda":
    torch.cuda.empty_cache()

m_sub = cls.from_pretrained(str(root), subfolder="ck_100", device_map="auto").eval()
out_sub = m_sub(x[:1, :16]).logits
assert torch.isfinite(out_sub).all()
assert float(out_sub.logsumexp(-1).abs().max().item()) < 1e-5
del m_sub
gc.collect()

after_tmp = set(watch_tmp.iterdir())
assert before_tmp == after_tmp, f"Leaked temp dirs/files in TMPDIR: {after_tmp - before_tmp}"
print("    PASS: offline, subfolder, 0 temp leaks, causality==0, eos==0, 24GB mode verified!", flush=True)
"""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": empty_hf,
        "HF_HOME": empty_hf,
        "HUGGINGFACE_HUB_CACHE": empty_hf,
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TMPDIR": watch_tmp,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    }
    if "LD_LIBRARY_PATH" in os.environ:
        env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
    subprocess.run([sys.executable, "-c", code, str(root_dir), watch_tmp], env=env, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="Root directory containing ck_100/")
    args = ap.parse_args()
    static_audit(args.root / "ck_100")
    run_offline_subprocess(args.root)
    print("\nALL VERIFICATION CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
