#!/usr/bin/env bash
set -euo pipefail

# End-to-end Colab A100 pipeline for paola-afinidad-offline:
# 1. Install pinned eval stack (lm-eval==0.4.13, transformers==4.57.6)
# 2. Run unit tests
# 3. Build 100% offline deduplicated sharded ck_100 + soporte.safetensors (<=500k rows)
# 4. Run full verification suite (static + offline + subfolder + causality + 24GB CPU-table sim)
# 5. Evaluate official v1.2 (full with -ln 256 AND insurance variant without -ln 256) under HF_HUB_OFFLINE=1
# 6. Upload to Hugging Face (if HF_TOKEN is set and UPLOAD=1)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-/content/work_paola}"
PKG_DIR="${PKG_DIR:-/content/pkg_paola}"
EVAL_DIR="${EVAL_DIR:-/content/eval_paola}"
REPO_PG="${REPO_PG:-/content/parametro-golfo}"
HF_REPO="${HF_REPO:-xoelrdgz/minigolfo-paola-afinidad-offline}"
UPLOAD="${UPLOAD:-0}"

mkdir -p "$WORK_DIR" "$EVAL_DIR"

echo "=== [STEP 0] GPU & Disk check ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h /content

echo "=== [STEP 1] Dependencies & parametro-golfo tasks ==="
pip install -q "transformers==4.57.6" "lm-eval==0.4.13" "safetensors>=0.4.5" "huggingface_hub>=0.26.0" pyarrow
if [ ! -d "$REPO_PG" ]; then
  git clone --depth 1 https://github.com/CervantesLabs/parametro-golfo.git "$REPO_PG"
fi

echo "=== [STEP 2] Fast unit tests ==="
python3 "$SCRIPT_DIR/test_local_unit.py" -v

echo "=== [STEP 3] Build offline sharded ck_100 ==="
if [ ! -d "$PKG_DIR/ck_100" ]; then
  python3 "$SCRIPT_DIR/build_package_colab.py" --work "$WORK_DIR" --out "$PKG_DIR"
fi
df -h /content

echo "=== [STEP 4] Strict offline + causality + 24GB verification ==="
python3 "$SCRIPT_DIR/verify_package.py" --root "$PKG_DIR"

echo "=== [STEP 5] Official lm_eval v1.2 (FULL, with -ln 256, HF_HUB_OFFLINE=1) ==="
EMPTY_HF="$(mktemp -d)"
trap 'rm -rf "$EMPTY_HF"' EXIT

T0=$(date +%s)
env HF_HOME="$EMPTY_HF" HUGGINGFACE_HUB_CACHE="$EMPTY_HF" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m lm_eval --model hf \
    --model_args "pretrained=$PKG_DIR/ck_100,prefix_token_id=1,trust_remote_code=True" \
    --tasks spanislm_bpb_heldout \
    --include_path "$REPO_PG/evals/bpb_heldout/tasks" \
    --batch_size auto \
    --output_path "$EVAL_DIR/full"
T1=$(date +%s)
echo ">>> FULL eval wall-clock: $((T1 - T0)) s ($(( (T1 - T0) / 60 ))m $(( (T1 - T0) % 60 ))s)"

python3 - "$EVAL_DIR/full" <<'PY'
import glob, json, sys
files = sorted(glob.glob(sys.argv[1] + "/**/results_*.json", recursive=True))
assert files, "No results json found!"
d = json.loads(open(files[-1]).read())
r = d["results"]
es = r["spanislm_bpb_es"]["bits_per_byte,none"]
ca = r["spanislm_bpb_ca"]["bits_per_byte,none"]
gl = r["spanislm_bpb_gl"]["bits_per_byte,none"]
eu = r["spanislm_bpb_eu"]["bits_per_byte,none"]
w = 0.4 * es + 0.2 * ca + 0.2 * gl + 0.2 * eu
print(f"\n>>> FULL (-ln 256) BPB = {w:.6f}  | ES={es:.6f} CA={ca:.6f} GL={gl:.6f} EU={eu:.6f}\n", flush=True)
PY

echo "=== [STEP 6] 4-CU Insurance eval (NO -ln 256, pen_especiales=0.0, HF_HUB_OFFLINE=1) ==="
cp "$PKG_DIR/ck_100/config.json" "$WORK_DIR/config_full_backup.json"
python3 - "$PKG_DIR/ck_100/config.json" <<'PY'
import json, sys
p = sys.argv[1]
c = json.loads(open(p).read())
c["pen_especiales"] = 0.0
open(p, "w").write(json.dumps(c, indent=2, ensure_ascii=False) + "\n")
PY

env HF_HOME="$EMPTY_HF" HUGGINGFACE_HUB_CACHE="$EMPTY_HF" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m lm_eval --model hf \
    --model_args "pretrained=$PKG_DIR/ck_100,prefix_token_id=1,trust_remote_code=True" \
    --tasks spanislm_bpb_heldout \
    --include_path "$REPO_PG/evals/bpb_heldout/tasks" \
    --batch_size auto \
    --output_path "$EVAL_DIR/no_eos_pen"

# Restore full config immediately!
cp "$WORK_DIR/config_full_backup.json" "$PKG_DIR/ck_100/config.json"

python3 - "$EVAL_DIR/no_eos_pen" <<'PY'
import glob, json, sys
files = sorted(glob.glob(sys.argv[1] + "/**/results_*.json", recursive=True))
assert files, "No results json found!"
d = json.loads(open(files[-1]).read())
r = d["results"]
es = r["spanislm_bpb_es"]["bits_per_byte,none"]
ca = r["spanislm_bpb_ca"]["bits_per_byte,none"]
gl = r["spanislm_bpb_gl"]["bits_per_byte,none"]
eu = r["spanislm_bpb_eu"]["bits_per_byte,none"]
w = 0.4 * es + 0.2 * ca + 0.2 * gl + 0.2 * eu
print(f"\n>>> NO-EOS-PEN (pen=0.0) BPB = {w:.6f}  | ES={es:.6f} CA={ca:.6f} GL={gl:.6f} EU={eu:.6f}\n", flush=True)
PY

if [ "$UPLOAD" = "1" ]; then
  echo "=== [STEP 7] Uploading to Hugging Face ($HF_REPO) ==="
  python3 "$SCRIPT_DIR/upload_to_hf_colab.py" --pkg "$PKG_DIR" --repo "$HF_REPO" --work "$WORK_DIR"
fi

echo "=== PIPELINE FINISHED ==="
