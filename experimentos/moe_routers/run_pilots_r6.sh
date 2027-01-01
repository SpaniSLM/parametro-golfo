#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

ROOT="/content/parametro-golfo"
TRAIN="$ROOT/experimentos/moe_routers/train.py"
OUT_BASE="/content/moe_pilots_M"
PASOS="${1:-1200}"
PRESET="${2:-M}"

mkdir -p "$OUT_BASE"

ROUTERS=(
  "r6a_global_null_top7"
  "r6b_global_null_top8"
)

echo "=== INICIO PILOTOS R6 GLOBAL CROSS-LAYER NULL (preset=$PRESET, pasos=$PASOS) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

for RT in "${ROUTERS[@]}"; do
  RUN_DIR="$OUT_BASE/$RT"
  DONE_FLAG="$OUT_BASE/${RT}.done"
  LOG_FILE="$OUT_BASE/${RT}.log"
  if [[ -f "$DONE_FLAG" ]]; then
    echo "[SKIP] $RT ya completado ($DONE_FLAG)"
    continue
  fi
  echo ">>> [START] $RT ($(date -u +%H:%M:%SZ))"
  python3 -u "$TRAIN" \
    --preset "$PRESET" \
    --router "$RT" \
    --semilla 101 \
    --batch 64 \
    --microbatch 16 \
    --pasos "$PASOS" \
    --log-every 50 \
    --eval-final \
    --eval-batch 16 \
    --salida "$RUN_DIR" \
    > "$LOG_FILE" 2>&1
  echo "DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$DONE_FLAG"
  echo "<<< [DONE] $RT ($(date -u +%H:%M:%SZ))"
done

echo "DONE_R6 $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT_BASE/R6.done"
echo "=== FIN PILOTOS R6 $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
