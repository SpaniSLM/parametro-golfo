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
  "r0_baseline"
  "r1_recurrent"
  "r2_cosine"
  "r3a_remoe"
  "r3b_null"
  "r4_context"
)

echo "=== INICIO CAMPAÑA PILOTOS MoE ROUTERS (preset=$PRESET, pasos=$PASOS) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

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
  # Limpiar pesos pesados tras evaluar si queremos ahorrar disco? Dejamos ck_100 (~740MB x 6 = 4.4GB, sobrado en disco)
  echo "<<< [DONE] $RT ($(date -u +%H:%M:%SZ))"
done

echo "DONE_ALL $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT_BASE/ALL.done"
echo "=== FIN CAMPAÑA PILOTOS MoE ROUTERS $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
