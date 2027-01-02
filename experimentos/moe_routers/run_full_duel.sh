#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

ROOT="/content/parametro-golfo"
TRAIN="$ROOT/experimentos/moe_routers/train.py"
OUT_BASE="/content/moe_full_M"
PASOS="${1:-14800}"   # 947,2M tokens -> 2,916e17 FLOPs (97,2% del presupuesto 3e17)
PRESET="${2:-M}"

mkdir -p "$OUT_BASE"

# Primero nuestro campeón (r3b_null) y después el control exacto (r0_baseline)
ROUTERS=(
  "r3b_null"
  "r0_baseline"
)

echo "=== INICIO FASE 3 DUELO COMPLETO MINIGOLFO (preset=$PRESET, pasos=$PASOS) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

for RT in "${ROUTERS[@]}"; do
  RUN_DIR="$OUT_BASE/$RT"
  DONE_FLAG="$OUT_BASE/${RT}.done"
  LOG_FILE="$OUT_BASE/${RT}.log"
  if [[ -f "$DONE_FLAG" ]]; then
    echo "[SKIP] $RT full ya completado ($DONE_FLAG)"
    continue
  fi
  echo ">>> [START FULL] $RT ($(date -u +%H:%M:%SZ))"
  python3 -u "$TRAIN" \
    --preset "$PRESET" \
    --router "$RT" \
    --semilla 101 \
    --batch 64 \
    --microbatch 16 \
    --pasos "$PASOS" \
    --log-every 100 \
    --eval-all-cuts \
    --eval-batch 16 \
    --salida "$RUN_DIR" \
    > "$LOG_FILE" 2>&1
  echo "DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$DONE_FLAG"
  echo "<<< [DONE FULL] $RT ($(date -u +%H:%M:%SZ))"
done

echo "DONE_FULL_DUEL $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT_BASE/FULL_DUEL.done"
echo "=== FIN FASE 3 DUELO COMPLETO MINIGOLFO $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
