#!/usr/bin/env bash
# Mide VRAM pico y tok/s de los dos brazos con varios micro-lotes (40 pasos, sin checkpoints) y proyecta
# las horas del run completo. Antes: puerta de GPU (grouped_mm) y tests de CPU. Uso: bash medir.sh [micros]
set -uo pipefail
source "$(dirname "$0")/comun.sh"
"$PY" pg/experimentos/alberti-v4-mhc4/vast/check_gpu.py || { echo "CHECK_GPU FALLA: no lances el run"; exit 1; }
"$PY" -m pytest -q -m "not slow" pg/experimentos/alberti-v4-mhc4/tests -p no:cacheprovider || { echo "TESTS FALLAN"; exit 1; }
mkdir -p runs
for brazo in alberti mhc; do
  [ "$brazo" = mhc ] && pasos_full=$((ROWS_FULL_MHC / BATCH)) || pasos_full=$((ROWS_FULL_ALBERTI / BATCH))
  for micro in ${1:-16 8 4}; do
    out=runs/medir_${brazo}_m$micro; rm -rf "$out"
    MICRO_OVERRIDE=$micro PREFIJO="timeout 1800" entrenar "$brazo" $((BATCH * 40)) "$out" "" > "$out.log" 2>&1
    echo "rc=$?" >> "$out.log"
    "$PY" - "$brazo" "$micro" "$out.log" "$pasos_full" "$BATCH" <<'PY'
import json, sys
brazo, micro, log, pasos, batch = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
recs = [json.loads(l) for l in open(log) if l.startswith('{"step"')]
if len(recs) < 4 or recs[-1]["step"] != 40:
    print(f"{brazo:8s} micro={micro:>2s} FALLA ({open(log).read().strip().splitlines()[-2:]})"); sys.exit()
a, b = recs[2], recs[-1]  # paso 3 (ya compilado) -> paso 40
s = (b["sec"] - a["sec"]) / (b["step"] - a["step"])
print(f"{brazo:8s} micro={micro:>2s} {s:6.2f} s/paso {batch * 1000 / s:9.0f} tok/s  VRAM {b['vram_gib']:5.2f} GiB  "
      f"run completo ~{s * pasos / 3600:5.2f} h ({pasos} pasos)")
PY
  done
done
