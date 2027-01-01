#!/usr/bin/env bash
# Mide VRAM pico y tok/s del run float de un preset con micro-lotes de 8 y de 4 (40 pasos, sin checkpoints)
# y proyecta las horas del run completo. Antes: puerta de GPU y tests de CPU.
# Uso: bash medir.sh [e32|e64] [micros]        p. ej.  bash medir.sh e32 "8 4"
# Deja runs/medir_<preset>_m<micro>.log y runs/medir_<preset>_m<micro>/ (receta.json, log.jsonl, resumen.json).
#
# Modo opcional de la fase 2 (alumno + profesor en la GPU, 40 pasos de QAT con destilación, sin exportar):
#   bash medir.sh qat [e32|e64] [micros]        p. ej.  bash medir.sh qat e32 "4 2"
# Parte de runs/full_<preset>/ck_100_raw; para medir antes de que acabe la fase 1 sirve cualquier corte
# float: SRC_QAT=runs/full_e32/ck_010 delante. Deja runs/medir_qat_<preset>_m<micro>.log y su carpeta.
set -uo pipefail
source "$(dirname "$0")/comun.sh"
if [ "${1:-}" = qat ]; then
  PRESET=${2:-e32}
  SRC=${SRC_QAT:-runs/full_$PRESET/ck_100_raw}
  [ -f "$SRC/model.safetensors" ] || { echo "falta $SRC (o pasa SRC_QAT=<corte float>)"; exit 1; }
  mkdir -p runs
  for micro in ${3:-$MICRO_QAT 2}; do
    out=runs/medir_qat_${PRESET}_m$micro; rm -rf "$out"
    timeout 1800 "$PY" "$EXP/qat_tq2.py" --preset "unamuno_v3_$PRESET" --src "$SRC" --out "$out" --cache-dir "$W/cache" \
      --tokens $((BATCH * 40 * 1000)) --batch "$BATCH" --micro "$micro" --no-export > "$out.log" 2>&1
    echo "rc=$?" >> "$out.log"
    "$PY" - "$PRESET" "$micro" "$out.log" "$((TOKENS_QAT / 1000 / BATCH))" "$BATCH" <<'PY'
import json, sys
preset, micro, log, pasos, batch = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
recs = [json.loads(l) for l in open(log) if l.startswith('{"step"')]
if len(recs) < 4 or recs[-1]["step"] != 40:
    print(f"qat {preset} micro={micro:>2s} FALLA ({open(log).read().strip().splitlines()[-2:]})"); sys.exit()
a, b = recs[2], recs[-1]  # paso 3 (ya compilado) -> paso 40
s = (b["sec"] - a["sec"]) / (b["step"] - a["step"])
print(f"qat {preset} micro={micro:>2s} {s:6.2f} s/paso {batch * 1000 / s:9.0f} tok/s  VRAM {b['vram_gib']:5.2f} GiB  "
      f"fase 2 completa ~{s * pasos / 3600:5.2f} h ({pasos} pasos)")
PY
  done
  exit 0
fi
PRESET=${1:-e32}
"$PY" "$EXP/vast/check_gpu.py" || { echo "CHECK_GPU FALLA: no lances el run"; exit 1; }
"$PY" -m pytest -q -m "not slow" "$EXP/tests" -p no:cacheprovider || { echo "TESTS FALLAN"; exit 1; }
mkdir -p runs
pasos_full=$(($(filas_full "$PRESET") / BATCH))
for micro in ${2:-8 4}; do
  out=runs/medir_${PRESET}_m$micro; rm -rf "$out"
  MICRO_OVERRIDE=$micro PREFIJO="timeout 1800" entrenar "$PRESET" $((BATCH * 40)) "$out" "" > "$out.log" 2>&1
  echo "rc=$?" >> "$out.log"
  "$PY" - "$PRESET" "$micro" "$out.log" "$pasos_full" "$BATCH" <<'PY'
import json, sys
preset, micro, log, pasos, batch = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
recs = [json.loads(l) for l in open(log) if l.startswith('{"step"')]
if len(recs) < 4 or recs[-1]["step"] != 40:
    print(f"{preset} micro={micro:>2s} FALLA ({open(log).read().strip().splitlines()[-2:]})"); sys.exit()
a, b = recs[2], recs[-1]  # paso 3 (ya compilado) -> paso 40
s = (b["sec"] - a["sec"]) / (b["step"] - a["step"])
print(f"{preset} micro={micro:>2s} {s:6.2f} s/paso {batch * 1000 / s:9.0f} tok/s  VRAM {b['vram_gib']:5.2f} GiB  "
      f"run completo ~{s * pasos / 3600:5.2f} h ({pasos} pasos)")
PY
done
