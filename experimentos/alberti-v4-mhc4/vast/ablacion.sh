#!/usr/bin/env bash
# Ablación de una variable: alberti-v4 frente a alberti-v4 + mHC de 4 streams, misma semilla y receta,
# ~5 % del presupuesto cada brazo e iso-FLOPs entre ellos (el brazo mHC lee 2,6 % menos filas porque tiene
# 1,76 M de parámetros activos más). Cada brazo guarda ck_100 (EMA) y ck_100_raw y los dos se evalúan con el
# examen oficial. En 600 pasos la EMA (alpha = max(1/paso, 0,002)) es casi la media de todo el run, así que la
# comparación principal es ck_100_raw; la de EMA se guarda para ver si mHC cambia también esa lectura.
# Uso:  setsid nohup bash pg/experimentos/alberti-v4-mhc4/vast/ablacion.sh > runs/ablacion.log 2>&1 &
set -uo pipefail
source "$(dirname "$0")/comun.sh"
mkdir -p runs
for brazo in alberti mhc; do
  [ "$brazo" = mhc ] && filas=$ROWS_ABL_MHC || filas=$ROWS_ABL_ALBERTI
  out=runs/abl_$brazo
  if [ ! -f "$out/resumen.json" ]; then
    for intento in 0 1 2; do  # train_w7.py reanuda desde $out/_resume/state.pt
      entrenar "$brazo" "$filas" "$out" 100 --save-raw-ck100 >> "$out.log" 2>&1 && break
      echo "$(date -u +%FT%TZ) $brazo falló (intento $intento)" >> runs/ablacion_errores.log
    done
  fi
  [ -f "$out/resumen.json" ] || { echo "ABLACION_FALLA $brazo"; exit 1; }
  for ck in ck_100_raw ck_100; do
    ev=runs/eval_abl_${brazo}_$ck
    [ -f "$ev.ok" ] && continue
    evaluar_ck "$W/$out/$ck" "$W/$ev" > "$ev.txt" 2>&1 && touch "$ev.ok" || { echo "EVAL_FALLA $brazo $ck ($ev.txt)"; exit 1; }
  done
done
for brazo in alberti mhc; do
  for ck in ck_100_raw ck_100; do echo "== $brazo $ck"; tail -n 12 "runs/eval_abl_${brazo}_$ck.txt"; done
  "$PY" -c "import json; r=json.load(open('runs/abl_$brazo/resumen.json')); print({k: r[k] for k in ('tokens','filas_repetidas','horas_gpu','tokens_por_s','vram_max_gb')}, r['budget_run']['flops_reported'])"
done
echo ABLACION_OK
