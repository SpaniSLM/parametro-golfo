#!/usr/bin/env bash
# Run completo en segundo plano con ck_010/025/050/075/100 (+ ck_100_raw sin EMA), reintentos reanudando
# desde _resume/state.pt y, al terminar, evaluación oficial de los cinco cortes con evaluar_ejecucion.py.
# Uso: bash pg/experimentos/alberti-v4-mhc4/vast/run_full.sh mhc|alberti      Estado en runs/full_<brazo>/ESTADO
set -euo pipefail
BRAZO=${1:?brazo: mhc o alberti}
source "$(dirname "$0")/comun.sh"
[ "$BRAZO" = mhc ] && FILAS=$ROWS_FULL_MHC || FILAS=$ROWS_FULL_ALBERTI
OUT=runs/full_$BRAZO
mkdir -p "$OUT"
setsid nohup bash -c "
  source pg/experimentos/alberti-v4-mhc4/vast/comun.sh
  echo TRAIN > $OUT/ESTADO
  for intento in 0 1 2; do
    entrenar $BRAZO $FILAS $OUT 10,25,50,75,100 --save-raw-ck100 >> $OUT/run.log 2>&1 && break
    echo \"\$(date -u +%FT%TZ) intento \$intento falló\" >> $OUT/run.log
  done
  [ -f $OUT/resumen.json ] || { echo TRAIN_FALLA > $OUT/ESTADO; exit 1; }
  echo EVAL > $OUT/ESTADO
  (cd pg && \"\$PY\" evals/bpb_heldout/tools/evaluar_ejecucion.py \"$W/$OUT\" --salida \"$W/runs/eval_full_$BRAZO\" \
     --model-args-extra trust_remote_code=True --batch-size \${EVAL_BATCH:-2} --device cuda:0) > $OUT/eval.log 2>&1 \
    && echo HECHO > $OUT/ESTADO || echo EVAL_FALLA > $OUT/ESTADO
" > /dev/null 2>&1 < /dev/null &
echo "lanzado pid $! -> $OUT/run.log"
