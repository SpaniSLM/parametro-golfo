#!/usr/bin/env bash
# Fase 1: run completo float en segundo plano con ck_010/025/050/075/100 (EMA) y ck_100_raw (sin EMA),
# reintentos que reanudan desde _resume/state.pt (train_w7.py lo guarda cada 10 minutos) y, al terminar,
# examen oficial de los cinco cortes con evaluar_ck (batch_size 2). Relanzarlo continúa donde se quedó:
# el entrenamiento reanuda y los cortes ya evaluados (.ok) no se repiten.
# Uso: bash pg/experimentos/unamuno-v3/vast/run_full.sh [e32|e64]
# Estado en runs/full_<preset>/ESTADO: TRAIN, TRAIN_FALLA, EVAL, EVAL_FALLA o HECHO.
set -euo pipefail
PRESET=${1:-e32}
source "$(dirname "$0")/comun.sh"
FILAS=$(filas_full "$PRESET")
OUT=runs/full_$PRESET
EV=runs/eval_full_$PRESET
mkdir -p "$OUT" "$EV"
setsid nohup bash -c "
  source $EXP/vast/comun.sh
  exec 9> $OUT/.lock; flock -n 9 || exit 0   # ya hay un run_full de este preset en marcha
  echo TRAIN > $OUT/ESTADO
  if [ ! -f $OUT/resumen.json ]; then
    for intento in 0 1 2; do
      entrenar $PRESET $FILAS $OUT 10,25,50,75,100 --save-raw-ck100 >> $OUT/run.log 2>&1 && break
      echo \"\$(date -u +%FT%TZ) intento \$intento falló\" >> $OUT/run.log
    done
  fi
  [ -f $OUT/resumen.json ] || { echo TRAIN_FALLA > $OUT/ESTADO; exit 1; }
  echo EVAL > $OUT/ESTADO
  for ck in ck_010 ck_025 ck_050 ck_075 ck_100; do
    [ -f $EV/\$ck.ok ] && continue
    evaluar_ck \"\$W/$OUT/\$ck\" \"\$W/$EV/\$ck\" > $EV/\$ck.txt 2>&1 && touch $EV/\$ck.ok \
      || { echo EVAL_FALLA > $OUT/ESTADO; exit 1; }
  done
  echo HECHO > $OUT/ESTADO
" > /dev/null 2>&1 < /dev/null &
echo "lanzado pid $! -> $OUT/run.log   estado: $OUT/ESTADO   evaluación: $EV/ck_*.txt"
