#!/usr/bin/env bash
# Fase 2: QAT ternario a TQ2_0 con destilación, en segundo plano, a partir del ck_100_raw float de la fase 1
# (runs/full_<preset>/ck_100_raw), que hace de alumno inicial y de profesor. Deja runs/qat_<preset>/ con
# ck_tq2 (pesos ternarios), run.log, log.jsonl, receta.json, resumen.json (tokens y FLOPs de esta fase) y
# ESTADO, y evalúa ck_tq2 con el examen oficial (batch_size 2) en runs/eval_qat_<preset>/.
# Reanuda desde _resume/state.pt (cada 10 minutos); relanzarlo no repite un entrenamiento ni una evaluación
# ya terminados.
# Uso: bash pg/experimentos/unamuno-v3/vast/qat_tq2.sh [e32|e64] [flags extra de qat_tq2.py, p. ej. --lr-scale 0.3]
#      MICRO_OVERRIDE=2 delante si el micro-lote de plan.env (MICRO_QAT) no cabe.
# Estado en runs/qat_<preset>/ESTADO: TRAIN, TRAIN_FALLA, EVAL, EVAL_FALLA o HECHO.
set -euo pipefail
PRESET=${1:-e32}
shift || true
source "$(dirname "$0")/comun.sh"
SRC=runs/full_$PRESET/ck_100_raw
OUT=runs/qat_$PRESET
EV=runs/eval_qat_$PRESET
[ -f "$SRC/model.safetensors" ] || { echo "falta $SRC: la fase 1 no ha terminado"; exit 1; }
mkdir -p "$OUT" "$EV"
setsid nohup bash -c "
  source $EXP/vast/comun.sh
  exec 9> $OUT/.lock; flock -n 9 || exit 0   # ya hay una fase 2 de este preset en marcha
  echo TRAIN > $OUT/ESTADO
  if [ ! -f $OUT/resumen.json ]; then
    for intento in 0 1 2; do
      \"\$PY\" $EXP/qat_tq2.py --preset unamuno_v3_$PRESET --src $SRC --out $OUT --cache-dir \"\$W/cache\" \
        --tokens $TOKENS_QAT --batch $BATCH --micro ${MICRO_OVERRIDE:-$MICRO_QAT} $* >> $OUT/run.log 2>&1 && break
      echo \"\$(date -u +%FT%TZ) intento \$intento falló\" >> $OUT/run.log
    done
  fi
  [ -f $OUT/resumen.json ] && [ -f $OUT/ck_tq2/model.safetensors ] || { echo TRAIN_FALLA > $OUT/ESTADO; exit 1; }
  echo EVAL > $OUT/ESTADO
  if [ ! -f $EV/ck_tq2.ok ]; then
    evaluar_ck \"\$W/$OUT/ck_tq2\" \"\$W/$EV/ck_tq2\" > $EV/ck_tq2.txt 2>&1 && touch $EV/ck_tq2.ok \
      || { echo EVAL_FALLA > $OUT/ESTADO; exit 1; }
  fi
  echo HECHO > $OUT/ESTADO
" > /dev/null 2>&1 < /dev/null &
echo "lanzado pid $! -> $OUT/run.log   estado: $OUT/ESTADO   evaluación: $EV/ck_tq2.txt"
