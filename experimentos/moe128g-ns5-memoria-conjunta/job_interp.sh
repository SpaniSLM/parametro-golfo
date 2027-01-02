#!/bin/bash
# Interpolación de cortes sobre moe128g-ns5-memoria-conjunta: ck_100i = 0,8·W(ck_100) + 0,2·W(ck_075).
# La idea es de Baciyelmo (fj-blanco, PR #253/#254) y la receta 0,8/0,2, de apilado-ns5 (VictorUceda, PR #273/#274).
# Fijada antes de ver el examen de ck_100. Espera a que acabe job_ngj.sh (TERMINADO) para no compartir la GPU.
set -uo pipefail
exec >> /root/ngj/interp.log 2>&1
echo "INTERP_INICIO $(date -u +%FT%TZ)"
R=/root; . $R/venv/bin/activate
CODE=$R/ngj/code; EVAL=$R/parametro-golfo
PK=/vol/runs/n5ngj_s101_pk; OUT=/vol/runs/n5ngj_s101_interp; C=$OUT/ck_100
export PYTHONUTF8=1
for i in $(seq 1 120); do [ -f $R/ngj/TERMINADO ] && break; sleep 30; done
[ -f $R/ngj/TERMINADO ] || { echo "INTERP_FALLO: job_ngj.sh no ha terminado"; exit 1; }
[ -f $PK/ck_100/EMPAQUETADO_OK ] && [ -f $PK/ck_075/EMPAQUETADO_OK ] || { echo "INTERP_FALLO: faltan cortes empaquetados"; exit 1; }
cd $CODE || exit 1
if [ ! -f $C/INTERP_OK ]; then
  rm -rf $C; mkdir -p $OUT
  python /root/ngj/interpola_cortes.py --a $PK/ck_100 --b $PK/ck_075 --salida $C > $OUT/interpola.log 2>&1 \
    && touch $C/INTERP_OK || { echo "INTERP_FALLO $(tail -5 $OUT/interpola.log | tr '\n' ' ')"; exit 1; }
fi
echo "INTERP_OK $(grep -E 'interpolados|copiados|INTERP_OK' $OUT/interpola.log | tr '\n' ' ' | cut -c1-700)"
dst=$OUT/eval_bpb/ck_100
if [ ! -f $dst/BPB.txt ]; then
  rm -rf $dst; mkdir -p $dst
  ( cd $EVAL && python -m lm_eval --model hf \
      --model_args pretrained=$C,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
      --tasks spanislm_bpb_heldout --include_path $EVAL/evals/bpb_heldout/tasks \
      --batch_size 8 --output_path $dst > $dst/lm_eval.log 2>&1 ) || { echo "EVAL_FALLO ck_100i"; exit 1; }
  res=$(find $dst -name 'results_*.json' | head -1)
  ( cd $EVAL && python evals/bpb_heldout/tools/bpb_ponderado.py "$res" ) > $dst/BPB.tmp 2>&1 && mv $dst/BPB.tmp $dst/BPB.txt \
    || { echo "BPB_FALLO ck_100i"; exit 1; }
fi
echo "EVAL_OK ck_100i $(tr '\n' ' ' < $dst/BPB.txt) $(date -u +%FT%TZ)"
# Las mismas comprobaciones que el corte final sin interpolar, en filas de entreno (nunca el examen).
[ -f $OUT/comprueba_ngj_ck100i.txt ] || python comprueba_ngj.py $C > $OUT/comprueba_ngj_ck100i.txt 2>&1
echo "COMPRUEBA_NGJ_I $(grep -vE 'deprecated|Warning' $OUT/comprueba_ngj_ck100i.txt | tr '\n' ' ' | cut -c1-600)"
[ -f $OUT/pr149_ck100i.json ] || python /root/pr149.py $C $OUT/pr149_ck100i.json > $OUT/pr149_ck100i.log 2>&1
echo "PR149_I $(tr -d '\n' < $OUT/pr149_ck100i.json 2>/dev/null | cut -c1-300)"
( cd $OUT && sha256sum ck_100/model.safetensors > $OUT/sha256_ck100i.txt )
echo "INTERP_FIN $(date -u +%FT%TZ)"
touch $R/ngj/INTERP_TERMINADO
