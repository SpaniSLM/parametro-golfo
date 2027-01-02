#!/bin/bash
# moe128g-ns5-memoria-conjunta: la receta de la PR #267 (moe128 desde cero con memoria de n-gramas conjunta,
# de pablosanchezcontento-afk) con UN cambio: Newton-Schulz de 5 iteraciones en los expertos 3D (PR #251, N5).
# Idempotente: /root/job_w7.sh lo lanza y el onstart lo relanza si la instancia interrumpible se reinicia
# (las tablas ya hechas se saltan, train_w7ng.py reanuda desde _resume/state.pt y lo ya evaluado no se repite).
set -uo pipefail
exec >> /root/ngj/ngj.log 2>&1
echo "NGJ_INICIO $(date -u +%FT%TZ)"
R=/root; . $R/venv/bin/activate
CODE=$R/ngj/code; EVAL=$R/parametro-golfo; CACHE=/vol/cache; TAB=/vol/tablas
NAME=n5ngj_s101; OUT=/vol/runs/$NAME; PK=/vol/runs/${NAME}_pk; EVAL_BATCH=8
export PYTHONUTF8=1
[ -e /root/cache ] || ln -s /vol/cache /root/cache   # prueba_ngj.py y comprueba_ngj.py leen /root/cache
cd $CODE || { echo FALLO_CODE_DIR; exit 1; }
mkdir -p $TAB /vol/runs

# 1) Tablas de conteo (S1..S8, L0..L4, R) en la GPU, como prep_tablas.sh de la #267.
if [ ! -f $TAB/TABLAS_OK ]; then
  python tablas_gpu.py --tokens $CACHE/shard_0_tokens.uint16 --salida $TAB \
    --juegos S1,S3,S6,R,S2,S4,S5,S7,S8,L0,L1,L2,L3,L4 > $R/ngj/tablas.log 2>&1 \
    || { echo "FALLO_TABLAS $(tail -5 $R/ngj/tablas.log | tr '\n' ' ')"; exit 1; }
  ( cd $TAB && sha256sum *.pt > $R/ngj/sha_tablas.txt )
  touch $TAB/TABLAS_OK
  echo "TABLAS_OK $(date -u +%FT%TZ) $(du -sh $TAB | cut -f1) $(tr '\n' ' ' < $R/ngj/tablas.log | cut -c1-400)"
fi

# 2) Prueba corta (20 pasos que cruzan el cambio de tabla S8 -> L0 en la vuelta a la fila 0), ya con NS5.
if [ ! -f $R/ngj/SMOKE_OK ]; then
  rm -rf /vol/smoke_ngj /vol/smoke_ngj_pk
  if python train_w7ng.py --out /vol/smoke_ngj --cache-dir $CACHE --preset alberti_v4_b_moe128g --seed 101 \
       --max-rows 1280 --wrap-rows 500000 --batch 64 --micro 32 --cuts 100 --ademamix \
       --ema-rate 0.0020 --ngram-dir $TAB --ngram-desplaza 499648 --expert-ns-iters 5 > $R/ngj/smoke.log 2>&1 \
     && python empaqueta_ngj.py --run /vol/smoke_ngj --tablas $TAB --salida /vol/smoke_ngj_pk --cortes ck_100 --tabla S1 >> $R/ngj/smoke.log 2>&1 \
     && python prueba_ngj.py /vol/smoke_ngj_pk/ck_100 /vol/smoke_ngj/ck_100 >> $R/ngj/smoke.log 2>&1 \
     && grep -q '"expert_ns_iters": 5' /vol/smoke_ngj/receta.json; then
    touch $R/ngj/SMOKE_OK
    echo "SMOKE_OK $(date -u +%FT%TZ) $(grep -E 'tabla .* cargada|suma p|mejora media' $R/ngj/smoke.log | tr '\n' ' ' | cut -c1-500)"
    rm -rf /vol/smoke_ngj /vol/smoke_ngj_pk
  else
    echo "FALLO_SMOKE $(date -u +%FT%TZ)"; tail -30 $R/ngj/smoke.log; exit 1
  fi
fi

# 3) La GPU y el disco tienen que estar libres: espera a que acabe la memoria de la semilla 102 y a que haya sitio.
for i in $(seq 1 60); do
  { [ ! -f /root/mem/memoria_s102.log ] || grep -qE "MEM102_FIN|FALLO" /root/mem/memoria_s102.log; } && break
  sleep 30
done
for i in $(seq 1 80); do
  libre=$(df --output=avail -BG /vol | tail -1 | tr -dc 0-9)
  [ "$libre" -ge 12 ] && break   # tras un reinicio ya hay tablas, cortes y _resume en disco
  [ $i = 1 ] && echo "ESPERO_DISCO libre=${libre}G $(date -u +%FT%TZ)"
  sleep 30
done
echo "DISCO_LIBRE $(df --output=avail -BG /vol | tail -1 | tr -d ' ') $(date -u +%FT%TZ)"

evaluar() {  # $1 = ck_XXX. Empaqueta el corte con su tabla (empaqueta_ngj.py) y lo examina: lm-eval 0.4.13, FP32, prefix_token_id=1.
  local c=$1 dst=$OUT/eval_bpb/$1
  [ -f $dst/BPB.txt ] && return 0
  [ -f $OUT/$c/model.safetensors ] || return 1
  if [ ! -f $PK/$c/EMPAQUETADO_OK ]; then
    sleep 20
    python empaqueta_ngj.py --run $OUT --tablas $TAB --salida $PK --cortes $c > $OUT/empaqueta_$c.log 2>&1 \
      && touch $PK/$c/EMPAQUETADO_OK || { echo "FALLO_EMPAQUETA $c"; return 1; }
  fi
  rm -rf $dst; mkdir -p $dst
  ( cd $EVAL && python -m lm_eval --model hf \
      --model_args pretrained=$PK/$c,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
      --tasks spanislm_bpb_heldout --include_path $EVAL/evals/bpb_heldout/tasks \
      --batch_size $EVAL_BATCH --output_path $dst > $dst/lm_eval.log 2>&1 ) || { echo "EVAL_FALLO $c"; return 1; }
  local res; res=$(find $dst -name 'results_*.json' | head -1)
  ( cd $EVAL && python evals/bpb_heldout/tools/bpb_ponderado.py "$res" ) > $dst/BPB.tmp 2>&1 && mv $dst/BPB.tmp $dst/BPB.txt \
    && echo "EVAL_OK $c $(tr '\n' ' ' < $dst/BPB.txt) $(date -u +%FT%TZ)" || return 1
  # Disco: el corte empaquetado lleva los mismos tensores de la red más su tabla; el corte sin tabla sobra.
  ( cd $OUT && sha256sum $c/model.safetensors >> $OUT/sha256_red_sin_tabla.txt ) && rm -f $OUT/$c/model.safetensors
}
CKS="ck_010 ck_025 ck_050 ck_075 ck_100"
(
  while true; do
    for c in $CKS; do evaluar $c; done
    todo=1; for c in $CKS; do [ -f $OUT/eval_bpb/$c/BPB.txt ] || todo=0; done
    [ $todo = 1 ] && break
    [ -f $OUT/ENTRENO_FALLO ] && break
    sleep 60
  done
  echo "EVALS_FIN $(date -u +%FT%TZ)"
) &
EVAL_PID=$!

# 4) Entreno completo: los argumentos de entreno_p2.sh de la #267 más --expert-ns-iters 5.
if [ ! -f $OUT/ENTRENO_OK ]; then
  TRAIN_ARGS="--preset alberti_v4_b_moe128g --seed 101 --max-rows 765000 --wrap-rows 500000 --batch 64 --micro 32 --cuts 10,25,50,75,100 --ademamix --save-raw-ck100 --ema-rate 0.0020 --ngram-dir $TAB --expert-ns-iters 5"
  echo "ENTRENO_INICIO $(date -u +%FT%TZ) $TRAIN_ARGS"
  mkdir -p $OUT; rm -f $OUT/ENTRENO_FALLO
  if python train_w7ng.py --out $OUT --cache-dir $CACHE $TRAIN_ARGS >> $R/ngj/train_$NAME.log 2>&1; then
    touch $OUT/ENTRENO_OK; echo "ENTRENO_OK $(date -u +%FT%TZ)"
  else
    touch $OUT/ENTRENO_FALLO; echo "FALLO_ENTRENO $(date -u +%FT%TZ)"; tail -40 $R/ngj/train_$NAME.log
  fi
fi
wait $EVAL_PID

# 5) Comprobaciones del corte final, en filas de entreno (nunca el examen): las de la #267 y la de la PR #149.
if [ -f $PK/ck_100/EMPAQUETADO_OK ]; then
  [ -f $OUT/comprueba_ngj_ck100.txt ] || python comprueba_ngj.py $PK/ck_100 > $OUT/comprueba_ngj_ck100.txt 2>&1
  echo "COMPRUEBA_NGJ $(grep -vE 'deprecated|Warning' $OUT/comprueba_ngj_ck100.txt | tr '\n' ' ' | cut -c1-600)"
  [ -f $OUT/pr149.json ] || python /root/pr149.py $PK/ck_100 $OUT/pr149.json > $OUT/pr149.log 2>&1
  echo "PR149 $(tr -d '\n' < $OUT/pr149.json 2>/dev/null | cut -c1-300)"
fi
( cd $PK && sha256sum ck_*/model.safetensors > $OUT/sha256_pk.txt ) 2>/dev/null
( cd $OUT && sha256sum ck_*/model.safetensors > $OUT/sha256_pesos.txt ) 2>/dev/null
echo "NGJ_FIN $(date -u +%FT%TZ)"
touch $R/ngj/TERMINADO $R/TERMINADO
