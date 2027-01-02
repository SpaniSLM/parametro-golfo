#!/bin/bash
# E5F sobre llull-v6 (#329, Greg3001/minigolfo-llull-v6-s102@1acbd6fe): frases32 de la #284 en modo fijo en ck_100.
# Sigue preregistro_e5f.md, con su cambio de las 13:57 UTC: parche y variantes, medida de FLOPs (parada si lo añadido
# bajaría ck_075 del 74,5 %), identidad, PR #149, x0p (la #329 tal cual) y un único examen de e5f. Nada se sube desde aquí.
# Reutiliza el entorno de E3 en esta máquina (/root/venv, /root/parametro-golfo y la caché del entreno en /vol/hf).
set -uo pipefail
exec >> /root/job5f.log 2>&1
echo "INICIO $(date -u +%FT%TZ) e5f"
export PYTHONUTF8=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=/vol/hf
R=/root; EVAL=$R/parametro-golfo; C=$R/code5f; W=/vol/e5f; EVAL_BATCH=4
mkdir -p $W/eval $W/var $W/mod
if [ ! -f $C/e5f_parche.py ]; then mkdir -p $C && tar -xzf $R/code5f.tgz -C $C || { echo FALLO_TGZ; exit 1; }; fi
. $R/venv/bin/activate
python -c "import torch;print('TORCH',torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))"

# 1) Descarga de ck_100 de la #329, fichero a fichero contra el Hub.
if [ ! -f $W/DESCARGA_OK ]; then
  python $C/descarga_329.py $W/l6 > $W/descarga.log 2>&1 && touch $W/DESCARGA_OK \
    || { echo "FALLO_DESCARGA $(tail -3 $W/descarga.log | tr '\n' ' ' | cut -c1-400)"; exit 1; }
fi
echo "DESCARGA_OK $(grep -c ' ok$' $W/descarga.log) ficheros ok $(date -u +%FT%TZ)"

# 2) Parche y variantes (enlaces a los ficheros de la #329; solo cambian config.json y modeling_llull_mezcla.py).
python $C/e5f_parche.py $W/l6/ck_100/modeling_llull_mezcla.py $C/frases32.py $W/mod_e5f/modeling_llull_mezcla.py || { echo FALLO_PARCHE; exit 1; }
python $C/empaqueta_e5f.py $W/l6/ck_100 $W/var/e5f/ck_100 $W/mod_e5f/modeling_llull_mezcla.py --frases || { echo FALLO_EMPAQUETA; exit 1; }
python $C/empaqueta_e5f.py $W/l6/ck_100 $W/var/apagado/ck_100 $W/mod_e5f/modeling_llull_mezcla.py || { echo FALLO_EMPAQUETA; exit 1; }
( cd $W/var/e5f/ck_100 && sha256sum config.json modeling_llull_mezcla.py > $W/sha256_e5f_ck100.txt )
echo "VARIANTES_OK $(tr '\n' ' ' < $W/sha256_e5f_ck100.txt | cut -c1-200)"

# 3) Medida de FLOPs primero, y parada si lo añadido por las comprobaciones pasa del margen de ck_075.
if [ ! -f $W/cuentas.json ]; then
  [ -f $W/flops_329.json ] || HF_MODULES_CACHE=$W/mod/fl_329 python $C/flops_e5f.py $W/l6/ck_100 $W/flops_329.json > $W/flops.log 2>&1
  [ -f $W/flops_e5f.json ] || HF_MODULES_CACHE=$W/mod/fl_e5f python $C/flops_e5f.py $W/var/e5f/ck_100 $W/flops_e5f.json >> $W/flops.log 2>&1
  python $C/cuentas_e5f.py $W/flops_329.json $W/flops_e5f.json > $W/cuentas.tmp 2>&1 && mv $W/cuentas.tmp $W/cuentas.json \
    || { echo "FALLO_CUENTAS $(tail -3 $W/flops.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-500 $W/cuentas.tmp 2>/dev/null)"; exit 1; }
fi
echo "CUENTAS_OK $(cut -c1-600 $W/cuentas.json)"

# 4) Identidad: el parche apagado da la salida de la #329 (criterio de E3: compara_identidad.py).
if [ ! -f $W/identidad.txt ]; then
  { [ -f $W/id_329.pt ] || HF_MODULES_CACHE=$W/mod/id_329 python $C/identidad_e5f.py $W/l6/ck_100 $W/id_329.pt; } >> $W/identidad.log 2>&1 \
  && { [ -f $W/id_329_bis.pt ] || HF_MODULES_CACHE=$W/mod/id_329 python $C/identidad_e5f.py $W/l6/ck_100 $W/id_329_bis.pt; } >> $W/identidad.log 2>&1 \
  && { [ -f $W/id_apagado.pt ] || HF_MODULES_CACHE=$W/mod/id_apagado python $C/identidad_e5f.py $W/var/apagado/ck_100 $W/id_apagado.pt; } >> $W/identidad.log 2>&1 \
  && python $C/compara_identidad.py $W/id_329.pt $W/id_329_bis.pt $W/id_apagado.pt > $W/identidad.tmp 2>&1 && mv $W/identidad.tmp $W/identidad.txt \
  || { echo "FALLO_IDENTIDAD $(tail -3 $W/identidad.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-400 $W/identidad.tmp 2>/dev/null)"; exit 1; }
fi
echo "IDENTIDAD_OK $(cat $W/identidad.txt)"

# 5) PR #149 sobre E5F y sobre la #329, en la misma prueba.
[ -f $W/pr149_e5f.json ] || HF_MODULES_CACHE=$W/mod/pr149_e5f python $C/pr149.py $W/var/e5f/ck_100 $W/pr149_e5f.json > $W/pr149.log 2>&1
[ -f $W/pr149_329.json ] || HF_MODULES_CACHE=$W/mod/pr149_329 python $C/pr149.py $W/l6/ck_100 $W/pr149_329.json >> $W/pr149.log 2>&1
python $C/compara_pr149_e5f.py $W/pr149_e5f.json $W/pr149_329.json > $W/pr149_criterio.json 2>&1 \
  || { echo "FALLO_PR149 $(tail -3 $W/pr149.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-500 $W/pr149_criterio.json)"; exit 1; }
echo "PR149_OK $(cut -c1-700 $W/pr149_criterio.json)"

# 6) Exámenes: x0p y después e5f. Oficial: lm-eval 0.4.13, FP32, prefix_token_id=1, ventana 1000.
examen() {  # $1 = nombre, $2 = directorio del corte
  local dst=$W/eval/$1
  [ -f $dst/BPB.txt ] && return 0
  rm -rf $dst; mkdir -p $dst
  local b
  for b in $EVAL_BATCH 1; do
    ( cd $EVAL && HF_MODULES_CACHE=$W/mod/ex_$1 python -m lm_eval --model hf \
        --model_args pretrained=$2,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
        --tasks spanislm_bpb_heldout --include_path $EVAL/evals/bpb_heldout/tasks \
        --batch_size $b --output_path $dst > $dst/lm_eval.log 2>&1 ) && break
    echo "EXAMEN_REINTENTO $1 batch=$b $(grep -m1 -E 'Error|error' $dst/lm_eval.log | cut -c1-200)"
    rm -rf $dst/*/ 2>/dev/null
    [ $b = 1 ] && { echo "EXAMEN_FALLO $1"; return 1; }
  done
  local res; res=$(find $dst -name 'results_*.json' | head -1)
  ( cd $EVAL && python evals/bpb_heldout/tools/bpb_ponderado.py "$res" ) > $dst/BPB.tmp 2>&1 && mv $dst/BPB.tmp $dst/BPB.txt \
    && echo "EXAMEN_OK $1 batch=$b $(date -u +%FT%TZ)"
}
examen x0p $W/l6/ck_100 || exit 1
examen e5f $W/var/e5f/ck_100 || exit 1
echo "FIN $(date -u +%FT%TZ)"
touch $W/TERMINADO
