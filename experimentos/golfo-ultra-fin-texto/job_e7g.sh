#!/bin/bash
# E7-G (contingencia de golfo-ultra-fin-texto) sobre Brétema v13a (rubenfb23, #341/#342, base #335;
# rubenfb23/bretema-v13a-minigolfo-s101@c4f0a5b0): exactamente la receta E7 (ln 256 a <bos>/<eos> al final de ck_100),
# con su propio x0', las mismas puertas y un solo examen. Sigue preregistro_e7.md («Contingencia E7-G») y sus enmiendas,
# en una sola GPU y en este orden:
#   sonda de memoria (fija el lote de x0 y e7) → FLOPs y cuentas → identidad → PR #149 → x0 → e7.
# Si falla una puerta, e7 no se examina. Si x0 sale fuera de tolerancia, se para antes de e7 (se corrige el entorno y
# se repite x0 una vez). Nada se sube desde aquí. Idempotente: se salta lo ya hecho.
# HASTA=preparar se para antes de la primera pasada de red (entorno, descarga y variantes).
set -uo pipefail
source ${JOB_ENV:-/root/job_e7g.env}
exec >> ${LOG_E7G:-/root/job_e7g.log} 2>&1
echo "INICIO $(date -u +%FT%TZ) $NAME ${HASTA:-todo}"
export DEBIAN_FRONTEND=noninteractive PYTHONUTF8=1 HF_HUB_DISABLE_TELEMETRY=1
R=/root; V=$R/venv; EVAL=$R/parametro-golfo; C=${C_E7G:-$R/code_e7g}; W=${W:-/root/w}; G=${GPU:-0}; W0=${W0:-/vol/e7}
EVAL_REF=fdea74b
OFICIAL=0.9313125058963346  # bpb/ck_100.json del envío #342
mkdir -p $W/eval $W/var $W/mod
export HF_HOME=${HF_HOME_E7:-$W/hf}
if [ ! -f $R/ENTORNO_OK ]; then
  apt-get update -qq && apt-get install -y -qq python3.12-venv python3-dev git build-essential >/dev/null || { echo FALLO_APT; exit 1; }
  rm -rf $EVAL
  git clone -q https://github.com/cervanteslabs/parametro-golfo.git $EVAL && git -C $EVAL checkout -q $EVAL_REF || { echo FALLO_GIT_EVAL; exit 1; }
  python3 -m venv $V && . $V/bin/activate && pip install -q --upgrade pip
  pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 || { echo FALLO_TORCH; exit 1; }
  pip install -q transformers==4.57.6 'lm_eval[hf]==0.4.13' datasets==4.4.2 'safetensors>=0.4.5' pyarrow \
    'huggingface_hub>=0.28.0' 'accelerate>=1.2.0' 'numpy>=1.26.0' || { echo FALLO_PIP; exit 1; }
  touch $R/ENTORNO_OK
fi
rm -rf $C; mkdir -p $C && tar -xzf $R/code_e7g.tgz -C $C || { echo FALLO_TGZ; exit 1; }
echo "CODIGO $(cd $C && sha256sum *.py *.sh | awk '{print $2":"substr($1,1,12)}' | tr '\n' ' ')"
. $V/bin/activate
pip freeze > $W/pip_freeze.txt; nvidia-smi > $W/nvidia_smi.txt
echo "EVAL $(git -C $EVAL log -1 --format=%h) $(python -c "import torch,transformers,lm_eval,datasets;print('torch',torch.__version__,torch.version.cuda,'transformers',transformers.__version__,'lm_eval',lm_eval.__version__,'datasets',datasets.__version__,torch.cuda.get_device_name($G))")"

# 1) ck_100 de v13a: sus dos ficheros propios contra el Hub; el resto, la copia comprobada de la #335 (W0).
[ -f $W0/DESCARGA_OK ] || { echo "FALLO_SIN_BASE_335 $W0"; exit 1; }
if [ ! -f $W/DESCARGA_OK ]; then
  python $C/descarga_v13a.py $W0/base/ck_100 $W/base/ck_100 > $W/descarga.log 2>&1 && touch $W/DESCARGA_OK \
    || { echo "FALLO_DESCARGA $(tail -3 $W/descarga.log | tr '\n' ' ' | cut -c1-400)"; exit 1; }
fi
echo "DESCARGA_OK $(tail -1 $W/descarga.log) $(date -u +%FT%TZ)"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

# 2) Variantes: enlace a los pesos; solo cambian config.json y el módulo nuevo.
python $C/empaqueta_e7g.py $W/base/ck_100 $W/var/e7/ck_100 $C/modeling_fin_texto.py e7 || { echo FALLO_EMPAQUETA; exit 1; }
python $C/empaqueta_e7g.py $W/base/ck_100 $W/var/apagado/ck_100 $C/modeling_fin_texto.py apagado || { echo FALLO_EMPAQUETA; exit 1; }
( cd $W/var/e7/ck_100 && sha256sum config.json modeling_fin_texto.py modeling_golfo_ultra.py configuration_golfo_ultra.py > $W/sha256_e7_ck100.txt )
echo "VARIANTES_OK $(tr '\n' ' ' < $W/sha256_e7_ck100.txt | cut -c1-300)"
[ "${HASTA:-todo}" = preparar ] && { echo "PREPARADO $(date -u +%FT%TZ)"; exit 0; }

enG() { CUDA_VISIBLE_DEVICES=$G HF_MODULES_CACHE=$W/mod/$1 "${@:2}"; }
huella() {  # puerta 1: cada .py que de verdad cargó un proceso ($1 = su caché de módulos) es el de su variante ($2)
  local n=0 f g
  for f in $2/*.py; do
    for g in $(find $1 -path '*transformers_modules*' -name "$(basename $f)"); do
      [ "$(sha256sum < $g)" = "$(sha256sum < $f)" ] || { echo "FALLO_HUELLA_MODULO $g"; return 1; }
      n=$((n+1))
    done
  done
  [ $n -ge 2 ] || { echo "FALLO_HUELLA_MODULO sin copias en $1"; return 1; }
  echo "HUELLA_MODULO_OK $(basename $1) $n"
}

# 3) Sonda de memoria: fija el lote de x0 y de e7.
if [ ! -f $W/sonda_e7.json ]; then
  enG sonda python $C/sonda_e7.py $W/var/e7/ck_100 $W/sonda_e7.json > $W/sonda.log 2>&1 \
    || { echo "FALLO_SONDA $(tail -3 $W/sonda.log | tr '\n' ' ' | cut -c1-400)"; exit 1; }
fi
LOTE=$(python -c "import json;print(json.load(open('$W/sonda_e7.json'))['lote'])")
echo "SONDA_OK lote=$LOTE $(tr '\n' ' ' < $W/sonda_e7.json | cut -c1-400)"

# 4) FLOPs y cuentas (parada si C > 1e14).
if [ ! -f $W/cuentas.json ]; then
  [ -f $W/flops_publicado.json ] || enG fl_pub python $C/flops_e7.py $W/base/ck_100 $W/flops_publicado.json > $W/flops.log 2>&1
  [ -f $W/flops_e7.json ] || enG fl_e7 python $C/flops_e7.py $W/var/e7/ck_100 $W/flops_e7.json >> $W/flops.log 2>&1
  python $C/cuentas_e7g.py $W/flops_publicado.json $W/flops_e7.json > $W/cuentas.tmp 2>&1 && mv $W/cuentas.tmp $W/cuentas.json \
    || { echo "FALLO_CUENTAS $(tail -3 $W/flops.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-500 $W/cuentas.tmp 2>/dev/null)"; exit 1; }
fi
echo "CUENTAS_OK $(cut -c1-700 $W/cuentas.json)"

# 5) Identidad del apagado y rama encendida frente a float64 (puertas 2 y 3).
if [ ! -f $W/identidad.txt ]; then
  { [ -f $W/id_pub.pt ] || enG id_pub python $C/identidad_e7.py $W/base/ck_100 $W/id_pub.pt; } >> $W/identidad.log 2>&1 \
  && { [ -f $W/id_pub_bis.pt ] || enG id_pub python $C/identidad_e7.py $W/base/ck_100 $W/id_pub_bis.pt; } >> $W/identidad.log 2>&1 \
  && { [ -f $W/id_apagado.pt ] || enG id_apagado python $C/identidad_e7.py $W/var/apagado/ck_100 $W/id_apagado.pt; } >> $W/identidad.log 2>&1 \
  && { [ -f $W/id_e7.pt ] || enG id_e7 python $C/identidad_e7.py $W/var/e7/ck_100 $W/id_e7.pt; } >> $W/identidad.log 2>&1 \
  && python $C/compara_identidad_e7.py $W/id_pub.pt $W/id_pub_bis.pt $W/id_apagado.pt $W/id_e7.pt > $W/identidad.tmp 2>&1 \
  && mv $W/identidad.tmp $W/identidad.txt \
  || { echo "FALLO_IDENTIDAD $(tail -3 $W/identidad.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-600 $W/identidad.tmp 2>/dev/null)"; exit 1; }
fi
echo "IDENTIDAD_OK $(cat $W/identidad.txt)"
huella $W/mod/id_pub $W/base/ck_100 && huella $W/mod/id_apagado $W/var/apagado/ck_100 \
  && huella $W/mod/id_e7 $W/var/e7/ck_100 || exit 1

# 6) PR #149 sobre e7 y sobre el publicado, en la misma prueba.
[ -f $W/pr149_e7.json ] || enG pr149_e7 python $C/pr149.py $W/var/e7/ck_100 $W/pr149_e7.json > $W/pr149.log 2>&1
[ -f $W/pr149_pub.json ] || enG pr149_pub python $C/pr149.py $W/base/ck_100 $W/pr149_pub.json >> $W/pr149.log 2>&1
python $C/compara_pr149_e7.py $W/pr149_e7.json $W/pr149_pub.json > $W/pr149_criterio.json 2>&1 \
  || { echo "FALLO_PR149 $(tail -3 $W/pr149.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-500 $W/pr149_criterio.json)"; exit 1; }
echo "PR149_OK $(cut -c1-600 $W/pr149_criterio.json)"

examen() {  # $1 = nombre, $2 = directorio del corte
  local dst=$W/eval/$1
  [ -f $dst/BPB.txt ] && return 0
  rm -rf $dst; mkdir -p $dst
  echo "EXAMEN_INICIO $1 lote=$LOTE $(date -u +%FT%TZ)"
  ( cd $EVAL && CUDA_VISIBLE_DEVICES=$G HF_MODULES_CACHE=$W/mod/ex_$1 python -m lm_eval --model hf \
      --model_args pretrained=$2,prefix_token_id=1,max_length=1000,trust_remote_code=True,dtype=float32 \
      --tasks spanislm_bpb_heldout --include_path $EVAL/evals/bpb_heldout/tasks \
      --batch_size $LOTE --output_path $dst > $dst/lm_eval.log 2>&1 ) \
    || { echo "EXAMEN_FALLO $1 $(grep -m1 -E 'Error|error' $dst/lm_eval.log | cut -c1-200)"; return 1; }
  local res; res=$(find $dst -name 'results_*.json' | head -1)
  ( cd $EVAL && python evals/bpb_heldout/tools/bpb_ponderado.py "$res" ) > $dst/BPB.tmp 2>&1 && mv $dst/BPB.tmp $dst/BPB.txt \
    && echo "EXAMEN_OK $1 $(date -u +%FT%TZ)"
  huella $W/mod/ex_$1 $2
}
pond() { python -c "import json,glob;r=json.load(open(glob.glob('$W/eval/$1/**/results_*.json',recursive=True)[0]))['results'];b={l:r[f'spanislm_bpb_{l}']['bits_per_byte,none'] for l in ('es','ca','gl','eu')};print(repr(0.4*b['es']+0.2*(b['ca']+b['gl']+b['eu'])))"; }

# 7) x0 (el ck_100 publicado tal cual) y su tolerancia, antes del único examen de e7.
examen x0 $W/base/ck_100 || exit 1
X0=$(pond x0)
python -c "import sys;sys.exit(0 if abs($X0-$OFICIAL)<=1e-5 else 1)" \
  || { echo "X0_FUERA_DE_TOLERANCIA $X0 (se para: corregir el entorno y repetir x0 una vez)"; exit 1; }
echo "X0_EN_TOLERANCIA $X0"

# 8) El único examen de e7 y la regla de envío.
examen e7 $W/var/e7/ck_100 || exit 1
E7=$(pond e7)
python -c "import sys;sys.exit(0 if $E7 < min($OFICIAL, $X0) else 1)" && echo "REGLA_CUMPLIDA e7=$E7 x0=$X0" \
  || echo "REGLA_NO_CUMPLIDA e7=$E7 x0=$X0"
echo "FIN_E7G $(date -u +%FT%TZ)"
touch $R/TERMINADO_E7G
