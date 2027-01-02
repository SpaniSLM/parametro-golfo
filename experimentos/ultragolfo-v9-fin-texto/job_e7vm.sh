#!/bin/bash
# E7V+M (golfo-ultra-fin-texto, enmienda 5): la receta de E7+M sobre UltraGolfo-v9 (#347/#348): 0,95·p100(v9) +
# 0,05·p075 con el ck_075 publicado de v9 tal cual (carpeta plana: prev__model.safetensors y e7_prev_config), y
# después ln 256 a <bos>/<eos>. Solo corre si E7+M cumplió su regla (REGLA_M_CUMPLIDA en su log) y E7' sobre v9 la
# suya (REGLA_CUMPLIDA en el log de job_e7v.sh), en la misma GPU y con el mismo entorno, después del examen de E7':
#   descarga de su ck_075 → variantes → sonda (su lote; si difiere del de E7', se declara) → FLOPs y cuentas →
#   identidad (α = 0 frente a E7'; rama frente a float64) → PR #149 → el único examen de E7V+M → regla.
# HASTA=preparar se para antes de la primera pasada de red (descarga y variantes). Nada se sube desde aquí.
set -uo pipefail
source ${JOB_ENV:-/root/job_e7v.env}
exec >> ${LOG_E7VM:-/root/job_e7vm.log} 2>&1
echo "INICIO $(date -u +%FT%TZ) $NAME e7vm ${HASTA:-todo}"
export PYTHONUTF8=1 HF_HUB_DISABLE_TELEMETRY=1
R=/root; V=$R/venv; EVAL=$R/parametro-golfo; C=${C_E7VM:-$R/code_e7vm}; W=${W:-/root/w}; G=${GPU:-0}
export HF_HOME=${HF_HOME_E7:-$W/hf}
[ -f $R/ENTORNO_OK ] || { echo FALLO_SIN_ENTORNO; exit 1; }
rm -rf $C; mkdir -p $C && tar -xzf $R/code_e7vm.tgz -C $C || { echo FALLO_TGZ; exit 1; }
echo "CODIGO $(cd $C && sha256sum *.py *.sh | awk '{print $2":"substr($1,1,12)}' | tr '\n' ' ')"
. $V/bin/activate

# 1) ck_075 de v9: descarga (o comprobación) contra el Hub.
[ -f $W/DESCARGA_OK ] || { echo "FALLO_SIN_BASE $W"; exit 1; }
if [ ! -f $W/DESCARGA075_OK ]; then
  python $C/descarga_v9.py $W/base ck_075 > $W/descarga075.log 2>&1 && touch $W/DESCARGA075_OK \
    || { echo "FALLO_DESCARGA $(tail -3 $W/descarga075.log | tr '\n' ' ' | cut -c1-400)"; exit 1; }
fi
echo "DESCARGA075_OK $(tail -1 $W/descarga075.log)"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

# 2) Variantes: e7vm (α = 0,05) y e7vm0 (α = 0), en carpeta plana.
for v in e7vm e7vm0; do
  python $C/empaqueta_e7vm.py $W/base/ck_100 $W/base/ck_075 $W/var/$v/ck_100 $C $v \
    || { echo FALLO_EMPAQUETA; exit 1; }
done
( cd $W/var/e7vm/ck_100 && sha256sum config.json modeling_fin_texto_mezcla.py modeling_fin_texto.py \
    modeling_golfo_ultra.py configuration_golfo_ultra.py > $W/sha256_e7vm_ck100.txt )
echo "VARIANTES_OK $(tr '\n' ' ' < $W/sha256_e7vm_ck100.txt | cut -c1-400)"
[ "${HASTA:-todo}" = preparar ] && { echo "PREPARADO $(date -u +%FT%TZ)"; exit 0; }

grep -q "^REGLA_M_CUMPLIDA" ${LOG_E7M:-/root/job_e7m.log} || { echo "NO_SE_EXAMINA: E7+M no cumplió su regla"; exit 0; }
grep -q "^REGLA_CUMPLIDA" ${LOG_E7V:-/root/job_e7v.log} || { echo "NO_SE_EXAMINA: E7' sobre v9 no cumplió su regla"; exit 0; }
X0=$(grep "^REGLA_CUMPLIDA" ${LOG_E7V:-/root/job_e7v.log} | tail -1 | sed 's/.* x0=//')
E7=$(grep "^REGLA_CUMPLIDA" ${LOG_E7V:-/root/job_e7v.log} | tail -1 | sed 's/.*e7=\([^ ]*\) .*/\1/')
echo "E7'=$E7 X0'=$X0"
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

# 3) Sonda de memoria de e7vm: su lote.
if [ ! -f $W/sonda_e7vm.json ]; then
  enG sonda_vm python $C/sonda_e7.py $W/var/e7vm/ck_100 $W/sonda_e7vm.json > $W/sonda_vm.log 2>&1 \
    || { echo "FALLO_SONDA $(tail -3 $W/sonda_vm.log | tr '\n' ' ' | cut -c1-400)"; exit 1; }
fi
LOTE=$(python -c "import json;print(json.load(open('$W/sonda_e7vm.json'))['lote'])")
LOTE7=$(python -c "import json;print(json.load(open('$W/sonda_e7.json'))['lote'])")
echo "SONDA_OK lote=$LOTE (E7': $LOTE7) $(tr '\n' ' ' < $W/sonda_e7vm.json | cut -c1-400)"
[ "$LOTE" = "$LOTE7" ] || echo "LOTE_DISTINTO_DECLARAR e7vm=$LOTE e7v=$LOTE7"

# 4) FLOPs y cuentas de E7V+M (parada si lo añadido pasa de 1e14 o si ck_075 baja del 74,5 %).
if [ ! -f $W/cuentas_vm.json ]; then
  [ -f $W/flops_e7vm.json ] || enG fl_e7vm python $C/flops_e7.py $W/var/e7vm/ck_100 $W/flops_e7vm.json > $W/flops_vm.log 2>&1
  python $C/cuentas_e7vm.py $W/cuentas.json $W/flops_e7vm.json > $W/cuentas_vm.tmp 2>&1 && mv $W/cuentas_vm.tmp $W/cuentas_vm.json \
    || { echo "FALLO_CUENTAS $(tail -3 $W/flops_vm.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-500 $W/cuentas_vm.tmp 2>/dev/null)"; exit 1; }
fi
echo "CUENTAS_OK $(cut -c1-800 $W/cuentas_vm.json)"

# 5) Identidad: α = 0 frente a E7' y rama frente a float64 sobre las salidas publicadas de ck_100 y ck_075 de v9.
if [ ! -f $W/identidad_vm.txt ]; then
  { [ -f $W/id_pub075.pt ] || enG id_pub075 python $C/identidad_e7.py $W/base/ck_075 $W/id_pub075.pt; } >> $W/identidad_vm.log 2>&1 \
  && { [ -f $W/id_e7vm0.pt ] || enG id_e7vm0 python $C/identidad_e7.py $W/var/e7vm0/ck_100 $W/id_e7vm0.pt; } >> $W/identidad_vm.log 2>&1 \
  && { [ -f $W/id_e7vm.pt ] || enG id_e7vm python $C/identidad_e7.py $W/var/e7vm/ck_100 $W/id_e7vm.pt; } >> $W/identidad_vm.log 2>&1 \
  && python $C/compara_identidad_e7m.py $W/id_pub.pt $W/id_pub_bis.pt $W/id_pub075.pt $W/id_e7.pt $W/id_e7vm0.pt $W/id_e7vm.pt \
       > $W/identidad_vm.tmp 2>&1 \
  && mv $W/identidad_vm.tmp $W/identidad_vm.txt \
  || { echo "FALLO_IDENTIDAD $(tail -3 $W/identidad_vm.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-600 $W/identidad_vm.tmp 2>/dev/null)"; exit 1; }
fi
echo "IDENTIDAD_OK $(cat $W/identidad_vm.txt)"
huella $W/mod/id_pub075 $W/base/ck_075 && huella $W/mod/id_e7vm0 $W/var/e7vm0/ck_100 \
  && huella $W/mod/id_e7vm $W/var/e7vm/ck_100 || exit 1

# 6) PR #149 sobre e7vm, frente al publicado (v9) de la misma prueba de E7-G.
[ -f $W/pr149_e7vm.json ] || enG pr149_e7vm python $C/pr149.py $W/var/e7vm/ck_100 $W/pr149_e7vm.json > $W/pr149_vm.log 2>&1
python $C/compara_pr149_e7.py $W/pr149_e7vm.json $W/pr149_pub.json > $W/pr149_criterio_vm.json 2>&1 \
  || { echo "FALLO_PR149 $(tail -3 $W/pr149_vm.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-500 $W/pr149_criterio_vm.json)"; exit 1; }
echo "PR149_OK $(cut -c1-600 $W/pr149_criterio_vm.json)"

# 7) El único examen de E7V+M y su regla.
dst=$W/eval/e7vm
if [ ! -f $dst/BPB.txt ]; then
  rm -rf $dst; mkdir -p $dst
  echo "EXAMEN_INICIO e7vm lote=$LOTE $(date -u +%FT%TZ)"
  ( cd $EVAL && CUDA_VISIBLE_DEVICES=$G HF_MODULES_CACHE=$W/mod/ex_e7vm python -m lm_eval --model hf \
      --model_args pretrained=$W/var/e7vm/ck_100,prefix_token_id=1,max_length=1000,trust_remote_code=True,dtype=float32 \
      --tasks spanislm_bpb_heldout --include_path $EVAL/evals/bpb_heldout/tasks \
      --batch_size $LOTE --output_path $dst > $dst/lm_eval.log 2>&1 ) \
    || { echo "EXAMEN_FALLO e7vm $(grep -m1 -E 'Error|error' $dst/lm_eval.log | cut -c1-200)"; exit 1; }
  res=$(find $dst -name 'results_*.json' | head -1)
  ( cd $EVAL && python evals/bpb_heldout/tools/bpb_ponderado.py "$res" ) > $dst/BPB.tmp 2>&1 && mv $dst/BPB.tmp $dst/BPB.txt \
    && echo "EXAMEN_OK e7vm $(date -u +%FT%TZ)"
  huella $W/mod/ex_e7vm $W/var/e7vm/ck_100 || exit 1
fi
EM=$(python -c "import json,glob;r=json.load(open(glob.glob('$dst/**/results_*.json',recursive=True)[0]))['results'];b={l:r[f'spanislm_bpb_{l}']['bits_per_byte,none'] for l in ('es','ca','gl','eu')};print(repr(0.4*b['es']+0.2*(b['ca']+b['gl']+b['eu'])))")
python -c "import sys;sys.exit(0 if $EM < min($E7, $X0) else 1)" && echo "REGLA_VM_CUMPLIDA e7vm=$EM e7v=$E7 x0v=$X0" \
  || echo "REGLA_VM_NO_CUMPLIDA e7vm=$EM e7v=$E7 x0v=$X0"
echo "FIN_E7VM $(date -u +%FT%TZ)"
touch $R/TERMINADO_E7VM
