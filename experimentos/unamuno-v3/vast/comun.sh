# Funciones comunes de los scripts de vast/ (se cargan con `source`). W = carpeta de trabajo de la máquina.
export W=${W:-/workspace/unamuno-v3}
cd "$W"
EXP=pg/experimentos/unamuno-v3
source "$EXP/vast/plan.env"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="$W/venv/bin/python"
TRAIN="$W/$EXP/train_w7.py"

# filas_full <e32|e64>: filas del run completo planificadas en plan.env
filas_full() { local v="ROWS_FULL_$(echo "$1" | tr a-z A-Z)"; echo "${!v:?no hay $v en plan.env}"; }

# entrenar <preset: e32|e64> <filas> <salida> <cortes> [flags extra...]   (PREFIJO="timeout 1800" opcional)
# Receta de alberti-v4 (PR #193): AdEMAMix, EMA 0,0020, semilla 101, batch 64, 500.000 filas distintas.
# Entrena en float: el QAT ternario solo se activa pasando --tq2-start y --tq2-full como flags extra.
entrenar() {
  local preset=$1 filas=$2 out=$3 cortes=$4; shift 4
  mkdir -p "$out"
  ${PREFIJO:-} "$PY" "$TRAIN" --preset "unamuno_v3_$preset" --out "$out" --cache-dir "$W/cache" \
    --seed 101 --max-rows "$filas" --wrap-rows 500000 --batch "$BATCH" --micro "${MICRO_OVERRIDE:-$MICRO}" \
    --cuts "$cortes" --ademamix --ema-rate 0.0020 "$@"
}

# evaluar_ck <checkpoint> <salida>: examen oficial v1.2 (lm-eval 0.4.13, prefix_token_id=1).
# batch_size 2: la evaluación FP32 materializa los pesos de los expertos por token
# (2 x N x 3 x 256 x 512 en FP32, ~3 GB por cada 1.000 tokens), así que lotes grandes no caben en 32 GB.
evaluar_ck() {
  (cd pg && "$PY" -m lm_eval --model hf \
    --model_args "pretrained=$1,prefix_token_id=1,trust_remote_code=True" \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
    --batch_size "${EVAL_BATCH:-2}" --device cuda:0 --output_path "$2" \
    && "$PY" evals/bpb_heldout/tools/bpb_ponderado.py "$2")
}
