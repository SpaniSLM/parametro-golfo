# Funciones comunes de los scripts de vast/ (se cargan con `source`). W = carpeta de trabajo de la máquina.
export W=${W:-/workspace/alberti-v4-mhc4}
cd "$W"
source pg/experimentos/alberti-v4-mhc4/vast/plan.env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="$W/venv/bin/python"
TRAIN="$W/pg/experimentos/alberti-v4-mhc4/train_w7.py"

# entrenar <brazo: alberti|mhc> <filas> <salida> <cortes> [flags extra...]   (PREFIJO="timeout 1800" opcional)
# Receta de alberti-v4 (PR #193): preset B, AdEMAMix, EMA 0,0020, semilla 101, batch 64, 500.000 filas distintas.
entrenar() {
  local brazo=$1 filas=$2 out=$3 cortes=$4; shift 4
  local n=1; [ "$brazo" = mhc ] && n=4
  mkdir -p "$out"
  ${PREFIJO:-} "$PY" "$TRAIN" --preset alberti_v4_b --mhc-streams "$n" --out "$out" --cache-dir "$W/cache" \
    --seed 101 --max-rows "$filas" --wrap-rows 500000 --batch "$BATCH" --micro "${MICRO_OVERRIDE:-$MICRO}" \
    --cuts "$cortes" --ademamix --ema-rate 0.0020 "$@"
}

# evaluar_ck <checkpoint> <salida>: examen oficial v1.2 (lm-eval 0.4.13, prefix_token_id=1).
# batch_size 2: la evaluación FP32 de alberti-v4 materializa los pesos de los expertos por token
# (2 x N x 3 x 320 x 512 en FP32, ~4 GB por cada 1.000 tokens), así que lotes grandes no caben en 32 GB.
evaluar_ck() {
  (cd pg && "$PY" -m lm_eval --model hf \
    --model_args "pretrained=$1,prefix_token_id=1,trust_remote_code=True" \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
    --batch_size "${EVAL_BATCH:-2}" --device cuda:0 --output_path "$2" \
    && "$PY" evals/bpb_heldout/tools/bpb_ponderado.py "$2")
}
