#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${PYTHON:=/home/fernando/parametro-golfo/.venv/bin/python}"
output=${1:?Provide an output directory}
mkdir -p "$output"
output=$(realpath "$output")
exec 9>"$output/queue.lock"
flock -n 9 || { echo "A queue already owns $output" >&2; exit 1; }
log() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$output/status.log"; }
trap 'rc=$?; log "ERROR ($rc), line $LINENO"' ERR
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

"$PYTHON" tokenizer/spanislm-16k-baseline/verify.py
for rate in 0.006 0.012 0.020; do
    log "Calibrating official NorMuon at matrix LR $rate (49.92M tokens)"
    run="$output/calibration/$rate"
    mkdir -p "$run"
    if [[ -s "$run/summary.json" ]]; then
        log "Reusing completed calibration $rate"
        continue
    fi
    if "$PYTHON" -m experiments.moe_copy.train --arm D --steps 520 --matrix-lr "$rate" --output "$run" \
        2>&1 | tee -a "$run/console.log"; then
        log "Finished calibration $rate"
    else
        log "Calibration $rate failed; its output is in $run/console.log"
    fi
done
rate=$("$PYTHON" -m experiments.moe_copy.select_lr "$output")
log "Selected matrix LR $rate by internal validation; training from scratch on 500,000 rows"
"$PYTHON" -m experiments.moe_copy.train --arm D --full --matrix-lr "$rate" --output "$output/run"
"$PYTHON" evals/bpb_heldout/tools/verify_bpb_heldout.py
log 'Evaluating the five official checkpoints'
"$PYTHON" evals/bpb_heldout/tools/evaluar_ejecucion.py "$output/run" --salida "$output/eval" \
    --batch-size 4 --device cuda:0 --model-args-extra dtype=float32,trust_remote_code=True
log 'Full training and all five evaluations complete'
