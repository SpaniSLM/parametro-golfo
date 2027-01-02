#!/bin/bash
# Desde la raíz del repositorio, con el primer parquet en datos/data/.
set -euo pipefail
exec python -B -u experimentos/ns5-path4-sa5/train_w7.py \
    --out resultados/ns5-path4-sa5 --cache-dir resultados/ns5-path4-cache \
    --preset alberti_v4_b_moe128g --seed 101 --max-rows 765000 --wrap-rows 500000 \
    --batch 64 --micro 8 --micro-after 1110 --micro16-until 1320 --cuda-gib 46 \
    --cuts 10,25,50,75,100 --ademamix --ema-rate .002 --expert-ns-iters 5 \
    --cfg path_group=4 --sa-gamma 5 --fast-ops --no-compile "$@"
