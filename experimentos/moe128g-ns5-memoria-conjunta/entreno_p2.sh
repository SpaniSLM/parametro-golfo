#!/usr/bin/env bash
# Entreno completo: moe128 desde cero + memoria de n-gramas conjunta. Reanuda solo desde out/_resume si se corta.
. ~/venv/bin/activate
cd ~/p2
python train_w7ng.py --out ~/run_p2 --cache-dir /root/cache --preset alberti_v4_b_moe128g --seed 101 \
  --max-rows 765000 --wrap-rows 500000 --batch 64 --micro 32 --cuts 10,25,50,75,100 --ademamix --save-raw-ck100 \
  --ema-rate 0.0020 --ngram-dir /root/tablas
echo FIN_ENTRENO
