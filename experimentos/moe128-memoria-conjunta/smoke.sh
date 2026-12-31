#!/usr/bin/env bash
# Prueba corta del entreno conjunto: 20 pasos, cruzando el cambio de tabla S8 -> L0 (vuelta a la fila 0).
set -e
. ~/venv/bin/activate
cd ~/p2
rm -rf ~/smoke ~/smoke_pk
python train_w7ng.py --out ~/smoke --cache-dir /root/cache --preset alberti_v4_b_moe128g --seed 101 \
  --max-rows 1280 --wrap-rows 500000 --batch 64 --micro 32 --cuts 10,25,50,75,100 --ademamix --save-raw-ck100 \
  --ema-rate 0.0020 --ngram-dir /root/tablas --ngram-desplaza 499648
python empaqueta_ngj.py --run ~/smoke --tablas /root/tablas --salida ~/smoke_pk --cortes ck_100 --tabla S1
python prueba_ngj.py ~/smoke_pk/ck_100 ~/smoke/ck_100
echo SMOKE_OK
