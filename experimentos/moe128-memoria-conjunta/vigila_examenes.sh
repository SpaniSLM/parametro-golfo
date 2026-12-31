#!/usr/bin/env bash
# Segun salen los cortes del entreno, les mete su tabla y los examina (a la vez que sigue el entreno).
. ~/venv/bin/activate
export PYTHONUTF8=1
for ck in ${CORTES:-ck_010 ck_025 ck_050 ck_075 ck_100}; do
  while [ ! -f ~/run_p2/$ck/model.safetensors ]; do sleep 30; done
  sleep 15
  (cd ~/p2 && python empaqueta_ngj.py --run ~/run_p2 --tablas /root/tablas --salida ~/run_p2_pk --cortes $ck) >> ~/vigila.log 2>&1
  (cd ~/pg && python evals/bpb_heldout/tools/evaluar_ejecucion.py ~/run_p2_pk --salida ~/eval_p2/$ck --cortes $ck \
    --model-args-extra "trust_remote_code=True,dtype=float32" --batch-size 8 > ~/log_evalp2_$ck.txt 2>&1; \
    echo "$ck examen terminado" >> ~/vigila.log) &
done
wait
echo FIN_VIGILA >> ~/vigila.log
