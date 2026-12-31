# Ablaciones de LatentMoE en H100 NVL

Tres variantes sobre `latentmoe_a4_mini` del [PR #182](https://github.com/cervanteslabs/parametro-golfo/pull/182), con semilla 101, 500 M tokens, contexto 1000, batch 80 y microbatch 40. Evaluación oficial BPB en FP32, con token de prefijo 1. Los valores del control proceden del PR #182.

| Variante | FLOPs | 50 M | 125 M | 250 M | 375 M | 500 M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control a4_mini | 1,461e17 | 1,3227 | 1,2218 | 1,1917 | 1,0497 | 1,0285 |
| Multi-Head (4 grupos de 32, top-3 por grupo) | 1,490e17 | 1,3244 | 1,2321 | 1,1165 | 1,0585 | 1,0383 |
| Null Experts (128 reales + 32 nulos, top-15) | 1,467e17 | 1,3237 | 1,2196 | 1,1006 | 1,0508 | 1,0302 |
| Block AttnRes (4 bloques de 3 capas) | 1,461e17 | 1,3229 | 1,1942 | 3,3061 | 7,7202 | 2,0639 |

Null Experts fue la mejor variante al final. Activó 11,838 expertos reales en promedio. Block AttnRes tuvo el mejor corte temprano de las tres variantes, pero alrededor del paso 2700 sufrió una explosión de gradientes. Reducir la tasa de aprendizaje de sus consultas y probar RMSNorm antes de la proyección ascendente son hipótesis pendientes de validar.

Las recetas guardadas están en [Multi-Head](exp1_mh4.json), [Null Experts](exp2_null.json) y [Block AttnRes](exp3_attnres.json).

Desde la raíz del repo, sustituye PRESET por `latentmoe_mh4_mini`, `latentmoe_null_mini` o `latentmoe_attnres_mini`.

```bash
python experimentos/latent-moe/train_latentmoe.py --preset PRESET --out resultados/PRESET --cache-dir cache --seed 101 --max-rows 500000 --batch 80 --micro 40 --lr-matrix 0.014 --lr-tokens 0.0085 --lr-pairs 0.008 --lr-head 0.0017 --cuts 10,25,50,75,100 --smooth-ramp --eval-proxy
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/PRESET --salida resultados/eval-PRESET --log-samples
```
