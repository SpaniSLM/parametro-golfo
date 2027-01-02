# R9 · R8 con tronco más ancho, Memory Mosaics y AdEMAMix en las partes densas (minigolfo)

Código exacto del envío `r9-moe-mosaico`. Parte de R8 (#195, #196) y cumple la misma regla: las 500.000 primeras
filas en orden, 1,5 vueltas y 249.952 filas repetidas declaradas. Los ficheros conservan los nombres de R8
(`golfo/r8/`), porque así se ejecutaron y así figuran en `receta.json`.

## Estructura

```
experimentos/r9/
├── golfo/data.py              datos en orden, validación propia y BPB (igual que en R8)
├── golfo/r8/modeling_r8.py    modelo de Hugging Face (entrenamiento y examen con trust_remote_code)
├── golfo/r8/train_r8.py       entrenamiento, épocas sobre las 500.000 filas, presupuesto de FLOPs y cortes
├── golfo/r8/comprobar_r9.py   pruebas: causalidad, aislamiento entre documentos, suma 1, MoE rápido = bucle
├── colab_r9.ipynb             cuaderno con el código incrustado
└── repo-oficial -> ../..      enlace a la raíz del repo, donde data.py busca el tokenizador oficial
```

`train_r8.py`, `modeling_r8.py` y `data.py` son idénticos byte a byte a los que se ejecutaron. Sus sha256 están en
`receta.json`, que se publica con los pesos.

## Cambios frente a R8

| | R8 | R9 |
|---|---|---|
| Tronco | 14 capas × 320, Q=256 / KV=128 (GQA 4/2) | 16 capas × 448, Q=384 / KV=128 (GQA 6/2) |
| MoE | 16 expertos top-2 de 2.560 + compartido de 448 | 32 expertos top-2 de 1.088 + compartido de 448 |
| Parámetros | 59,1 M activos / 490,3 M totales | 53,2 M activos / 633,3 M totales |
| Atención | — | `--mosaico`: en cada capa, la última cabeza KV usa la clave del token anterior (Memory Mosaics) |
| Optimizador | Muon + AdamW | Muon + AdEMAMix (α = 5) en embeddings y matrices densas (`--ademamix 5 --ademamix-denso`); tablas hash, escalares y enrutador siguen con AdamW |

## Reproducir

Desde la raíz del repositorio:

```bash
python experimentos/r9/golfo/r8/train_r8.py --nombre r9_s101 --filas 750000 --d 448 --capas 16 --attn 384 \
  --expertos 32 --puertas --ssmax --canon-utf8 --ngram-aprendido --ngram-extra 3 --lex-tablas 8 --lex-dropout 0.1 \
  --mosaico --ademamix 5 --ademamix-denso --micro 32
python evals/bpb_heldout/tools/evaluar_ejecucion.py experimentos/r9/resultados/r9_s101 \
  --salida experimentos/r9/resultados/eval-r9_s101 --model-args-extra trust_remote_code=True
```

`--micro` solo cambia la memoria (32 en una A100 de 40 GB). Con `--reanudar` se sigue desde el último corte.

Pruebas del modelo: `python experimentos/r9/golfo/r8/comprobar_r9.py`.
