# R7 · MoE estrecho con memoria léxica (minigolfo)

Código exacto del envío `r7-moe-lexico`: 0,9584 BPB ponderado. La receta, el porqué y las comprobaciones están en [golfo/r7/README.md](golfo/r7/README.md).

## Estructura

```
experimentos/r7/
├── golfo/data.py              datos en orden (prefijo de 1.900.000 filas), validación propia (final del shard 3) y BPB
├── golfo/r7/modeling_r7.py    modelo de Hugging Face (entrenamiento y examen con trust_remote_code)
├── golfo/r7/train_r7.py       entrenamiento, presupuesto de FLOPs y cortes ck_010 … ck_100
├── golfo/r7/comprobar_r7.py   pruebas: causalidad, aislamiento entre documentos, suma 1, MoE rápido = bucle
├── colab_r7.ipynb             cuaderno con el que se entrenó en Colab (A100 de 40 GB)
└── repo-oficial -> ../..      enlace a la raíz del repo, donde data.py busca el tokenizador oficial
```

`train_r7.py`, `modeling_r7.py` y `data.py` son idénticos byte a byte a los que se ejecutaron. Sus sha256 están en `receta.json`, que se publica con los pesos en [lmanuxx/r7-minigolfo-s101](https://huggingface.co/lmanuxx/r7-minigolfo-s101/tree/9bce2fdae5787a64a0c1b1d32587547149a40868).

## Reproducir

Desde la raíz del repositorio:

```bash
python experimentos/r7/golfo/r7/train_r7.py --nombre r7_s101 --micro 48      # ~2 h 40 min en una A100 de 40 GB, ~21 GB de VRAM
python evals/bpb_heldout/tools/evaluar_ejecucion.py experimentos/r7/resultados/r7_s101 \
  --salida experimentos/r7/resultados/eval-r7_s101 --model-args-extra trust_remote_code=True
```

Los cortes se guardan en `experimentos/r7/resultados/r7_s101/`, que Git ignora. Con `--reanudar` se sigue desde el último corte, y `--micro` solo cambia la memoria, no la receta.

Pruebas del modelo: `python experimentos/r7/golfo/r7/comprobar_r7.py`.
