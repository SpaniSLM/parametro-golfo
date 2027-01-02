# R5 · copia causal + pares + máscara por documento (minigolfo)

Código exacto del envío `r5-copia-docmask`. La receta y las ablaciones están en [golfo/r5/README.md](golfo/r5/README.md).

## Estructura

```
experimentos/r5/
├── golfo/data.py            datos del minigolfo (500.000 primeras filas en orden), validación propia (shard 3) y BPB
├── golfo/r5/modeling_r5.py  modelo de Hugging Face (entrenamiento y examen con trust_remote_code)
├── golfo/r5/train_r5.py     entrenamiento, presupuesto de FLOPs y cortes ck_010 … ck_100
├── colab_r5.ipynb           cuaderno con el que se entrenó en Colab (L4)
└── repo-oficial -> ../..    enlace a la raíz del repo, donde data.py busca el tokenizador oficial
```

Los ficheros `.py` son idénticos byte a byte a los que se ejecutaron. Sus sha256 están en `receta.json`, que se publica con los pesos.

## Reproducir

Desde la raíz del repositorio:

```bash
python experimentos/r5/golfo/r5/train_r5.py --nombre r5_s101 --micro 25      # ~3,3 h en una L4, ~15 GB de VRAM
python evals/bpb_heldout/tools/evaluar_ejecucion.py experimentos/r5/resultados/r5_s101 \
  --salida experimentos/r5/resultados/eval-r5_s101 --model-args-extra trust_remote_code=True
```

Los cortes se guardan en `experimentos/r5/resultados/r5_s101/`, que Git ignora. Con `--reanudar` se sigue desde el último corte.

Para una prueba corta: `--nombre prueba --frac 0.002 --micro 5 --val-filas 100`.
