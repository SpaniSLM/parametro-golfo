# R8 · MoE con memoria léxica sobre 500.000 filas × 1,5 épocas (minigolfo)

Código exacto del envío `r8-moe-lexico-500k`: 0,9931 BPB ponderado, con la regla de las 500.000 primeras filas
(1,5 vueltas en orden, 249.952 filas repetidas declaradas). La receta, el porqué y las comprobaciones están en
[golfo/r8/README.md](golfo/r8/README.md).

## Estructura

```
experimentos/r8/
├── golfo/data.py              datos en orden, validación propia y BPB
├── golfo/r8/modeling_r8.py    modelo de Hugging Face (entrenamiento y examen con trust_remote_code)
├── golfo/r8/train_r8.py       entrenamiento, épocas sobre las 500.000 filas, presupuesto de FLOPs y cortes
├── golfo/r8/comprobar_r8.py   pruebas: causalidad, aislamiento entre documentos, suma 1, MoE rápido = bucle
├── colab_r8.ipynb             cuaderno con el que se entrenó en Colab (A100 de 80 GB)
└── repo-oficial -> ../..      enlace a la raíz del repo, donde data.py busca el tokenizador oficial
```

`train_r8.py`, `modeling_r8.py` y `data.py` son idénticos byte a byte a los que se ejecutaron. Sus sha256 están en
`receta.json`, que se publica con los pesos en
[lmanuxx/r8-minigolfo-s101](https://huggingface.co/lmanuxx/r8-minigolfo-s101/tree/0a0cd5b600df1294b17ffb4c6ca77aff8a78f635).

## Reproducir

Desde la raíz del repositorio:

```bash
python experimentos/r8/golfo/r8/train_r8.py --nombre r8_s101 --filas 750000 --expertos 16 --puertas --ssmax \
  --canon-utf8 --ngram-aprendido --ngram-extra 3 --lex-tablas 8 --lex-dropout 0.1 --micro 48   # ~1 h 25 min en una A100 de 80 GB
python evals/bpb_heldout/tools/evaluar_ejecucion.py experimentos/r8/resultados/r8_s101 \
  --salida experimentos/r8/resultados/eval-r8_s101 --model-args-extra trust_remote_code=True
```

Los cortes se guardan en `experimentos/r8/resultados/r8_s101/`, que Git ignora. Con `--reanudar` se sigue desde el
último corte, y `--micro` solo cambia la memoria, no la receta.

Pruebas del modelo: `python experimentos/r8/golfo/r8/comprobar_r8.py`.
