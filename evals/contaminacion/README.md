# Contaminación por 13-gramas

Comprueba si el texto de una prueba aparece en un corpus de entrenamiento de Hugging Face. Se buscan 13-gramas de palabras tras normalizar con NFKC y pasar a minúsculas. Los parquet se leen por rangos, sin descargarlos.

- `extraer_bench.py` saca todos los ejemplos de las tareas de IberoBench del golfo (menos el split train) de una lengua.
- `descontaminar.py` cruza un `.jsonl` con `title` y `text` contra uno o varios orígenes y da, por documento, la fracción de sus 13-gramas que aparece. Falla si no lee ningún documento.

Con los bloques de `parametro-golfo-train` no basta con decodificar cada fila: los documentos se cortan entre bloques y terminan en `<eos>`. El script rehace el orden de los bloques de cada flujo como `block_plan()` de [build.py](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/blob/afaac338583a34e7437504a26f2bfb12f7424285/build.py), une los consecutivos, corta en `<eos>` y decodifica cada documento por separado. Si un bloque no continúa su flujo, se detiene.

Necesita [uv](https://docs.astral.sh/uv/). El cruce contra el corpus completo lee 3,3 GB, rehace 2.503.434 documentos y tarda unos 10 minutos con 4 procesos. Las pruebas están en `tests/test_contaminacion.py`.

## Reproducir

```bash
for l in es ca gl eu; do uv run evals/contaminacion/extraer_bench.py $l bench_$l.jsonl; done
for l in es ca gl eu; do jq -c --arg l $l '.title = $l + "/" + .title' bench_$l.jsonl; done > bench_todo.jsonl
cat evals/bpb_heldout/data/bpb_*.jsonl | jq -c '{title: (.lang + "/" + .id), text}' > examen.jsonl

C=rubenfb23/parametro-golfo-train@afaac338583a34e7437504a26f2bfb12f7424285:data
T=tokens:tokenizer/spanislm-16k-baseline/tokenizer.json
uv run evals/contaminacion/descontaminar.py bench_todo.jsonl benchmarks_corpus.json 0 $C:$T
uv run evals/contaminacion/descontaminar.py examen.jsonl examen_corpus.json 0 $C:$T

E=openeurollm/EuroMultiSynth-Instruct@dc644a8b901567b2d46ad4b4ccf557afdedaf4a0
M=OVHaiLLM/Math-Enrich-Multilingual@58dadf45ba83fe74931d8dd87b7cbcd867597b0a
S=HuggingFaceTB/stackexchange_2025_md@fe382c48856f4eae5d8402cd4aa9be55ee1e1ee0
uv run evals/contaminacion/descontaminar.py bench_es.jsonl mid_es.json 0 $E:data/es:messages \
  $M:enrich/es:rewritten_problem+rewritten_solution $S:es.stackoverflow.com:ThreadText
uv run evals/contaminacion/descontaminar.py bench_ca.jsonl mid_ca.json 0 $E:data/ca:messages \
  $M:enrich/ca:rewritten_problem+rewritten_solution
uv run evals/contaminacion/descontaminar.py bench_gl.jsonl mid_gl.json 0 $E:data/gl:messages
uv run evals/contaminacion/descontaminar.py bench_eu.jsonl mid_eu.json 0 $E:data/eu:messages
```

Las revisiones de las tareas están en `extraer_bench.py`.

## Resultados

En `resultados.json` están la cobertura de cada cruce y los identificadores de los documentos con alguna coincidencia, sin su texto. Todos los orígenes se leyeron completos.

Como control positivo se añadieron 64 frases de 13 palabras sacadas del propio corpus: 32 cruzan el corte entre dos bloques y 32 terminan justo antes de un `<eos>`. Se encontraron las 64.

| Cruce | Documentos | Con algún 13-grama | ≥ 20 % | ≥ 50 % |
|---|---|---|---|---|
| Examen v1.2 contra los 2.000.000 de bloques del golfo | 600 | 0 | 0 | 0 |
| Tareas de IberoBench contra los 2.000.000 de bloques | 54.753 | 43 | 2 | 0 |
| Tareas de IberoBench contra los candidatos de mid-training | 54.753 | 0 | 0 | 0 |

Las 43 coincidencias con el corpus son PAWS (27 es, 2 ca, 1 gl), Belebele (6 es, 1 ca) y XNLI (6 es). La mayor es un ejemplo de PAWS-es con el 27 %. COPA, XCOPA, MGSM, XStoryCloze y OpenBookQA no tienen ninguna.

Los candidatos de mid-training son EuroMultiSynth-Instruct (es, ca, gl, eu), Math-Enrich-Multilingual (es, ca) y StackOverflow en español de `HuggingFaceTB/stackexchange_2025_md`.

Las frases de COPA y XCOPA suelen tener menos de 13 palabras, así que se cruzaron aparte: cada premisa y cada opción como documento propio, con `--n` igual a su número de palabras (5, 6 o 7) para buscarla entera, y con `--n=8` las de 8 palabras o más. Se quedaron fuera las de menos de 5 palabras.

| Palabras | Frases (es / ca / eu) | Enteras en el corpus |
|---|---|---|
| 5 | 348 / 307 / 446 | 44 / 34 / 6 |
| 6 | 311 / 352 / 190 | 15 / 6 / 0 |
| 7 | 210 / 294 / 84 | 1 / 4 / 0 |
| 8 o más | 262 / 518 / 25 | 1 / 2 / 0 |

Las coincidencias bajan del 12 % al 0,4 % al alargar la frase y son expresiones corrientes de cinco a ocho palabras. Una copia de la tarea daría la misma proporción en todas las longitudes. Ningún ejemplo aparece con más de dos frases enteras, y los 8 que tienen dos son frases genéricas.
