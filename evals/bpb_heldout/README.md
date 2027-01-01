# Examen held-out de BPB (v1.2-2026-12-28)

Texto de prueba para medir el BPB (bits por byte) en español, catalán, gallego y euskera. No sale de FineWeb-2 ni de FineWiki: son boletines oficiales de diciembre de 2026 (BOE, DOGC, DOG y BOPV) y artículos de Wikipedia creados entre octubre de 2025 y diciembre de 2026, aportados por Persus. Está congelado y cada fichero y cada documento llevan su sha256 en `data/manifest.json`.

| Lengua | Fichero | Documentos | Bytes | Boletines | Wikipedia (Persus) |
|---|---|---|---|---|---|
| Español | `data/bpb_es.jsonl` | 159 | 1.150.890 | 17 | 142 |
| Catalán | `data/bpb_ca.jsonl` | 117 | 1.221.459 | 14 | 103 |
| Gallego | `data/bpb_gl.jsonl` | 138 | 1.088.235 | 26 | 112 |
| Euskera | `data/bpb_eu.jsonl` | 186 | 1.183.260 | 26 | 160 |
| Total | | 600 | 4.643.844 | 83 | 517 |

## Cómo se ha construido

1. Se unieron los boletines (v0) con los textos de Persus y se quitaron duplicados exactos, títulos repetidos y casi duplicados (Jaccard de 13-gramas mayor que 0,5) cuando intervenía un texto de Persus. El resultado es la v1, con 628 documentos. Lo hace `tools/merge_bpb_heldout_persus.py` y el detalle está en `data/merge_report.json`.
2. Para crear la v1.1, `tools/filter_bpb_v1_1.py` usó el [informe sobre la v1](data/contaminacion_corpus_local_v1.json), que mide la fracción de 13-gramas de palabras de cada documento presentes en un corpus local en español. Se retiraron los 19 documentos con un 10 % o más de coincidencias (9 en español, 6 en gallego y 4 en euskera). Eran 17 boletines y 2 artículos de Wikipedia. La v1.1 conservó 75 documentos marcados con más del 1 % y menos del 10 % de coincidencias.
3. La v1.2 retiró 9 boletines en gallego que contenían datos personales de particulares. Siete estaban entre los 75 marcados. El [manifiesto de la v1.2](data/manifest.json) recoge los **68 documentos marcados que se conservan** en `flagged_kept_1_to_10pct` por lengua (16 ES, 13 CA, 21 GL y 18 EU). La v1.1 no debe usarse ni redistribuirse.

El informe del paso 2 se refiere al corpus local histórico. El filtrado de los datos de entrenamiento publicados se describe [más abajo](#repetir-la-comprobación-de-contaminación).

Los scripts de construcción necesitan ficheros intermedios (el v0, los ficheros originales de Persus y la v1) que no están aquí. Se incluyen para que se vea el procedimiento. Por defecto escriben en carpetas aparte para no pisar el examen publicado.

Cada documento lleva un campo `source_set` que indica su origen: `boletines_v0` para los boletines y `persus_v1` para los textos de Persus, igual en los ficheros `jsonl` y en el `manifest.json`.

## Comprobar que no ha cambiado

```bash
python evals/bpb_heldout/tools/verify_bpb_heldout.py
```

sha256 de los ficheros:

```
bpb_es.jsonl  6e8e2a54ae3acd575c171f1bcd84b0a3aca7400c429b2d91d504f42440d37cb6
bpb_ca.jsonl  93d476182c719433d62741b1cae1073cea66f5c3c76eb245d2503966db87c388
bpb_gl.jsonl  3df312d413ad8e02b1e9cd036c0835cac34f8408683e27f5538258b8ec3785cd
bpb_eu.jsonl  d6a202641068d091a871a7a8447bbac744c021c017a72e870c5f2be5ed340e69
```

## Medir el BPB con lm-eval

Las tareas de `tasks/` son para lm-evaluation-harness (probado con la 0.4.13). Calculan BPB por lengua con `loglikelihood_rolling`, sin few-shot y sin plantilla de chat.

Comprueba que la [ventana de contexto](../../README.md#reglas) de cada checkpoint sea de **1.000 tokens** (`max_position_embeddings=1000` en el baseline). Cambiarla altera el contexto disponible al puntuar documentos largos y hace que el BPB deje de ser comparable.

```bash
lm_eval --model hf --model_args pretrained=RUTA_DEL_MODELO,prefix_token_id=1 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size auto --output_path resultados/NOMBRE
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/NOMBRE
```

Con el tokenizador oficial, `prefix_token_id=1` antepone `<eos>` a cada documento, igual que en la [referencia](../../baseline/README.md#resultados-del-minigolfo). Si se omite, el adaptador de Hugging Face de lm-eval 0.4.13 utiliza `<bos>` (0). El agregador rechaza el resultado si falta el prefijo en `config.model_args` del JSON o si su valor es distinto de 1. En ese caso, repite la evaluación con el comando anterior.

En documentos largos, [lm-eval 0.4.13](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/utils.py#L335-L383) puntúa cada token una sola vez. Por ejemplo, en un documento de 1.200 tokens, la primera ventana cubre los primeros 1.000. La segunda reutiliza parte de la primera como contexto y solo puntúa los 200 tokens restantes.

Usa una carpeta nueva por checkpoint. Si contiene varios resultados, pasa al agregador la ruta del JSON concreto. El agregador valida la versión y los recuentos `original` y `effective` de `n-samples` frente al manifiesto de las cuatro lenguas antes de aplicar los [pesos oficiales](../../README.md#reglas). Las pruebas parciales con `--limit` o `--samples` no sirven como puntuación.

Para evaluar de una vez los cinco checkpoints (`ck_010` .. `ck_100`) de un entrenamiento en subcarpetas separadas, con verificación previa del tokenizador oficial, reanudación automática y resumen en `evolucion_bpb.json` y `tabla_bpb.md`:

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/baseline/minigolfo/base-s101 \
  --salida resultados/eval-base-s101
```

Admite `--dry-run` (muestra los comandos sin ejecutar), `--log-samples` (guarda y verifica los 4 JSONL de muestras por corte), `--forzar` (re-evalúa en carpeta temporal y sustituye solo si valida), `--model-args-extra` (lista blanca de opciones de ejecución como `dtype` o `trust_remote_code`) y `--solo-resumen` (valida salidas previas y regenera el resumen).

## Diagnósticos por lengua, fuente y longitud (issue #19)

Herramientas que desagregan el BPB de una ejecución de lm-eval con `--log_samples` sin cambiar el examen ni la métrica oficial. Implementan los tres diagnósticos que pide el issue #19. La validación de ejecuciones reutiliza las comprobaciones del agregador `bpb_ponderado.py` (`validar_bpb`: prefijo, versión y n-samples), sin duplicarlas:

- `tools/diagnostico_bpb.py`: valida la ejecución contra el manifiesto (versión, recuentos por lengua, `prefix_token_id=1`, rechazo de `--limit` y de `--samples` parciales) y calcula el BPB por lengua y por lengua×`source_set` (8 valores), la concentración de bits en los textos más largos, la sensibilidad al excluir los K textos más largos de cada lengua y, comparando dos ejecuciones, si cambia el ganador. Con `--docs-salida` genera un CSV por documento con id, fuente, bits y bytes.
- `tools/bootstrap_pareado.py`: intervalos de confianza del 95 % con bootstrap **emparejado** por estrato (lengua×`source_set`): en cada réplica se remuestrean los documentos con reemplazo dentro de su estrato usando los mismos índices para ambos modelos, y el BPB de cada réplica es bits totales / bytes totales. Con una ejecución da los ICs del BPB; con dos, el delta A−B por lengua, por estrato y ponderado.
- `tools/analizar_examen.py`: estadísticas del examen congelado (documentos, bytes, tokens, concentración top-k, ventanas de eval) y verificación de los números del issue #19.
- `tools/bpb_por_posicion.py`: BPB por posición dentro de la ventana, contexto efectivo e índice de ventana sobre un checkpoint. Necesita `torch` y `transformers>=4.57,<5`; el resto solo la biblioteca estándar y `tokenizers`. Por defecto carga el dtype del checkpoint, como lm-eval; `--dtype float32` lo fija. Los checkpoints con arquitectura propia (`auto_map` en `config.json`) necesitan `--trust-remote-code`, que ejecuta su código Python: revísalo antes.
- `tools/comparar_posicion.py`: tablas Markdown lado a lado de varias salidas de `bpb_por_posicion.py` frente a una referencia: BPB por lengua y ponderado, y por decil de posición y longitud de documento (agregado, ponderado y por lengua). Solo biblioteca estándar.
- `tools/contexto_core.py`: módulo común con el ventaneo (réplica literal de `get_rolling_token_windows` y `make_disjoint_window` de lm-eval 0.4.13, Apache-2.0, © EleutherAI), los bytes UTF-8 por token y la carga y validación de ejecuciones.

```bash
# desde la raíz del repo; RUNA y RUNB son salidas de lm-eval con --log_samples
python evals/bpb_heldout/tools/diagnostico_bpb.py --run RUNA --repo . --docs-salida resultados/docs.csv --json resultados/diag.json
python evals/bpb_heldout/tools/bootstrap_pareado.py --run-a RUNA --repo . --json resultados/boot.json
python evals/bpb_heldout/tools/diagnostico_bpb.py --run RUNA --comparar RUNB --repo . --excluir-top 5
# BPB por posición de un checkpoint con código propio y comparación con el baseline
python evals/bpb_heldout/tools/bpb_por_posicion.py --modelo CHECKPOINT --repo . --dtype float32 --trust-remote-code --salida resultados/pos.json
python evals/bpb_heldout/tools/comparar_posicion.py Baseline=resultados/pos_baseline.json Modelo=resultados/pos.json > resultados/pos.md
```

Las pruebas están en `tests/test_diagnosticos.py` y se ejecutan con `python -m unittest discover -s tests -v`. Usan ejecuciones sintéticas con el formato de lm-eval 0.4.13 sobre los metadatos reales de los 600 documentos. Los cinco cortes del baseline están publicados en [`rubenfb23/parametro-golfo-baseline`](https://huggingface.co/rubenfb23/parametro-golfo-baseline) (issue #22), así que los diagnósticos se pueden ejecutar sobre pesos reales con los comandos de arriba.

## Repetir la comprobación de contaminación

El [constructor del dataset](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/blob/afaac338583a34e7437504a26f2bfb12f7424285/build.py#L157-L184) compara los documentos con la unión de los 13-gramas de las cuatro lenguas antes de empaquetarlos. El [manifiesto de entrenamiento](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/blob/afaac338583a34e7437504a26f2bfb12f7424285/manifest.json) registra 3.012 descartes por ese motivo.

El comando siguiente compara cada lengua del examen con **texto sin tokenizar de esa lengua**. Los Parquet publicados en `data/train-*.parquet` contienen `tokens`, `lang` y `source`. Este comando no permite verificar directamente esos 2.000.000 de bloques.

```bash
python evals/bpb_heldout/tools/check_bpb_contamination.py --corpus RUTA_DEL_CORPUS --layout plano --out contaminacion.json
```

- `--layout plano` busca ficheros en `es/`, `ca/`, `gl/` y `eu/` o en la raíz con nombres como `es.txt` o `ca-parte.jsonl`. Acepta TXT con un documento por línea, JSONL con `text` o `content`, ambos también en gzip, y Parquet con columna `text`.
- `--layout reserva` busca `{wiki,web}-{lengua}-train/parte-*.parquet` con columna `text`. Para Parquet se necesita pyarrow.

Los TXT y JSONL deben estar en UTF-8. Se ignora la marca inicial de orden de bytes (BOM), también en gzip. Un archivo que solo contiene esa marca y espacios o saltos de línea aporta cero documentos.

Si falta alguna lengua, no hay texto válido para ella o el formato es incompatible, el comando termina con error antes de escribir el informe. Comprueba el código de salida antes de usar un JSON de una ejecución anterior.

## Licencias

Los boletines oficiales son textos legales excluidos de propiedad intelectual (art. 13 TRLPI). Los textos de Wikipedia están bajo CC BY-SA 4.0, así que hay que citar la autoría y mantener la licencia si se redistribuyen. La URL de cada artículo, con el detalle de cómo cumplirla, está en [ATRIBUCION.md](ATRIBUCION.md); el fichero `data/atribucion_wikipedia.jsonl` se genera y verifica con `tools/attribution_wikipedia.py`.
