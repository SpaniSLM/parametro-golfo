# Examen held-out de BPB (v1.1-2026-12-27)

Texto de prueba para medir el BPB (bits por byte) en español, catalán, gallego y euskera. No sale de FineWeb-2 ni de FineWiki: son boletines oficiales de diciembre de 2026 (BOE, DOGC, DOG y BOPV) y artículos de Wikipedia creados entre octubre de 2025 y diciembre de 2026, aportados por Persus. Está congelado y cada fichero y cada documento llevan su sha256 en `data/manifest.json`.

| Lengua | Fichero | Documentos | Bytes | Boletines | Wikipedia (Persus) |
|---|---|---|---|---|---|
| Español | `data/bpb_es.jsonl` | 159 | 1.150.890 | 17 | 142 |
| Catalán | `data/bpb_ca.jsonl` | 117 | 1.221.459 | 14 | 103 |
| Gallego | `data/bpb_gl.jsonl` | 147 | 1.139.337 | 35 | 112 |
| Euskera | `data/bpb_eu.jsonl` | 186 | 1.183.260 | 26 | 160 |
| Total | | 609 | 4.694.946 | 92 | 517 |

## Cómo se ha construido

1. Se unieron los boletines (v0) con los textos de Persus y se quitaron duplicados exactos, títulos repetidos y casi duplicados (Jaccard de 13-gramas mayor que 0,5) cuando intervenía un texto de Persus. El resultado es la v1, con 628 documentos. Lo hace `tools/merge_bpb_heldout_persus.py` y el detalle está en `data/merge_report.json`.
2. Sobre la v1 se miró, para cada documento, qué fracción de sus 13-gramas de palabras aparece en un corpus de entrenamiento en español que tengo en local. Se quitaron del examen los 19 documentos con un 10 % o más: 9 en español, 6 en gallego y 4 en euskera, ninguno en catalán. Casi todos son boletines, que repiten muchas fórmulas, y 2 son artículos de Wikipedia. Los 75 documentos que coinciden entre un 1 % y un 10 % se quedan y están anotados en `manifest.json`, en `flagged_kept_1_to_10pct`. Lo hace `tools/filter_bpb_v1_1.py` y el informe está en `data/contaminacion_corpus_local_v1.json`.

El corpus de entrenamiento no se ha tocado, solo el examen. Esa comprobación no sustituye a la que hay que hacer contra el corpus del minigolfo cuando esté cerrado.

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
bpb_gl.jsonl  3f11bf2f35f6de938ef87cbe3931b53b63a271afe3333c037450266522ef22bc
bpb_eu.jsonl  d6a202641068d091a871a7a8447bbac744c021c017a72e870c5f2be5ed340e69
```

## Medir el BPB con lm-eval

Las tareas de `tasks/` son para lm-evaluation-harness (probado con la 0.4.13). Calculan BPB por lengua con `loglikelihood_rolling`, sin few-shot y sin plantilla de chat.

```bash
lm_eval --model hf --model_args pretrained=RUTA_DEL_MODELO \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size auto --output_path resultados_bpb
```

El grupo `spanislm_bpb_heldout` lanza las cuatro lenguas (`spanislm_bpb_es`, `spanislm_bpb_ca`, `spanislm_bpb_gl`, `spanislm_bpb_eu`). Los pesos para combinarlas no están aquí, van en la configuración de la competición.

## Repetir la comprobación de contaminación

```bash
python evals/bpb_heldout/tools/check_bpb_contamination.py --corpus RUTA_DEL_CORPUS --layout plano --out contaminacion.json
```

Con `--layout plano` el corpus va en subcarpetas `es/`, `ca/`, `gl/` y `eu/` con ficheros parquet, jsonl o txt. Con `--layout reserva` se usa la estructura `{wiki,web}-{lengua}-train/parte-*.parquet`. Necesita pyarrow si hay parquet.

## Licencias

Los boletines oficiales son textos legales excluidos de propiedad intelectual (art. 13 TRLPI). Los textos de Wikipedia están bajo CC BY-SA 4.0, así que hay que citar la autoría y mantener la licencia si se redistribuyen.
