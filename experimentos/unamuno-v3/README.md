# unamuno-v3: alberti-v4 con anchos alineados a TQ2_0

unamuno-v3 usa la receta de **alberti-v4**, de [@Iznardo](https://github.com/Iznardo) ([PR #193](https://github.com/cervanteslabs/parametro-golfo/pull/193)), y cambia tres anchos para que toda matriz del núcleo (atención, expertos y experto compartido) tenga una entrada múltiplo de 256. Ese es el tamaño de bloque de `TQ2_0`, el formato ternario de `llama.cpp`, que guarda los pesos en bloques de 256 con una escala por bloque. Los anchos los propuso el análisis previo del proyecto. <!-- fuente: modeling_w7.py, cabecera y make_w7_config; RHerAle/ternary README.md, l. 15; anchos: indicación del dueño del proyecto -->

| | alberti-v4 (`alberti_v4_b`) | `unamuno_v3_e32` | `unamuno_v3_e64` |
|---|---:|---:|---:|
| Dimensión Q de la atención | 384 | 512 | 512 |
| Ancho de cada experto MoE | 320 | 256 | 256 |
| Ancho del experto compartido | 576 | 512 | 512 |
| Expertos por capa (top-3) | 64 | 32 | 64 |

El resto no cambia: `d = 512`, 18 capas, `head_dim` 64, 2 cabezas KV, y la receta de entrenamiento de alberti-v4. <!-- fuente: modeling_w7.py, make_w7_config, presets alberti_v4_b y unamuno_v3_*; vast/comun.sh, función entrenar -->

El trabajo tiene dos fases: <!-- fuente: decisión del dueño del proyecto -->

- **Fase 1, entrenamiento float.** Es el run del concurso: el modelo se entrena entero en float dentro del tope de 3 × 10¹⁷ FLOPs. Se ha entrenado `unamuno_v3_e32`. <!-- fuente: train_w7.py (cuantizador apagado salvo --tq2-start y --tq2-full); vast/run_full.sh; registros/fase1/resumen.json -->
- **Fase 2, QAT a TQ2_0.** Un ajuste fino aparte, fuera del presupuesto del concurso, que deja ternarias las matrices alineadas. Parte del `ck_100_raw` float de la fase 1 y lo usa también como profesor. <!-- fuente: qat_tq2.py; tq2_qat.py; vast/qat_tq2.sh; registros/fase2/resumen.json -->

Los registros de las dos fases (`log.jsonl`, `receta.json`, `resumen.json` y las salidas del examen) están en la carpeta `registros/` del [repositorio de pesos](https://huggingface.co/RHerAle/minigolfo-unamuno-v3-s101). Las fuentes de este README que empiezan por `registros/` se refieren a ella. <!-- fuente: contenido del repositorio de pesos -->

## Resultados

### Fase 1: el modelo float

**0,9594 de BPB ponderado** en `ck_100`, entrenado en una RTX 5090 de 32 GB en 3,10 horas, sin reanudaciones. BPB son bits por byte en el examen oficial v1.2 (más bajo es mejor) y el ponderado es 0,4 · ES + 0,2 · (CA + GL + EU). <!-- fuente: registros/fase1/examen/ck_100.txt; registros/fase1/resumen.json (horas_gpu); registros/fase1/log.jsonl -->

| Corte | ES | CA | GL | EU | Ponderado | alberti-v4 (#193) | Diferencia |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ck_010` | 1,0619 | 1,1834 | 1,2376 | 1,3542 | 1,1798 | 1,1823 | −2,5 mBPB |
| `ck_025` | 0,9572 | 1,0572 | 1,1149 | 1,2106 | 1,0594 | 1,0591 | +0,3 mBPB |
| `ck_050` | 0,9124 | 1,0000 | 1,0587 | 1,1437 | 1,0054 | 1,0019 | +3,5 mBPB |
| `ck_075` | 0,8902 | 0,9685 | 1,0271 | 1,1076 | 0,9767 | 0,9713 | +5,4 mBPB |
| **`ck_100`** | **0,8773** | **0,9489** | **1,0092** | **1,0844** | **0,9594** | 0,9534 | +6,0 mBPB |

<!-- fuente: registros/fase1/examen/ck_*.txt; columna de alberti-v4: envío de la PR #193 -->

- **Alinear los anchos cuesta 6,0 mBPB al final.** El modelo empieza por delante de alberti-v4 y pierde terreno en cada corte. Aquí cambian dos cosas a la vez, los anchos y el paso de 64 a 32 expertos, y con un solo run no se puede saber cuánto pesa cada una. <!-- fuente: tabla anterior; presets en modeling_w7.py -->
- **Es una sola semilla.** La desviación típica entre semillas del baseline es de 1,8 mBPB (PR #210), así que la diferencia final es de unas tres desviaciones. <!-- fuente: PR #210 de cervanteslabs/parametro-golfo -->
- **La EMA aporta poco al final.** `ck_100_raw`, los pesos sin media móvil, da 0,9601. <!-- fuente: registros/fase1/examen_2060/ck_100_raw.txt -->
- **Los cinco cortes se examinaron dos veces**, en la RTX 5090 y en una RTX 2060 SUPER, y el BPB ponderado coincide en los cuatro decimales. <!-- fuente: registros/fase1/examen/ y registros/fase1/examen_2060/ -->

Medidas en la RTX 5090 (torch 2.14.1+cu130), con batch efectivo de 64: <!-- fuente: registros/fase1/medir.log; registros/fase1/resumen.json -->

| | s/paso | tok/s | VRAM pico |
|---|---:|---:|---:|
| 40 pasos, micro-lotes de 8 | 0,88 | 72.616 | 21,02 GiB |
| 40 pasos, micro-lotes de 4 | 1,20 | 53.321 | 14,99 GiB |
| Run completo, micro-lotes de 8 | 0,89 | 71.727 | 22,57 GB |

`check_gpu.py` dio un error relativo de 3,2 × 10⁻⁵ entre el camino rápido (BF16, `F.grouped_mm`) y el FP32 por experto. <!-- fuente: registros/fase1/medir.log -->

### Fase 2: el modelo ternario

**1,0008 de BPB ponderado** con las matrices del núcleo ya ternarias: 1.230 matrices y 172.785.664 pesos, el 93,84 % de los elementos de matriz si no se cuentan tablas ni embeddings. Es `ck_tq2`, evaluado con el mismo examen que los cortes float. <!-- fuente: registros/fase2/examen/ck_tq2.txt; ck_tq2/tq2_audit.json -->

La fase 2 se ejecutó tres veces, cambiando solo `--lr-scale`. Las tres parten del mismo `ck_100_raw`, usan las mismas 49.984 filas y dan 781 pasos: <!-- fuente: registros/fase2*/resumen.json y registros/fase2*/examen/ck_tq2.txt -->

| `--lr-scale` | ES | CA | GL | EU | Ponderado | Frente a `ck_100` (0,9594) |
|---|---:|---:|---:|---:|---:|---:|
| 0,1 (valor por defecto) | 0,9181 | 1,0034 | 1,0668 | 1,1462 | 1,0105 | +51,1 mBPB |
| **0,3 (el `ck_tq2` publicado)** | **0,9092** | **0,9930** | **1,0568** | **1,1359** | **1,0008** | **+41,4 mBPB** |
| 1,0 | 0,9130 | 0,9991 | 1,0621 | 1,1433 | 1,0061 | +46,7 mBPB |

- **Pasar a ternario cuesta 41,4 mBPB** sobre `ck_100` y 40,7 sobre `ck_100_raw` (0,9601), que es de donde parte. Con la misma receta de QAT, en [RHerAle/ternary](https://github.com/RHerAle/ternary) el baseline perdió 42,7 mBPB (de 1,1688 a 1,2115) y `Glm4Moe` 101,0 (de 1,0238 a 1,1248). <!-- fuente: tabla anterior; registros/fase1/examen_2060/ck_100_raw.txt; README de RHerAle/ternary en 55022e3, tabla de resultados -->
- **La tasa se eligió mirando el examen.** Son tres candidatos y el examen no tiene partición de validación, así que el 1,0008 lleva ese sesgo de selección. La diferencia entre la mejor tasa y la peor es de 9,7 mBPB. <!-- fuente: tabla anterior -->
- **Cada ejecución gasta 2,4762 × 10¹⁶ FLOPs**, el 8,3 % del presupuesto de la fase 1, y tarda 0,32 horas en la RTX 5090. No cuentan para el envío float, y por eso el modelo ternario no compite en la clasificación. <!-- fuente: registros/fase2/resumen.json (flops, horas_gpu) -->

- **No hay fichero GGUF ni medida de tok/s en CPU.** `llama.cpp` no tiene implementadas las piezas de esta arquitectura (tablas léxicas por hash, ROSA, puntero, mezcla de 11 ramas), así que `ck_tq2` es un checkpoint de PyTorch cuyas matrices ternarias ya tienen los valores exactos que guardaría `TQ2_0`. Los 37,12 MiB de los expertos son un cálculo de tamaño, no una medida en caché. <!-- fuente: qat_tq2.py, export_ck_tq2; ck_tq2/tq2_audit.json (mib_expertos_tq2_0) -->
- **Lo que queda en float.** La cabeza de salida, los routers, las puertas y las tablas: el 64,6 % de los parámetros si se cuentan tablas y embeddings. El detalle está más abajo. <!-- fuente: ck_tq2/tq2_audit.json (pct_ternario_todos_los_parametros) -->

### IberoBench en `ck_100`

Las siete tareas opcionales de [evals/iberobench](../../evals/iberobench/README.md), sin ejemplos, sobre el modelo float: <!-- fuente: registros/fase1/iberobench_ck_100.md -->

| Tarea | Preguntas | Acierto | IC 95 % | Azar | Supera el azar | Más elegida |
|---|---:|---:|---:|---:|---|---|
| `belebele_spa_Latn` | 900 | 23,8 % | 21,1-26,7 % | 25 % | no | A (66,7 %) |
| `belebele_cat_Latn` | 900 | 21,1 % | 18,6-23,9 % | 25 % | no | A (57,8 %) |
| `belebele_glg_Latn` | 900 | 22,4 % | 19,8-25,3 % | 25 % | no | A (93,7 %) |
| `belebele_eus_Latn` | 900 | 28,1 % | 25,3-31,1 % | 25 % | sí | B (69,8 %) |
| `copa_es` | 500 | 56,6 % | 52,2-60,9 % | 50 % | sí | A (53,0 %) |
| `copa_ca` | 500 | 56,0 % | 51,6-60,3 % | 50 % | sí | A (52,4 %) |
| `xcopa_eu` | 500 | 50,0 % | 45,6-54,4 % | 50 % | no | A (52,8 %) |

En Belebele el modelo elige casi siempre la misma letra, así que el «sí» del euskera sale de ese sesgo y no de comprensión lectora. En COPA en castellano y catalán queda algo por encima del azar sin sesgo de posición. Un BPB de 0,96 mide lo bien que el modelo predice texto, no que entienda preguntas. <!-- fuente: registros/fase1/iberobench_ck_100.md, columnas «Más elegida» y «Supera el azar» -->

## Presupuesto de la fase 1

Las cifras salen de `tests/test_unamuno_v3.py::test_full_run_flops_within_cap` y de `test_tq2_alignment_audit`, con batch 64, micro-lotes de 8, contexto de 1.000 tokens y 500.000 filas distintas como máximo (el resto se repite desde la primera). Los FLOPs declarados son el máximo entre `6·N·D` con los parámetros activos y la contabilidad extendida de alberti-v4. En los dos presets manda `6·N·D`. <!-- fuente: salida de pytest -q -s experimentos/unamuno-v3/tests; flops_audit_w7.py, audit_flops_w7; vast/plan.env -->

| | `unamuno_v3_e32` (entrenado) | `unamuno_v3_e64` (sin entrenar) |
|---|---:|---:|
| Parámetros totales | 488.033.046 | 639.322.902 |
| Parámetros activos | 61.926.038 | 62.220.950 |
| Pasos × batch | 12.489 × 64 | 12.430 × 64 |
| Tokens | 799.296.000 | 795.520.000 |
| Filas distintas / repetidas | 500.000 / 299.296 | 500.000 / 295.520 |
| 6·N·D con activos | 2,96983 × 10¹⁷ | 2,96988 × 10¹⁷ |
| Contabilidad extendida | 2,88140 × 10¹⁷ | 2,95399 × 10¹⁷ |
| **FLOPs declarados** | **2,96983 × 10¹⁷** | **2,96988 × 10¹⁷** |
| Margen hasta 3 × 10¹⁷ | 1,006 % | 1,004 % |

`train_w7.py` repite esta auditoría sobre el modelo real antes del primer paso y aborta si se pasa del tope. El test mide los FLOPs sobre una copia con 4 expertos y tablas hash pequeñas y suma de forma exacta la diferencia del router. En el run de `unamuno_v3_e32` la auditoría sobre el modelo real dio las mismas cifras que el test: 296.983.406.815.488.000 FLOPs declarados y 288.140.092.425.270.834 de contabilidad extendida. <!-- fuente: train_w7.py, run_training (audit_flops_w7 y ValueError); tests/test_unamuno_v3.py, _row_and_fixed_flops y _full_audit; registros/fase1/resumen.json, budget_run -->

## Fase 2: QAT a TQ2_0 con destilación

`qat_tq2.py` sigue la receta de [RHerAle/ternary](https://github.com/RHerAle/ternary) (`src/train_qat.py` y `src/distill_loss.py`) sobre este modelo: <!-- fuente: qat_tq2.py, cabecera; RHerAle/ternary src/train_qat.py y src/distill_loss.py en 55022e3 -->

- **Alumno y profesor.** El alumno arranca con los pesos de `ck_100_raw` (sin EMA) y el cuantizador montado. El profesor es ese mismo checkpoint, congelado, y solo hace el forward (`no_grad`, autocast BF16 en GPU). <!-- fuente: qat_tq2.py, load_student_teacher y qat_step -->
- **Cuantizador.** `lam` sube en rampa lineal de 0 a 1 durante el primer 30 % de los pasos y luego vale 1. Los pesos que ve el forward son `(1 - lam)·W + lam·Q(W)`, con el gradiente pasando recto a `W`. <!-- fuente: qat_tq2.py, qat_step; tq2_qat.py, tq2_lambda y tq2_refresh -->
- **Pérdida.** `0,5·CE + 0,5·KL`, con la KL sobre los 64 tokens más probables del profesor más un cubo con el resto del vocabulario, a temperatura 1. Se calcula sobre la distribución final del modelo, la mezcla de sus 11 ramas, que es la que puntúa el examen. Sin dropout, sin Domain Annealing, sin pérdidas auxiliares y sin EMA. <!-- fuente: tq2_qat.py, mix_logprobs, topk_tail_kl y distill_loss -->
- **Datos.** Las primeras filas del dataset de la fase 1, en orden: 50 M de tokens por defecto, que con batch 64 son 781 pasos y 49.984.000 tokens. <!-- fuente: qat_tq2.py, run_qat; vast/plan.env, TOKENS_QAT; salida de test_qat_phase2_default_flops -->
- **Optimizador.** El de la fase 1 con el estado a cero (NorMuon en las matrices del núcleo y AdamW en el resto, sin AdEMAMix) y todas las tasas de aprendizaje multiplicadas por `--lr-scale`, 0,1 por defecto. Calentamiento del 5 % y coseno hasta 0,1 del pico, como en el fork. El valor por defecto no es el mejor de los medidos: ver la tabla de resultados. <!-- fuente: qat_tq2.py, build_qat_optim; registros/fase2*/resumen.json -->
- **Qué se congela.** Las tablas que se indexan por token o por hash (embeddings, MorphEmbed, Value Embeddings, memoria léxica y Engram) y los routers MoE. Se entrenan las matrices ternarias, a través de sus pesos latentes, y el resto de parámetros densos: cabezas de salida, proyecciones float, puertas, escalares, splines y convoluciones. <!-- fuente: tq2_qat.py, freeze_for_qat; tests/test_unamuno_v3.py, test_qat_phase2_distill_and_export -->

Al terminar exporta `ck_tq2`: en las matrices elegibles guarda `q.to(float16) * alpha_fp16` en float32, pone el cuantizador apagado en la config y escribe `tq2_audit.json`. `test_qat_phase2_distill_and_export` lo comprueba en un modelo diminuto: parte de un checkpoint float, cruza la rampa con destilación, reanuda a mitad, y verifica que cada bloque de 256 tiene como mucho `{-a, 0, +a}` con `a` representable en FP16 y que el checkpoint recargado da los mismos logits que el alumno en eval, con la tolerancia del redondeo de las escalas a FP16. <!-- fuente: qat_tq2.py, export_ck_tq2; tests/test_unamuno_v3.py, test_qat_phase2_distill_and_export -->

FLOPs que declara la fase 2 por defecto en `unamuno_v3_e32`, separados de los de la fase 1. Son los que midió `qat_tq2.py` sobre el modelo real antes del primer paso; no dependen de `--lr-scale`. <!-- fuente: registros/fase2/resumen.json, flops; qat_tq2.py, qat_flops y run_qat -->

| | Fase 2 de `unamuno_v3_e32` |
|---|---:|
| Pasos × batch (micro-lotes de 4) | 781 × 64 |
| Tokens | 49.984.000 |
| Alumno, contabilidad extendida (incluye optimizador y cuantizador) | 1,7940 × 10¹⁶ |
| Profesor, solo forward | 6,762 × 10¹⁵ |
| Destilación, elemento a elemento | 5,24 × 10¹³ |
| Regla N·D: 6 del alumno más 2 del profesor, con activos | 2,4762 × 10¹⁶ |
| Contabilidad extendida: alumno, profesor y destilación | 2,4755 × 10¹⁶ |
| **FLOPs declarados (el máximo)** | **2,4762 × 10¹⁶** |

En la RTX 5090, con alumno y profesor en la misma GPU y micro-lotes de 4, la fase 2 va a 43.054 tok/s con 14,99 GB de pico y tarda 0,32 horas. `torch.compile` de la pérdida con destilación funciona; `--no-compile` queda como alternativa. <!-- fuente: registros/fase2/resumen.json (tokens_por_s, vram_max_gb, horas_gpu); qat_tq2.py, build_parser -->

## Qué es ternario en `ck_tq2`

La regla es la de `classify_linear_for_group256` de [RHerAle/ternary](https://github.com/RHerAle/ternary), aplicada tal cual: entran las matrices lineales con entrada múltiplo de 256 y salida mayor de 64, y quedan fuera la cabeza de salida y los routers MoE. Cada experto se cuantiza como la matriz `[salida, entrada]` que es, con bloques de 256 a lo largo de la entrada. <!-- fuente: modeling_w7.py, classify_linear_for_group256, TQ2_EXCLUDED_NAMES y _route_moe; tq2_qat.py, _as_rows -->

Ternarias:

- En cada una de las 18 capas: `qkv`, `proj`, `shared_ffn.up`, `shared_ffn.down` y los expertos `w_up` y `w_down`. <!-- fuente: tests/test_unamuno_v3.py, test_tq2_alignment_audit -->
- Fuera del núcleo, seis matrices que la regla también admite: `delta_readout.q_proj`, `k_proj`, `val_proj` y `pred_proj`, `pointer` y `pointer_mid`. <!-- fuente: tests/test_unamuno_v3.py, test_tq2_alignment_audit, lista `extra` -->

En float:

- Por tener salida de 64 o menos: las puertas (`shared_gate`, `lex_gates`, `lex_mid_gates`, `lex_ple_gates`, `rosa_gate`, `rosa_mid_gate`, `mos_gate`, `delta_readout.gate_proj` y `write_proj`), `mos_q`, `lex_ple_down`, `router_in` y `router_out`. <!-- fuente: salida de test_tq2_alignment_audit con -s, motivo small_out_features_le_64 -->
- Por tener una entrada que no es múltiplo de 256: `engrams.*.k_proj` y `v_proj`, `lex_proj`, `lex_mid_proj`, `lex_ple_ups`, `morph_to_emb`, `morph_to_head` y `delta_readout.o_proj`. <!-- fuente: salida de test_tq2_alignment_audit con -s, motivo in_features_not_divisible_by_256 -->
- Por nombre: la cabeza de salida `head` y los routers MoE `layers.*.router`. <!-- fuente: modeling_w7.py, TQ2_EXCLUDED_NAMES -->
- Todo lo que no es una capa lineal: embeddings y tablas (tokens, MorphEmbed, Value Embeddings, memoria léxica, Engram, `mos_base`), convoluciones Canon, coeficientes de las splines y escalares. <!-- fuente: modeling_w7.py, _mount_tq2 (solo nn.Linear y expertos); tq2_qat.py, _table_param_names -->

| | `unamuno_v3_e32` | `unamuno_v3_e64` |
|---|---:|---:|
| Matrices ternarias | 1.230 | 2.382 |
| Elementos ternarios | 172.785.664 | 323.780.608 |
| Ternario, sobre elementos de matriz sin tablas ni embeddings | 93,84 % | 96,53 % |
| Ternario, contando tablas y embeddings | 35,43 % | 50,67 % |
| Expertos a 2,0625 bits por peso | 37,12 MiB | 74,25 MiB |

Son cifras de la arquitectura, calculadas por `tq2_audit`. El `tq2_audit.json` del `ck_tq2` publicado da las mismas para `unamuno_v3_e32`: 1.230 matrices y 172.785.664 pesos ternarios. <!-- fuente: salida de test_tq2_alignment_audit con -s; tq2_qat.py, tq2_audit; ck_tq2/tq2_audit.json -->

## Reproducir

En CPU, desde la raíz del repositorio. Se han ejecutado con torch 2.14.1 y transformers 4.57.6 en una máquina con 8 GB de RAM: <!-- fuente: ejecución de los tests en esta sesión -->

```bash
python -m pytest -q -m "not slow" experimentos/unamuno-v3/tests   # 15 tests
python -m pytest -q -m slow experimentos/unamuno-v3/tests         # 3 tests: FLOPs de la fase 1 (dos presets) y de la fase 2
```

En una RTX 5090 de 32 GB, con el repositorio copiado en `$W/pg` (por defecto `W=/workspace/unamuno-v3`). Es la secuencia con la que se obtuvieron los resultados de arriba: <!-- fuente: vast/setup.sh, vast/comun.sh; registros/ -->

```bash
bash pg/experimentos/unamuno-v3/vast/setup.sh            # venv con torch cu130 y tokenizador oficial en $W/cache
bash pg/experimentos/unamuno-v3/vast/medir.sh e32        # puerta de GPU, tests, VRAM y tok/s con micro-lotes de 8 y 4
bash pg/experimentos/unamuno-v3/vast/run_full.sh e32     # run completo; MICRO_OVERRIDE=4 delante si 8 no cabe
bash pg/experimentos/unamuno-v3/vast/medir.sh qat e32    # opcional, con la fase 1 terminada: VRAM y tok/s de la fase 2
bash pg/experimentos/unamuno-v3/vast/qat_tq2.sh e32 --lr-scale 0.3   # fase 2 (0.3 es la tasa del ck_tq2 publicado); MICRO_OVERRIDE=2 delante si 4 no cabe
```

- `setup.sh` crea `$W/venv` y deja el tokenizador en `$W/cache`. Las 500.000 filas (shard 0) las descarga y comprueba `train_w7.py` la primera vez que entrena. <!-- fuente: vast/setup.sh; train_w7.py, open_shard0_prefix y SHARD_SHAS -->
- `medir.sh` ejecuta primero `check_gpu.py`, que compara el camino rápido (BF16, `F.grouped_mm`) con el camino FP32 por experto, y los tests rápidos. Después entrena 40 pasos por micro-lote y escribe una línea con s/paso, tok/s, VRAM pico y horas proyectadas. <!-- fuente: vast/medir.sh; vast/check_gpu.py -->
- `run_full.sh` entrena en segundo plano, guarda `ck_010`, `ck_025`, `ck_050`, `ck_075` y `ck_100` (EMA) y `ck_100_raw` (sin EMA) en `runs/full_e32/`, y evalúa los cinco cortes con el examen oficial y `batch_size 2`. Si el entrenamiento se cae, reanuda desde `_resume/state.pt`, que se guarda cada 10 minutos. El estado se lee en `runs/full_e32/ESTADO`. <!-- fuente: vast/run_full.sh; vast/comun.sh, evaluar_ck; train_w7.py, save_snapshot -->

- `qat_tq2.sh` necesita `runs/full_e32/ck_100_raw`. Entrena en segundo plano, deja en `runs/qat_e32/` el checkpoint ternario `ck_tq2`, `run.log`, `log.jsonl`, `receta.json`, `resumen.json` y `ESTADO`, y evalúa `ck_tq2` con el examen oficial en `runs/eval_qat_e32/`. Reanuda desde `_resume/state.pt` y no repite un entrenamiento ni una evaluación ya terminados. Admite flags de `qat_tq2.py` detrás del preset, por ejemplo `--lr-scale 0.3`. <!-- fuente: vast/qat_tq2.sh; qat_tq2.py, run_qat -->
- `medir.sh qat` entrena 40 pasos de la fase 2 con micro-lotes de 4 y de 2, sin exportar, y escribe s/paso, tok/s, VRAM pico y horas proyectadas. Con `SRC_QAT=runs/full_e32/ck_010` delante sirve cualquier corte float. <!-- fuente: vast/medir.sh, modo qat -->

La receta de la fase 1 es la de alberti-v4: `--ademamix`, `--ema-rate 0.0020`, semilla 101, batch 64 y las primeras 500.000 filas del shard 0 en orden. <!-- fuente: vast/comun.sh, función entrenar -->

## De dónde sale cada fichero

| Fichero | Origen | Cambios |
|---|---|---|
| `modeling_w7.py` | alberti-v4, [Iznardo/parametro-golfo@f2c477a](https://github.com/Iznardo/parametro-golfo/commit/f2c477a5346bbe77d010d7d870e1c80c0052278c) | presets `unamuno_v3_*`, cuantizador opcional (`tq2_qat`) y mHC opcional de 4 streams (`mhc_streams`, apagado; de DAG00DAG33, PR #190) |
| `optim_w7.py` | alberti-v4 | los parámetros de mHC van a AdamW sin weight decay; sin mHC no cambia nada |
| `flops_audit_w7.py` | alberti-v4 | coste del cuantizador cuando está activo |
| `train_w7.py` | alberti-v4 | presets nuevos y flags `--tq2-start` y `--tq2-full` |
| `tq2_qat.py` | cuantizador y KL Top-K de RHerAle/ternary, `src/quant_group256.py` y `src/distill_loss.py` en 55022e3 | calendario de `lam`, exportación, auditoría y destilación sobre la mezcla de 11 ramas |
| `qat_tq2.py` | nuevo, con la receta de `src/train_qat.py` de RHerAle/ternary | fase 2 |
| `tests/referencia_alberti_v4/` | alberti-v4, sin tocar | copia de referencia para comparar bit a bit |
| `tests/test_unamuno_v3.py`, `vast/` | nuevos | |

El código de Iznardo y el de RHerAle/ternary se publican bajo Apache-2.0, igual que este. Con los anchos de alberti-v4 y el cuantizador apagado, el modelo sigue siendo alberti-v4 bit a bit; lo comprueba `test_mhc1_bit_identical_to_alberti_v4`. <!-- fuente: cabeceras de modeling_w7.py y tq2_qat.py; LICENSE del repositorio y de RHerAle/ternary; tests/test_unamuno_v3.py -->
