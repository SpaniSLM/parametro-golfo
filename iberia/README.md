<!-- SPDX-License-Identifier: Apache-2.0 -->
# Iberia-MoE

## Iberia v4 para Minigolfo

Los presets `iberia-500k-*` recorren exclusivamente las primeras 500.000 filas en orden.
Cada vuelta empieza en la fila cero. El lector comprueba el SHA-256 del primer parquet y
solo abre ese shard. Los pilotos usan un prefijo de 120.000 filas y el 24 % de los pasos.
Los presupuestos son analíticos, en PF, con el microlote indicado y sin `--spline-ckpt`.

| Preset | Pasos | Microlote | Filas repetidas | 6ND activo | Operativo | 6ND con tablas completas |
|---|---:|---:|---:|---:|---:|---:|
| `iberia-500k-a` | 5.000 | 10 | 0 | 286,256187 | 287,792490 | 292,539195 |
| `iberia-500k-a15` | 7.500 | 10 | 250.000 | 282,878105 | 282,222551 | 292,302617 |
| `iberia-500k-b` | 10.000 | 10 | 500.000 | 277,930230 | 276,214612 | 290,496246 |
| `iberia-500k-b-tied` | 10.000 | 10 | 500.000 | 277,930230 | 268,429903 | 290,496246 |
| `iberia-500k-c` | 15.000 | 20 | 1.000.000 | 272,235825 | 258,382535 | 291,084849 |
| `iberia-500k-cplus` | 15.000 | 20 | 1.000.000 | 282,955185 | 284,505854 | 292,379697 |
| `iberia-500k-d` | 20.000 | 20 | 1.500.000 | 279,544044 | 285,805880 | 292,110060 |
| `iberia-a120` | 1.200 | 10 | 0 | 68,701485 | 69,070198 | 70,209407 |
| `iberia-b120` | 2.400 | 10 | 120.000 | 66,703255 | 66,291507 | 69,719099 |
| `iberia-b120-tied` | 2.400 | 10 | 120.000 | 66,703255 | 64,423177 | 69,719099 |
| `iberia-c120` | 3.600 | 20 | 240.000 | 65,336598 | 62,011808 | 69,860364 |
| `iberia-500k-cplus` | 15.000 | 20 | 1.000.000 | 282,955185 | 284,505854 | 292,379697 |
| `iberia-c120-plus` | 3.600 | 20 | 240.000 | 67,909244 | 68,281405 | 70,171127 |
| `iberia-500k-d` | 20.000 | 20 | 1.500.000 | 279,544044 | 285,805880 | 292,110060 |
| `iberia-d120` | 4.800 | 20 | 360.000 | 67,090571 | 68,593411 | 70,106414 |

### Resultados medidos (`iberia-500k-c`, semilla 101)

Selección en 10 pilotos controlados (`120.000` filas únicas, reserva disjunta `[460.000, 500.000)` del shard 0, sin tocar el examen oficial):

| Piloto | Épocas | Activos / Totales | Máscaras repetición | `BPB_proxy` | Δ vs `C120` (mBPB) |
|---|---:|---|---|---:|---:|
| `C120` (`table_dim=32`) | 3,0 | 30,2 M / 140,7 M | `0 / 0,05 / 0,08` + tablas | **1,057782** | 0,00 |
| `C120-plus-masked` (MI por profundidad, `table_dim=16`) | 3,0 | 31,4 M / 156,3 M | `0 / 0,05 / 0,08` + tablas | 1,058516 | +0,73 |
| `B120-nomask` | 2,0 | 46,3 M / 265,2 M | desactivadas | 1,059349 | +1,57 |
| `C120-nomask` | 3,0 | 30,2 M / 140,7 M | desactivadas | 1,059487 | +1,71 |
| `B120-nocalib` (`CopyAbstain v3`) | 2,0 | 46,3 M / 265,2 M | `0 / 0,05` + tablas | 1,060060 | +2,28 |
| `B120` (`CopyAbstain v4`) | 2,0 | 46,3 M / 265,2 M | `0 / 0,05` + tablas | 1,060277 | +2,49 |
| `D120-masked` (`table_dim=16`) | 4,0 | 23,3 M / 101,8 M | `0 / 0,05 / 0,08 / 0,10` + tablas | 1,060575 | +2,79 |
| `B120-tied-nomask` (7 bancos compartidos) | 2,0 | 46,3 M / 149,6 M | desactivadas | 1,067395 | +9,61 |
| `A120` (1 época, 95,4 M activos) | 1,0 | 95,4 M / 355,6 M | desactivadas | 1,101241 | +43,46 |
| `B120-fresh` (referencia 240k filas únicas) | 1,0 | 46,3 M / 265,2 M | desactivadas | 1,051342 | −6,44 |

Evaluación oficial completa de `iberia-500k-c` (`lm-eval 0.4.13`, FP32, `prefix_token_id=1`, `max_length=1000`, 1× RTX 5090, `2,35 h`, `177.158 tok/s`, `16,87 GiB` VRAM, `filas_repetidas=1.000.000`, comprobación PR #149 `future_diff=0.0` y `neighbor_diff=0.0` en los cinco cortes):

| Corte | Tokens | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|---:|
| `ck_010` | 150.000.000 | 1,047821 | 1,166977 | 1,222157 | 1,344833 | 1,165922 |
| `ck_025` | 375.000.000 | 0,961556 | 1,059885 | 1,118085 | 1,224828 | 1,065182 |
| `ck_050` | 750.000.000 | 0,927246 | 1,015719 | 1,075814 | 1,170280 | 1,023261 |
| `ck_075` | 1.125.000.000 | 0,904706 | 0,989647 | 1,049207 | 1,140107 | 0,997675 |
| **`ck_100`** | **1.500.000.000** | **0,892708** | **0,975477** | **1,035404** | **1,121396** | **0,983539** |
| `iberia-c120-plus` | 3.600 | 20 | 240.000 | 67,909244 | 68,281405 | 70,171127 |
| `iberia-d120` | 4.800 | 20 | 360.000 | 67,090571 | 68,593411 | 70,106414 |

El límite de cada cómputo es 292,5 PF en C+ y D y 293 PF en los demás presets de v4. En B-tied las
matrices de expertos se almacenan y actualizan una vez por pareja de capas. Se cuentan
las 14 ejecuciones con tres expertos por token. Los routers y las splines son independientes.
El entrenamiento usa `grouped_mm` sin relleno. Para que la evaluación en CUDA sea idéntica
bit a bit al cambiar otra fila o un documento anterior, agrupa los expertos en bloques
fijos de 64 y suma las probabilidades de cada token en orden estable.

En A, A15, B y C las ocho tablas de 32 dimensiones suman 2.094.592 parámetros. Una máscara por token y
tabla se aplica antes de PLE y de las cuatro lecturas Engram. Desde la segunda vuelta
se enmascaran también salidas individuales de expertos enrutados. Se conservan las tres
asignaciones y el experto compartido. Las máscaras se desactivan en evaluación.

C+ y D usan bloques de 256 tokens, atención global en las capas 3, 7, 10 y 13
(desde cero) y ocho tablas de 16 dimensiones con 1.047.296 parámetros. En C+,
los anchos por experto enrutado y compartido son 224 y 464 en las seis primeras
capas, 256 y 368 en las dos centrales y 288 y 272 en las seis últimas. Así se
mantienen 1.136 unidades activas por capa durante tres vueltas. D usa 192 y 208
en las 14 capas, con 784 unidades activas durante cuatro vueltas. Ambos desactivan
las máscaras por defecto. Se pueden activar con `--repeat-expert-mask` y
`--repeat-table-mask-scale`.

En C+ y D, `presupuesto.parametros.totales` cuenta los parámetros de PyTorch.
El archivo de pesos incluye además 672 valores de control de los routers.
`presupuesto.checkpoint_numel` y el campo `parametros` del resumen cuentan todos
los valores guardados, como el verificador de la clasificación.

CopyAbstain añade al selector la tasa de aciertos y el soporte de cada una de las diez
ramas. Solo puntúa predicciones del paso anterior frente al token ya visible. Cada EOS
y el primer token posterior empiezan con tasa 1/3 y soporte cero. Las sumas segmentadas
usan punto fijo de 48 bits fraccionarios para evitar residuos de documentos anteriores.
La tasa puede bajar tras un fallo. El soporte crece con las oportunidades de copia.

La ponderación `multiepoch_ess` parte de pesos uniformes y alcanza el objetivo moderado
(0,60 para la cuota, 0,50 para los bytes y 1,60 para Wiki) al 40 % del calendario.
En filas repetidas se conserva el 80 % de la desviación respecto a uno. Se contraen los
pesos objetivo y la trayectoria para mantener un ESS relativo mínimo de 0,88.

### Piloto B120 y continuación con filas nuevas

```bash
python -m iberia.train --preset iberia-b120 --out resultados/iberia/B120 --save-extra-steps 1200 --stop 1200
python -m iberia.train --preset iberia-b120 --out resultados/iberia/B120
python -m iberia.train --preset iberia-b120 --out resultados/iberia/B240-fresh --branch-from resultados/iberia/B120/_extra/step_001200.pt --fresh-continuation
python -m iberia.eval_run --mode proxy --val-split shard0 --checkpoint resultados/iberia/B120/ck_100 --out resultados/iberia/proxy-B120
```

`--save-extra-steps` admite pasos separados por comas. Cada archivo incluye el cursor,
modelo, sesgos de router, EMA, estado de rescate, optimizadores, generadores aleatorios
y metadatos de los pesos de fila. Se conservan los cinco cortes habituales del original.
Una rama escribe en un directorio nuevo desde el paso siguiente al corte. Repite el
comando de la rama para reanudarla. Los cortes anteriores siguen en el directorio original.

En B120 y B120-tied, `--fresh-continuation` en el paso 1.200 consume las filas
`[120000, 240000)` sin máscaras de repetición y conserva la ponderación de la primera
vuelta. Para comparar con otra vuelta del mismo prefijo omite esa opción. Se admiten
`--repeat-expert-mask 0,0.05`, `--repeat-table-mask-scale 1`, `--no-copy-calib` y `--no-lang`.
Al retirar componentes se conservan los momentos de Adam de los parámetros restantes.

La validación de los pilotos v4 reserva `[460000, 500000)` por defecto. También se puede
usar `--val-start 460000 --val-rows 40000`. Se rechazan los solapamientos con entrenamiento.
La reserva histórica se selecciona con `--val-split legacy`. Las pruebas `--smoke`
usan una vuelta de 40 pasos sintéticos en v4, con el mismo mecanismo de reinicio.

## Variantes anteriores

Experimento A/B de 14 capas y ancho 320. Cada capa activa tres de 48 expertos propios y un experto compartido. Ambos modelos usan atención por bloques, Spline-KAN7, Engram, MorphEmbed, ROSA2 y una mezcla de once ramas de generación y copia. Lang añade un predictor causal del idioma y la fuente. Solo v1 Lang aplica afinidades suaves en las últimas cuatro capas. La inferencia utiliza exclusivamente los tokens.

En v2 los 14 routers usan logits sin acotar y un sesgo por experto. Durante el entrenamiento, Base y Lang ponderan las asignaciones por idioma (4/7 para ES y 2 para CA, GL y EU), independientemente de los pesos de la NLL. Cada paso acumula los recuentos ponderados de todos los microlotes para actualizar los sesgos. El despacho y el rescate usan recuentos enteros. La pérdida Switch calcula las proporciones por microlote, divide la suma ponderada por el número de tokens y promedia las 14 capas. Se registra antes de multiplicarla por 0,004 en `router_aux`. El máximo entre expertos de cada capa se registra en `layer_weighted_ratios`, su media en `weighted_load_ratio` y su máximo en `max_target_ratio`.

V2 amplía Canon a ocho posiciones en el tronco y usa cuatro en las claves de los punteros y en Engram. Las once tablas de 80 dimensiones incluyen una secuencia de cinco tokens canónicos, el par canónico a distancia tres y el token canónico previo con el sufijo actual de cuatro caracteres. El descuento de sufijos parte de 0,475 y puede aproximarse a cero.

La mezcla de expertos aplica softmax a los tres logits aprendidos seleccionados. Los sesgos de control y rescate solo afectan a la selección. La rama larga intenta los órdenes 6 y 5 y después un trigrama que compara el primer y el último token. La rama canónica usa el orden más largo disponible entre 1 y 3. Los empates modales se resuelven por primera aparición en el documento. La clave nula de los punteros devuelve su masa al generador.

## Ejecución desde la raíz

Usa el [entorno del proyecto](../AGENTS.md), Transformers 4.57.x, PyTorch con CUDA BF16 y `torch.nn.functional.grouped_mm` (probado con 2.11). La compilación requiere Triton compatible con PyTorch. En Windows con PyTorch 2.11 se probó `triton-windows==3.6.0.post26`. Para ejecutar sin Inductor usa `--no-compile`. La prueba CPU usa datos sintéticos, dimensiones reducidas y BMM con relleno contabilizado.

```bash
python -m iberia.budget
python -m unittest tests/test_iberia.py -v
python -m iberia.train --smoke --preset iberia-lang-pilot --stop 4
python -m iberia.train --preset iberia-base-pilot --seed 101 --micro 2 --out resultados/iberia/A
python -m iberia.train --preset iberia-lang-pilot --seed 101 --micro 2 --out resultados/iberia/B
python -m iberia.train --preset iberia-v2-base-pilot --seed 101
python -m iberia.train --preset iberia-v2-lang-pilot --seed 101
```

El lector verifica el SHA-256 de cada shard del [corpus fijado](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285/data). Busca los parquet en `--data-dir`, en la caché local o en el Hub. Guarda tokens, metadatos y bytes de los objetivos en `--cache-dir`. La trayectoria de pesos se calcula sobre todo el prefijo, con contracción a ESS relativo mínimo de 0,88. El lote efectivo de 100 filas mantiene el orden y exige un microlote divisor de 100.

`--stop N` fija el último paso sin cambiar el calendario. Repite el comando con un límite superior o sin límite para reanudar. SIGINT y SIGTERM guardan el estado al terminar el paso. Se guarda también cada `--resume-every N` pasos y en cada corte. Conserva la configuración y el código al reanudar. El directorio contiene `receta.json`, `log.jsonl`, `resumen.json`, `_resume/state.pt` y cortes HF al 10, 25, 50, 75 y 100 %. Se exporta el EMA con los sesgos de enrutado en FP32 por defecto. `--save-bf16` reduce la precisión de la copia exportada.

## Presupuesto

Valores analíticos en PF con los microlotes predeterminados de 5 filas en v1 y 25 en v2, sin relleno ni checkpointing adicional.

| Preset | Pasos | Parámetros almacenados | Activos | Operativo | 6ND activo |
|---|---:|---:|---:|---:|---:|
| `iberia-base-pilot` | 2.500 | 303.559.561 | 24.841.417 | 36,021828 | 37,262126 |
| `iberia-lang-pilot` | 2.500 | 303.705.705 | 24.987.561 | 36,408027 | 37,481342 |
| `iberia-base-1950` | 19.500 | 303.559.561 | 24.841.417 | 280,970260 | 290,644579 |
| `iberia-lang-1950` | 19.500 | 303.705.705 | 24.987.561 | 283,982611 | 292,354464 |
| `iberia-v2-base-pilot` | 2.500 | 332.954.809 | 24.894.009 | 36,035420 | 37,341014 |
| `iberia-v2-lang-pilot` | 2.500 | 333.100.185 | 25.039.385 | 36,421607 | 37,559078 |
| `iberia-v2-base-1946` | 19.460 | 332.954.809 | 24.894.009 | 280,499710 | 290,662449 |
| `iberia-v2-lang-1946` | 19.460 | 333.100.185 | 25.039.385 | 283,505791 | 292,359859 |

El auditor aborta si el operativo o el 6ND activo supera 293 PF en v1 o 292,5 PF en v2. Cuenta una fila por tabla Engram porque cada token consulta una sola dirección de cada tabla y reutiliza su resultado. Incluye íntegros los embeddings y la morfología. El campo `flops_6nd_full_tables` muestra el coste de contar todas las filas. La admisibilidad de esta convención y de los prefijos largos depende de las reglas del proyecto.

En v2 las reservas adicionales por token suman 215.040 FLOPs de Canon en el tronco, 3.072 en los punteros, 43.008 de balance y 121.344 de memoria léxica. Las proyecciones K/V y PLE se cuentan aparte en las matrices lineales. Son estimaciones analíticas del entrenamiento.

El operativo suma matrices, pares de atención redondeados por bloque y recálculo de QK, punteros, composición por microlote, optimizadores, EMA y reservas escalares. La spline personalizada guarda la preactivación y los coeficientes. `--spline-ckpt` activa checkpointing explícito de las splines y añade 3,354624 PF a 1.950 M. El perfil de memoria depende del equipo y del microlote.

Perfil sintético de `iberia-lang-pilot` en una RTX 4070 de 12 GB con Inductor, BF16 y 100 filas de 1.000 objetivos por paso. Se midieron diez actualizaciones completas por microlote, incluida la EMA. La media de tiempo excluye la primera actualización por la compilación. Los picos corresponden al asignador de PyTorch.

| Microlote | Segundos/paso | Tokens/s | GiB asignados | GiB reservados |
|---:|---:|---:|---:|---:|
| 1 | 12,467 | 8.021 | 6,549 | 7,133 |
| 2 | 6,484 | 15.421 | 6,952 | 7,809 |

Cada paso registró 4.200.000 asignaciones, sin relleno ni expertos vacíos. Estas mediciones no estiman el BPB.

## Evaluación

```bash
python -m iberia.eval_run --mode proxy --checkpoint resultados/iberia/A/ck_100 --out resultados/iberia/proxy-A
python -m iberia.eval_run --mode proxy --checkpoint resultados/iberia/B/ck_100 --out resultados/iberia/proxy-B
python -m iberia.eval_run --mode official --run resultados/iberia/completo --out resultados/iberia/eval --draft iberia
```

Compara los pilotos con la reserva interna `[1960000, 2000000)`. `rows.jsonl` conserva identificador absoluto, idioma, Wiki, NLL en nats y bytes para bootstrap pareado por bloques. `proxy.json` pondera Web y Wiki por igual y aplica 40/20/20/20 entre idiomas. Incluye información mutua de las rutas en nats y precisión causal de Lang. `--max-rows N` acorta la prueba y las métricas sin cobertura quedan en `null`. Entrena la variante elegida desde cero con el calendario largo.

Reserva el examen oficial para la evaluación final. El ejecutor usa lm-eval con `prefix_token_id=1`, `max_length=1000` y `trust_remote_code=True`. Carga únicamente checkpoints de confianza. `--draft` prepara un borrador local que debe completarse según la [guía del leaderboard](../leaderboard/README.md).

## Licencia y atribución

[Apache-2.0](../LICENSE). Se adaptan componentes de [MorfMoRE](../morfmore) de FranciscoAndreo y Golfo MoE. Se conservan las atribuciones a [Pícaro](https://github.com/ArthurOstapenko/parametro-golfo/tree/b42cb26496d2ceb914bff5284b5f1b9d731e8392/experimentos/picaro) de ArthurOstapenko, Cauce Léxico de EduardGilM, [NorMuon V4](https://github.com/cervanteslabs/parametro-golfo/pull/67) de maarcoscuesta18, Brétema de rubenfb23, [Machado](https://github.com/Iznardo/parametro-golfo/tree/6bc8f6b001deac1ac307c62affd6899d773fbb9c/experimentos/machado) de Iznardo y [Engram-MoE](https://github.com/cervanteslabs/parametro-golfo/pull/124) de hsilvosa. Los datos y el tokenizador conservan sus [atribuciones originales](../README.md#licencia-y-contribuciones).
