# Cauce en MiniGolfo

Cauce combina dos formas de predecir el siguiente token. Un Transformer propone una distribución sobre el vocabulario. Un puntero reparte probabilidad entre los tokens ya leídos del mismo documento. Una puerta aprendida mezcla las dos distribuciones. Si un nombre aparece varias veces, el puntero suma la masa de cada aparición.

## Cauce Expertos + SOAP · semilla 101

**1,0357 BPB ponderado a 500 M de tokens.** Son **0,1331 BPB menos que el GPT-98M (−11,39 %)**, **0,0019 menos que Cauce Expertos con Muon (`1,0376`)** y **0,0030 menos que Cauce Léxico (`1,0387`)** con la misma semilla `101`, mejorando en **las cuatro lenguas** (`ES`, `CA`, `GL`, `EU`) desde el corte del 25 % hasta el 100 % y consumiendo **14,44 PFLOPs menos** (`279,40` vs `293,83 × 10¹⁵` FLOPs).

| Corte | ES | CA | GL | EU | Expertos+SOAP | Expertos (Muon) | Δ vs Muon | GPT-98M | Δ vs GPT-98M |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 % (50 M) | 1,1274 | 1,2614 | 1,3218 | 1,4611 | 1,2598 | 1,2587 | +0,0011 | 1,8543 | −0,5945 |
| 25 % (125 M) | 1,0456 | 1,1730 | 1,2309 | 1,3621 | **1,1714** | 1,1718 | −0,0004 | 1,4128 | −0,2414 |
| 50 % (250 M) | 1,0034 | 1,1177 | 1,1784 | 1,2976 | **1,1201** | 1,1261 | −0,0060 | 1,2650 | −0,1449 |
| 75 % (375 M) | 0,9678 | 1,0761 | 1,1383 | 1,2488 | **1,0797** | 1,0868 | −0,0071 | 1,1976 | −0,1179 |
| **100 % (500 M)** | **0,9325** | **1,0319** | **1,0902** | **1,1911** | **1,0357** | 1,0376 | **−0,0019** | 1,1688 | **−0,1331** |

[Resumen y hashes SHA-256](s101_expertos_soap/resumen.json) · [JSON `ck_010`](s101_expertos_soap/results_ck_010.json) · [JSON `ck_025`](s101_expertos_soap/results_ck_025.json) · [JSON `ck_050`](s101_expertos_soap/results_ck_050.json) · [JSON `ck_075`](s101_expertos_soap/results_ck_075.json) · [JSON `ck_100`](s101_expertos_soap/results_ck_100.json)

Mantiene **intacta** la arquitectura de Cauce Expertos (`119.831.632` parámetros totales, `93.289.552` activos, mismo `modeling_cauce.py`), el lote (`25` filas × `20.000` pasos), el promedio móvil `EMA`, el calendario lineal y todos los grupos `AdamW` (incluyendo `router.weight`). Sustituye únicamente `Muon (NS=5)` en las matrices 2D (`layers.*`, `read.*`) por **`SoapOptim`** ([SOAP, Vyas et al., ICLR 2025, arXiv:2409.11321](https://arxiv.org/abs/2409.11321)) agrupado por forma 3D con:
- **Split QKV** (`qkv.weight` `2304×768` dividido en `3×(768×768)` y agrupado junto con `proj.weight`),
- `max_precond_dim=1024` (Two-Sided SOAP en todas las matrices de atención `768×768` y en las 60 matrices MoE `960×768`/`768×960`; One-Sided en las 12 proyecciones MLP densas `1920×768`/`768×1920`),
- `precondition_frequency=25` (800 actualizaciones de eigenbase por iteración de subespacio QR + `eigh` inicial en paso 1),
- `lr=0,0022`, `weight_decay=0,05`, `warm=60`, `betas=(0,95, 0,990032)` y `shampoo_beta=0,990032` (con media acumulada exacta al inicio).

El desglose de cómputo asciende a **279.396.001.367.682.560 FLOPs** (`279,40 × 10¹⁵` ≤ `3 × 10¹⁷`): `229,48 PF` de modelo, `27,87 PF` de atención y copia, **`21,98 PF` de SOAP** (frente a `36,42 PF` de Muon), `0,055 PF` de enrutamiento y `0,0072 PF` de EMA e índices.

Ejecutado en `1× NVIDIA A40` (48 GB, `torch 2.11.0+cu128`): `7.267,99 s` de entrenamiento (`2,0189 h` de GPU), `68.795 tokens/s` y `16,95 GiB` de VRAM máxima asignada.

```bash
python cauce/train.py --lexico --expertos --semilla 101 --micro 25 \
  --optim soap --soap-lr 0.0022 --soap-wd 0.05 --soap-warm 60 \
  --soap-max-dim 1024 --soap-freq 25
run=resultados/cauce-lexico-expertos-soap/s101
```

Atribuciones: arquitectura y código base de Cauce por [EduardGilM](https://github.com/EduardGilM/parametro-golfo) (Apache-2.0); algoritmo SOAP de [Vyas et al. (2024/2025), arXiv:2409.11321](https://arxiv.org/abs/2409.11321), adaptado de la implementación en PyTorch puro de EXP-02 (`experimentos/exp02_optimizadores/optimizers.py`).

## Cauce Expertos · semilla 101

**1,0376 BPB ponderado a 500 M de tokens.** Son 0,1312 BPB menos que el GPT-98M (−11,22 %) y 0,0010 menos que Cauce Léxico con la misma semilla. La mejora del agregado a 500 M llega en el último corte. Es menor que la dispersión de Léxico entre semillas y en gallego se pierden 0,0010 BPB. La comparación recoge tanto el cambio de anchura como el enrutamiento.

| Corte y pesos | ES | CA | GL | EU | Expertos | GPT-98M | Δ | lm-eval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [10 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-expertos-s101/ck_010.zip) | 1,1252 | 1,2619 | 1,3198 | 1,4612 | 1,2587 | 1,8543 | −0,5956 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-expertos-s101/results_ck_010.json) |
| [25 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-expertos-s101/ck_025.zip) | 1,0464 | 1,1736 | 1,2315 | 1,3613 | 1,1718 | 1,4128 | −0,2410 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-expertos-s101/results_ck_025.json) |
| [50 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-expertos-s101/ck_050.zip) | 1,0088 | 1,1237 | 1,1837 | 1,3055 | 1,1261 | 1,2650 | −0,1389 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-expertos-s101/results_ck_050.json) |
| [75 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-expertos-s101/ck_075.zip) | 0,9740 | 1,0827 | 1,1457 | 1,2579 | 1,0868 | 1,1976 | −0,1108 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-expertos-s101/results_ck_075.json) |
| [100 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-expertos-s101/ck_100.zip) | 0,9339 | 1,0342 | 1,0920 | 1,1943 | 1,0376 | 1,1688 | −0,1312 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-expertos-s101/results_ck_100.json) |

[Archivos de Expertos](https://github.com/EduardGilM/parametro-golfo/releases/tag/cauce-expertos-s101) · [SHA-256](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-expertos-s101/SHA256SUMS) · [Resumen](resumen_expertos.json)

Seis de los doce bloques sustituyen el MLP denso por una rama compartida de 960 unidades y cuatro expertos de otras 960. Cada token elige el de mayor puntuación mediante una proyección lineal. La salida del experto se pondera con el doble de la sigmoide de su puntuación. El encaminamiento no descarta tokens ni depende de la capacidad del lote.

Los seis bloques restantes usan MLP de 1.920 unidades. Se añade al objetivo la suma de las pérdidas de equilibrio de carga de los seis enrutadores multiplicada por 0,001. El enrutador usa AdamW con pico 0,0014. Las dos proyecciones de todos los expertos se actualizan con Muon. Se mantienen los 20.000 pasos de 25 filas, la media de pesos y el resto de ajustes de Léxico.

Son 119.831.632 parámetros totales y 93.289.552 activos por token al descontar los tres expertos no elegidos de cada bloque disperso. La estimación 6 × activos × tokens da 279.868.656.000.000.000 FLOPs. El recuento por operaciones incluye 229.481.712.000.000.000 de proyecciones y escalas, 55.296.000.000.000 de enrutamiento, 27.867.648.000.000.000 de atención y copia, 36.419.980.492.800.000 de Muon para todos los expertos y matrices densas y 7.197.897.920.000 de promedio e índices. Total de **293.831.834.390.720.000 FLOPs**.

Una H200, 1166,77 s de entrenamiento (0,3241 h de GPU), 428.532 tokens/s y 15,59 GiB asignados de pico al entrenador. Se usa el mismo entorno y bucle de evaluación de abajo.

```bash
python cauce/train.py --lexico --expertos --semilla 101 --micro 25
run=resultados/cauce-lexico-expertos/s101
```

El enrutamiento a un experto y el equilibrio de carga se inspiran en [Switch Transformers](https://arxiv.org/abs/2101.03961). El experto compartido toma como referencia [DeepSeekMoE](https://arxiv.org/abs/2401.06066). [Receta anterior con sus fuentes exactas](https://github.com/EduardGilM/parametro-golfo/tree/ab20aa9bd5613e848d2ba54f68bcc8bc413c8627/cauce).

## Cauce Léxico · semilla 101

**1,0387 BPB ponderado a 500 M de tokens.** Son 0,1301 BPB menos que el GPT-98M (−11,13 %) y 0,0074 menos que Cauce Libre con la misma semilla. El cambio combina memoria de pares, una puntuación de copia más concentrada, el tamaño del lote y la media de pesos. El resultado corresponde a la receta completa.

| Corte y pesos | ES | CA | GL | EU | Léxico | GPT-98M | Δ | lm-eval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [10 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/ck_010.zip) | 1,1226 | 1,2575 | 1,3142 | 1,4609 | 1,2555 | 1,8543 | −0,5988 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_010.json) |
| [25 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/ck_025.zip) | 1,0448 | 1,1702 | 1,2260 | 1,3614 | 1,1695 | 1,4128 | −0,2433 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_025.json) |
| [50 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/ck_050.zip) | 1,0086 | 1,1235 | 1,1810 | 1,3056 | 1,1255 | 1,2650 | −0,1395 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_050.json) |
| [75 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/ck_075.zip) | 0,9741 | 1,0838 | 1,1417 | 1,2594 | 1,0866 | 1,1976 | −0,1110 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_075.json) |
| [100 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/ck_100.zip) | 0,9351 | 1,0358 | 1,0909 | 1,1964 | 1,0387 | 1,1688 | −0,1301 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_100.json) |

[Archivos de Léxico](https://github.com/EduardGilM/parametro-golfo/releases/tag/cauce-lexico-s101) · [SHA-256](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/SHA256SUMS) · [Resumen](resumen_lexico.json)

En la entrada se combina el token actual con el anterior. Un hash del par selecciona una de 65.536 filas de 64 componentes. Una proyección y una puerta aprendida regulan la contribución del par. EOS reinicia el historial. En la salida se multiplica por 1,65 la puntuación del puntero antes del softmax.

El MLP baja a 2.176 unidades. Son 20.000 pasos de 25 filas. Muon usa 0,010 y un momento que sube de 0,85 a 0,95 en 100 pasos. AdamW usa 0,007 para la entrada, 0,006 para pares, 0,0014 para las demás matrices y 0,008 para escalas y puertas por cabeza, con β₂ = 0,96^0,25. El calentamiento dura 30 pasos. Cada checkpoint exporta el promedio móvil de los pesos con fracción nueva máx(1/paso, 0,005). La reanudación conserva también los pesos de entrenamiento y el estado del optimizador.

Son 97.989.712 parámetros y 293.969.136.000.000.000 FLOPs por 6 × N × D. Contando operaciones se indexan las dos tablas de entrada, se multiplica la salida completa y se suman 243.637.488.000.000.000 FLOPs de proyecciones y escalas, 27.867.648.000.000.000 de atención y copia, 25.367.150.592.000.000 de Muon y 5.887.382.720.000 de promedio e índices. Total de **296.878.173.974.720.000 FLOPs**.

Una H200, 1102,17 s de entrenamiento (0,3062 h de GPU), 453.650 tokens/s y 15,15 GiB asignados de pico al entrenador. Se usa el mismo entorno y bucle de evaluación de abajo.

```bash
python cauce/train.py --lexico --semilla 101 --micro 25
run=resultados/cauce-lexico/s101
```

La representación de pares se inspira en [Bigram Hash y SmearGate](https://github.com/openai/parameter-golf/blob/main/records/track_10min_16mb/2026-03-19_smeargate_orthoinit_muonwd/README.md) y el promedio móvil en [XSA y EMA](https://github.com/openai/parameter-golf/blob/main/records/track_10min_16mb/2026-03-20_11L_XSA4_EMA_Int6_MLP3x_WD04_1.1271/README.md). [Receta anterior con sus fuentes exactas](https://github.com/EduardGilM/parametro-golfo/tree/2bc06e2b3f5460c628b4a6c91e9e1dbe71f39c10/cauce).

## Cauce Libre · semilla 101

**1,0461 BPB ponderado a 500 M de tokens.** Mejora en 0,0304 BPB a Cauce con la misma semilla y en 0,1227 al GPT-98M (10,50 %). La comparación incluye cambios de modelo, optimizador y lote.

| Corte y pesos | ES | CA | GL | EU | Libre | GPT-98M | Δ | lm-eval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [10 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/ck_010.zip) | 1,1968 | 1,3526 | 1,4090 | 1,5636 | 1,3438 | 1,8543 | −0,5105 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_010.json) |
| [25 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/ck_025.zip) | 1,1095 | 1,2480 | 1,3081 | 1,4566 | 1,2463 | 1,4128 | −0,1665 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_025.json) |
| [50 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/ck_050.zip) | 1,0668 | 1,1908 | 1,2502 | 1,3906 | 1,1930 | 1,2650 | −0,0720 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_050.json) |
| [75 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/ck_075.zip) | 1,0065 | 1,1212 | 1,1821 | 1,3052 | 1,1243 | 1,1976 | −0,0733 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_075.json) |
| [100 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/ck_100.zip) | 0,9425 | 1,0414 | 1,0998 | 1,2043 | 1,0461 | 1,1688 | −0,1227 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_100.json) |

[Archivos de Libre](https://github.com/EduardGilM/parametro-golfo/releases/tag/cauce-libre-s101) · [SHA-256](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/SHA256SUMS) · [Resumen](resumen_libre.json)

Cauce Libre separa la tabla de entrada de la proyección al vocabulario. Cada canal aprende cuánto mezclar del token anterior, con reinicio en EOS. En cada cabeza se resta a la atención su componente paralela al valor actual y se regula la salida con una puerta aprendida. Se mantienen los 12 bloques de Cauce y el puntero causal. Inspirado en [XSA](https://github.com/openai/parameter-golf/pull/478), [atención con puertas](https://arxiv.org/abs/2505.06708) y [mezcla con el token anterior](https://github.com/openai/parameter-golf/pull/1851).

Son 10.000 pasos de 50 filas. Muon usa 0,014 y alcanza su momento de 0,95 en 200 pasos. AdamW usa 0,01 para la entrada, 0,002 para salida y copia, 0,008 para escalas y puertas por cabeza, y β₂ = √0,96. El calentamiento dura 60 pasos y la caída lineal ocupa el último 45 %.

Se cuentan los 98.464.080 parámetros en 6 × N × D, que da 2,9539224 × 10¹⁷ FLOPs. El cálculo por operaciones descuenta la tabla de entrada indexada y cuenta la salida completa. Suma 257.643.504.000.000.000 de proyecciones y escalas, 27.867.648.000.000.000 de atención y copia y 13.408.351.027.200.000 de Muon. El total estimado es **298.919.503.027.200.000 FLOPs**.

Una H200, 1.012,39 s (0,2812 h de GPU), 493.883 tokens/s y 28,85 GiB asignados como máximo al entrenador, con el mismo cronómetro que Cauce. Para repetirlo, usa el entorno y el bucle de evaluación de abajo con estos cambios.

```bash
python cauce/train.py --libre --semilla 101 --micro 50
run=resultados/cauce-libre/s101
```

## Cauce original · semilla 101

[Versión exacta de esta primera receta](https://github.com/EduardGilM/parametro-golfo/tree/3da489b1836d6a141328f63d3aec79bf53a3ee0d/cauce) · [Otras semillas y repetición del examen](https://github.com/cervanteslabs/parametro-golfo/pull/37)

**1,0765 BPB ponderado a 500 M de tokens.** La diferencia frente al [GPT-98M de referencia](../baseline/README.md#resultados-del-minigolfo) es −0,0923 BPB (−7,90 %). Se comparan las dos recetas completas. Esta ejecución por sí sola no permite atribuir la mejora a un componente.

| Corte y pesos | ES | CA | GL | EU | Cauce | GPT-98M | Δ | lm-eval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [10 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_010.zip) | 1,2408 | 1,4033 | 1,4605 | 1,6177 | 1,3926 | 1,8543 | −0,4617 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_010.json) |
| [25 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_025.zip) | 1,1244 | 1,2702 | 1,3283 | 1,4737 | 1,2642 | 1,4128 | −0,1486 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_025.json) |
| [50 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_050.zip) | 1,0727 | 1,1994 | 1,2572 | 1,3897 | 1,1983 | 1,2650 | −0,0667 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_050.json) |
| [75 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_075.zip) | 1,0169 | 1,1350 | 1,1952 | 1,3140 | 1,1356 | 1,1976 | −0,0620 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_075.json) |
| [100 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_100.zip) | 0,9688 | 1,0750 | 1,1316 | 1,2383 | 1,0765 | 1,1688 | −0,0923 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_100.json) |

[Archivos de la ejecución](https://github.com/EduardGilM/parametro-golfo/releases/tag/cauce-minigolfo-s101) · [SHA-256 de las descargas](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/SHA256SUMS) · [Resumen y hashes de los pesos](resumen_minigolfo.json)

Una NVIDIA H200, 907,27 s de entrenamiento (0,2520 h de GPU), 551.103 tokens/s y 27,18 GiB de pico asignado por el proceso de entrenamiento. El cronómetro incluye compilación y guardados intermedios. La evaluación se solapó con el entrenamiento en la misma GPU. La medición termina tras la última actualización, antes del guardado y examen finales. El comparador usa el BPB sin redondear y resta la referencia publicada a cuatro decimales.

## Modelo y cómputo

Son 12 capas de ancho 768, 12 cabezas de 64, RoPE, RMSNorm en la entrada de cada subcapa y en Q/K, y MLP ReLU² de 2.432. Cada capa puede recuperar el embedding inicial mediante una escala aprendida por canal. La salida proyecta el estado antes de usar la matriz de embeddings compartida.

En la posición *t* solo se puede copiar una entrada *j ≤ t*. La clave combina los estados de *j* y *j − 1*. Cada EOS reinicia los candidatos del puntero. La atención del tronco sigue siendo causal sobre toda la fila. El objetivo solo interviene al calcular la pérdida. [Las pruebas](test_cauce.py) comparan la pérdida con la distribución completa, verifican la invariancia al cambiar el sufijo y recargan un checkpoint.

| Componente | FLOPs de entrenamiento |
|---|---:|
| 6 × 86.468.496 parámetros × 500 M tokens | 259.405.488.000.000.000 |
| QK y AV causales más la matriz completa de copia | 27.867.648.000.000.000 |
| Cinco iteraciones de Newton–Schulz por paso de Muon | 6.772.123.238.400.000 |
| **Total estimado** | **294.045.259.238.400.000** |

Todos los parámetros están activos. Al cálculo denso del proyecto se le añaden `6 × tokens × ((T + 1) × ancho × capas + T × dimensión del puntero)` con T = 1.000 y puntero de 64. Para cada matriz de Muon de lados a ≤ b se añaden `10 × a² × (2b + a)` por paso. Es una estimación de operaciones matriciales, sin funciones escalares, movimiento de memoria ni evaluación. [El entrenador](train.py) comprueba el límite antes del primer paso.

## Reproducción

Desde la raíz, en Linux con Python 3.12 y una GPU BF16. Se usó `pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime`. Los datos son las 500.000 primeras filas en orden de [la revisión oficial](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285). El entrenador comprueba los SHA-256 del primer parquet y del tokenizador.

```bash
python -m pip install torch==2.16.0 pyarrow==27.0.0 'lm_eval[hf]==0.4.13' transformers==4.57.6 datasets==4.4.2 accelerate==1.16.0 peft==0.22.0
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests
python cauce/test_cauce.py
python cauce/train.py --semilla 101 --micro 50
```

5.000 pasos de 100 filas en dos microlotes. Muon a 0,014 para las matrices del tronco y la proyección de lectura. AdamW para embeddings (0,0025), puntero y puerta (0,0015) y escalas (0,008). Calentamiento de 100 pasos, meseta y caída lineal al 3 % durante el último 45 %. Recorte global del gradiente a 1. Véase [optim.py](optim.py).

Para una prueba corta, añade `--hasta 2 --salida resultados/cauce/prueba`. Para continuar desde un corte completo, conserva la configuración y aumenta o elimina `--hasta`. Si el registro avanzó desde la última copia, el programa se detiene para evitar repetir datos sin advertencia.

## Evaluación

El checkpoint incorpora [el código del modelo](modeling_cauce.py). Revisa ese archivo antes de habilitar `trust_remote_code` en los pesos generados aquí. Se evalúa en FP32 sin límite, con la ventana de 1.000 y prefijo EOS.

```bash
run=resultados/cauce/s101
for ck in ck_010 ck_025 ck_050 ck_075 ck_100; do
  python -m lm_eval --model hf --model_args pretrained=$run/$ck,trust_remote_code=True,prefix_token_id=1 \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks --batch_size 16 --output_path "$run/evals/$ck"
  python evals/bpb_heldout/tools/bpb_ponderado.py "$run/evals/$ck"
done
```

## Referencias

La mezcla se basa en los modelos con [puntero](https://arxiv.org/abs/1609.07843) y [generación con copia](https://arxiv.org/abs/1704.04368). La receta usa ideas de [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) y el algoritmo [Muon de Keller Jordan y colaboradores](https://github.com/KellerJordan/Muon). Se conservan las [licencias y atribuciones del corpus y el examen](../README.md#licencia-y-contribuciones).
