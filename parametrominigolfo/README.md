# DoryNeon en Parámetro MiniGolfo

Prueba de entrenamiento desde cero que combina el núcleo recurrente de [Dory 2.0, PR 54](https://github.com/cervanteslabs/parametro-golfo/pull/54) con atención local y global, mezcla de expertos y lectura residual inspiradas en [Open-Neon de Kye Gomez, versión 0.2.0](https://github.com/kyegomez/Open-Neon/tree/4631a278d2552a20a7275a13d1ab6d18dc3c01d4).

El objetivo es medir el BPB del último corte con un límite de entrenamiento de **3 × 10¹⁷ FLOPs**. El cómputo determina los cortes y el prefijo del corpus. El examen se usa únicamente para puntuar. Se fijaron la receta, la semilla 101, los cinco cortes y los dos controles de inferencia antes de medir el primer BPB.

## Resultados de la semilla 101

[Pesos de los cinco cortes](https://github.com/EduardGilM/parametro-golfo/releases/tag/doryneon-minigolfo-s101) · [Modelo final](https://github.com/EduardGilM/parametro-golfo/releases/download/doryneon-minigolfo-s101/ck_100.zip) · [Configuración final](s101/config.json) · [JSON de evaluación](s101/results_ck_100.json) · [Cómputo](s101/auditoria_flops.json) · [Tabla por profundidad](https://github.com/EduardGilM/parametro-golfo/releases/download/doryneon-minigolfo-s101/tabla-k.csv)

Los cinco JSON de [s101](s101) conservan los campos de lm-eval que valida el agregador del proyecto. Se han extraído con `leaderboard/preparar_envio.py`. El [registro](s101/log.jsonl) permite comprobar el cómputo sin descargar los pesos. La [verificación](s101/verificacion.json) incluye el SHA-256 de cada archivo de pesos.

El entrenamiento completó 3.906 pasos en una NVIDIA H200 a 228.552 tokens/s de media. Duró 0,6077 horas de GPU, con un máximo de 39,83 GiB asignados por PyTorch. El cronómetro de entrenamiento incluye la compilación del primer paso y los guardados. Las pausas de evaluación se contabilizan aparte. El auditor reprodujo los 162 registros de cómputo y los cinco cortes.

| Corte | k | ES | CA | GL | EU | BPB ponderado | Δ frente a GPT-98M en el mismo corte |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10 % | 1 | 1,3699 | 1,5455 | 1,6129 | 1,7839 | **1,5364** | −0,3178 (−17,14 %) |
| 25 % | 1 | 1,1699 | 1,3128 | 1,3831 | 1,5241 | **1,3120** | −0,1008 (−7,13 %) |
| 50 % | 1 | 1,0810 | 1,2100 | 1,2689 | 1,4045 | **1,2090** | −0,0559 (−4,42 %) |
| 75 % | 4 | 1,0302 | 1,1483 | 1,2091 | 1,3301 | **1,1496** | −0,0480 (−4,01 %) |
| 100 % | 4 | 0,9793 | 1,0881 | 1,1465 | 1,2578 | **1,0902** | −0,0786 (−6,72 %) |

### Referencias y controles finales

El [GPT-98M](../leaderboard/referencia/baseline/bpb/ck_100.json) es la referencia del repositorio. La tabla compara el corte final en BF16, con menor BPB como mejor resultado. `k` indica las vueltas del núcleo recurrente en inferencia. Cada familia usa los mismos pesos en todas sus filas. Se han comprobado las evaluaciones [publicadas de Dory 2.0](https://github.com/EduardGilM/parametro-golfo/releases/tag/dory2-minigolfo-s101) y se ha reproducido su fila de cuatro vueltas en la misma H200 que DoryNeon.

| Modelo | ES | CA | GL | EU | Ponderado | Δ vs GPT-98M |
|---|---:|---:|---:|---:|---:|---:|
| GPT-98M | 1,0491 | 1,1735 | 1,2297 | 1,3424 | **1,1688** | — |
| Dory 2.0 k=1 | 0,9951 | 1,1049 | 1,1636 | 1,2767 | **1,1071** | −0,0617 (−5,28 %) |
| Dory 2.0 k=2 | 0,9929 | 1,1013 | 1,1608 | 1,2732 | **1,1042** | −0,0646 (−5,53 %) |
| Dory 2.0 k=3 | 0,9928 | 1,1010 | 1,1606 | 1,2731 | **1,1040** | −0,0647 (−5,54 %) |
| Dory 2.0 k=4 | 0,9926 | 1,1010 | 1,1605 | 1,2730 | **1,1039** | −0,0648 (−5,55 %) |
| DoryNeon k=1 | 0,9794 | 1,0882 | 1,1466 | 1,2577 | **1,0902** | −0,0785 (−6,72 %) |
| DoryNeon k=2 | — | — | — | — | **Sin medir** | — |
| DoryNeon k=3 | — | — | — | — | **Sin medir** | — |
| DoryNeon k=4 | 0,9793 | 1,0881 | 1,1465 | 1,2578 | **1,0902** | −0,0786 (−6,72 %) |

Las dos filas sin BPB solo tienen medidas de tiempo. El [CSV completo](https://github.com/EduardGilM/parametro-golfo/releases/download/doryneon-minigolfo-s101/tabla-k.csv) incluye también los controles FP32 y las evaluaciones publicadas de Dory 2.0 fuera del intervalo de entrenamiento, con 5, 6, 8, 12 y 16 vueltas. Los tiempos de cada familia proceden de su propio protocolo de medida.

La ejecución de referencia de Dory 2.0 declara 2,92922 × 10¹⁷ FLOPs con 6ND y 3,13788 × 10¹⁷ con su contador ampliado. Para DoryNeon ambos recuentos se detallan [más abajo](#cómputo-de-entrenamiento). Las recetas y las convenciones de cómputo difieren, lo que limita la interpretación de la comparación.

La diferencia es DoryNeon a cuatro vueltas menos el control. Un valor negativo favorece a DoryNeon a cuatro vueltas. Las victorias cuentan documentos con menor BPB a cuatro vueltas.

| Control | Δ ponderado | Intervalo del 95 % | Victorias |
|---|---:|---:|---:|
| DoryNeon a una vuelta | −0,00006 | [−0,00013 · +0,00002] | 51/600 |
| Dory 2.0 reevaluado | −0,01374 | [−0,01452 · −0,01299] | 530/600 |

Los controles de una y cuatro vueltas en DoryNeon usan los mismos pesos y cambian la profundidad de inferencia. El resultado principal se fijó a cuatro vueltas antes de evaluar el examen. Las comparaciones entre documentos no sustituyen un estudio de variación entre semillas.

### Qué aportan las vueltas en inferencia

Con estos pesos, usar una vuelta reduce el tiempo de procesamiento del contexto un **54,8 %**. No se detecta una ventaja clara de las vueltas adicionales en BPB. La comparación principal a cuatro vueltas mejora un **1,25 %** respecto a Dory 2.0 en BF16. Para aislar el efecto de entrenar con varias vueltas haría falta una ejecución de DoryNeon entrenada siempre a una vuelta y con el mismo presupuesto.

Al observar tantos empates en BF16 se repitió la evaluación en FP32, con TF32 desactivado. El control de precisión se decidió después de ver los resultados. Se mantiene la medición BF16 a cuatro vueltas como resultado principal.

| Precisión | BPB k=1 | BPB k=4 | Δ de k=4 frente a k=1 | Intervalo del 95 % | Mejores / empates / peores con k=4 |
|---|---:|---:|---:|---:|---:|
| BF16 | 1,0902498 | 1,0901924 | −0,0000574 | [−0,0001330 · +0,0000162] | 51 / 506 / 43 |
| FP32 | 1,0900228 | 1,0900293 | +0,0000065 | [−0,0000040 · +0,0000166] | 283 / 0 / 317 |

En FP32 se evalúan los pesos originales con las operaciones de PyTorch para GDP. El recorrido BF16 usa FLA. La comparación entre precisiones incluye diferencias de implementación numérica. El signo del cambio entre una y cuatro vueltas se invierte y ambos intervalos contienen cero.

| Modelo | ES | CA | GL | EU | Ponderado | Δ vs GPT-98M |
|---|---:|---:|---:|---:|---:|---:|
| GPT-98M | 1,0491 | 1,1735 | 1,2297 | 1,3424 | **1,1688** | — |
| Dory 2.0 k=1 | 0,9950 | 1,1047 | 1,1636 | 1,2765 | **1,1070** | −0,0618 (−5,29 %) |
| Dory 2.0 k=4 | 0,9926 | 1,1010 | 1,1604 | 1,2731 | **1,1039** | −0,0648 (−5,55 %) |
| DoryNeon k=1 | 0,9791 | 1,0879 | 1,1463 | 1,2576 | **1,0900** | −0,0787 (−6,74 %) |
| DoryNeon k=4 | 0,9791 | 1,0879 | 1,1463 | 1,2576 | **1,0900** | −0,0787 (−6,74 %) |

#### Tiempo por lote en H200

| Vueltas | P10 en ms | Mediana en ms | P90 en ms | Tokens/s |
|---:|---:|---:|---:|---:|
| 1 | 24,649 | 24,681 | 24,724 | 648.263 |
| 2 | 34,598 | 34,636 | 34,678 | 461.947 |
| 3 | 44,550 | 44,603 | 44,684 | 358.717 |
| 4 | 54,519 | 54,558 | 54,620 | 293.263 |

El [cronómetro](inference.py) mide con eventos de CUDA el pase completo hasta los logits en BF16. Usa las primeras 16 secuencias de 1.000 tokens del corpus, ya en la GPU, cinco calentamientos y 32 mediciones por profundidad en orden rotatorio. El rendimiento es 2,21 veces mayor a una vuelta que a cuatro. La prueba mide el procesamiento de contexto y excluye la generación token a token.

En los mismos 16.000 tokens, el diagnóstico de rutas en CPU y FP32 muestra cambios de estado relativos del 0,183 %, 0,169 % y 0,177 % en las vueltas 2, 3 y 4. En la capa 14 se repiten el 45,4 %, 96,9 % y 97,2 % de las asignaciones de la vuelta previa. Los ocho expertos de cada capa recibieron tokens.

## Cómputo de entrenamiento

La [regla de MiniGolfo](../README.md#reglas) pide explicar los bloques repetidos y los expertos activos. La [convención para modelos híbridos sigue pendiente](../README.md#pendiente). DoryNeon usa una estimación algorítmica ampliada. El [planificador](budget.py) suma lotes enteros de 128.000 tokens y se detiene **antes** del primero que excedería el límite de FLOPs o filas. También rechaza los planes que no llegan al 99 % del presupuesto. Cada corte intermedio corresponde al primer lote completo que alcanza su umbral.

| Corte | Paso | Tokens | Vueltas al evaluar | FLOPs acumulados | % de 3 × 10¹⁷ |
|---|---:|---:|---:|---:|---:|
| 10 % | 450 | 57.600.000 | 1 | 30.017.146.060.800.000 | 10,0057 % |
| 25 % | 1.125 | 144.000.000 | 1 | 75.042.865.152.000.000 | 25,0143 % |
| 50 % | 2.249 | 287.872.000 | 1 | 150.019.025.534.976.000 | 50,0063 % |
| 75 % | 3.156 | 403.968.000 | 4 | 225.007.716.961.714.176 | 75,0026 % |
| 100 % | 3.906 | 499.968.000 | 4 | 298.993.044.969.652.224 | 99,6643 % |

La última fila deja **1.006.955.030.347.776 FLOPs de margen** y 32 filas del primer fichero. No se repiten ni se barajan filas. El cierre usa el último lote completo que cabe en el corpus. La granularidad del lote explica los pequeños excesos sobre las marcas intermedias.

| Partida | FLOPs en el plan de la semilla 101 |
|---|---:|
| Proyecciones lineales por token, incluido el experto compartido, el enrutador, los adaptadores y la salida | 228.513.245.921.280.000 |
| Proyecciones de los dos expertos seleccionados por token | 31.950.718.894.080.000 |
| Convoluciones causales por canal | 170.788.552.704.000 |
| **Subtotal 6ND de matrices activas** | **260.634.753.368.064.000** |
| Recurrencia Gated DeltaProduct | 4.158.329.978.880.000 |
| Atención local con el coste de la matriz completa | 22.403.727.360.000.000 |
| Atención global triangular causal | 8.489.228.267.520.000 |
| Mezcla de expertos y lectura de bloques | 32.320.512.000.000 |
| Proyecciones de condicionamiento por microlote | 143.067.316.224 |
| Productos matriciales de Muon | 3.274.542.415.872.000 |
| **Total ampliado** | **298.993.044.969.652.224** |

- Una multiplicación y una suma cuentan como dos FLOPs. Se estiman dos pasadas equivalentes para el gradiente además de la pasada directa. Las matrices por token se cuentan en **cada** ejecución del núcleo, incluidas las repeticiones con pesos compartidos. El embedding de entrada se consulta por índice. La proyección al vocabulario se cuenta íntegra. BF16 no recibe descuento.
- Para GDP se usa la fórmula de [Dory](../dory2/modeling_dory2.py#L563), `3 (4m + 2) Hᵥ dᵥ dₖ` por token y capa. Para cada par de atención se cobran los productos QK y AV. Se usan `T²` pares locales aunque la ventana sea de 256 y `T(T + 1)/2` globales, con `T = 1000`. La mezcla se estima en `3d (12 + 2 top_k n_MoE)` por token.
- En cada paso de Muon se añaden cinco iteraciones de Newton-Schulz con `4a²b + 2a³` FLOPs por matriz de lados `a ≤ b`. PyTorch cuenta 838.336.512.000 FLOPs de productos matriciales por paso.
- La cifra es una estimación de operaciones principales de entrenamiento. Quedan fuera las operaciones escalares de normalización, activación, RoPE, softmax, pérdida, clipping y actualización del optimizador, así como la ordenación, el tráfico de memoria, el relleno y las recomputaciones internas de los kernels. Tampoco se carga al modelo el coste de compilar, verificar ni evaluar. Los tiempos de alquiler sí incluyen estas tareas.
- El [auditor independiente](audit_flops.py) ejecuta las cinco combinaciones de profundidad y condicionamiento a anchura real en CPU con una secuencia corta. Observa las llamadas a las capas y las asignaciones de expertos, extrapola a 1.000 posiciones según las fórmulas anteriores y traza los productos de Muon con `FlopCounterMode`. Reconstruye la serie de lotes a partir de la semilla sin llamar a `cost` ni a `plan` y la compara con los registros y los cinco cortes. El CSV reconstruye todos los lotes y distingue mediante `contrastado_con_log` los pasos que el entrenamiento registró directamente. La comprobación cubre la fórmula y su implementación. Las instrucciones físicas de la H200 dependen además de los kernels.

## Qué se combinó

- El diseño de **Dory 2.0** se adapta a una entrada de ocho subcapas, núcleo de diez y salida de ocho, con ancho 640, vocabulario de 16.384 entradas y matrices de entrada y salida independientes. Hay cuatro subcapas físicas Gated DeltaProduct de tres reflexiones, ocho MLP con ReLU al cuadrado y una actualización adaptativa del estado. Se conserva el prior de salida `first_only`, el condicionamiento de la vuelta y los adaptadores de rango 32.
- De **Open-Neon** se toman cinco atenciones GQA locales con ventana de 256 y RoPE de base 10.000. Cuatro globales con proyección K=V antes de normalizar y rotar, y RoPE parcial en un cuarto de cada cabeza con base 1.000.000. Se emplean diez cabezas Q y cinco KV de dimensión 64. Cada una de las cinco mezclas tiene un experto GeGLU compartido de ancho 768 y activa dos de ocho expertos de ancho 512 por token, sin descarte.
- Para la **adaptación** se reimplementan los bloques necesarios para texto. La atención usa la escala de SDPA `1/√64`, el balance se normaliza por asignación y AttnRes combina una sola vez los tres incrementos de estado con un factor tres para conservar la suma residual inicial. Se omiten el predictor multitoken y las entradas multimodales. La comprobación de paridad con Open-Neon iguala explícitamente las escalas. El modelo admite secuencias de hasta 1.000 posiciones con relleno a la derecha.
- El modelo tiene **118.845.152 parámetros físicos**. Las cinco capas MoE suman 46.720.000 de ellos, repartidos entre expertos enrutados (39.321.600), compartidos (7.372.800) y enrutadores (25.600). Las matrices efectivas por token suman 75.643.904 con una vuelta sin condicionamiento, 76.381.184 con una vuelta condicionada y 155.540.480 con cuatro. La media del entrenamiento es 86.883.812. El recuento efectivo puede superar el físico porque vuelve a cobrar matrices reutilizadas.

La fase mixta empieza en el paso 2.700, después de alcanzar el 60 % del presupuesto. Desde ese momento se sortea una profundidad de uno a cuatro con semilla 1.101. En los lotes de más de una vuelta, 16 filas mantienen una sola y 112 usan la profundidad sorteada. Las filas por profundidad son 397.376, 33.264, 32.592 y 36.736.

Los microlotes tienen hasta 32 filas a una vuelta y 28 en las demás. Se usa autocast BF16, recorte global de gradiente a 1, término de balance de 0,01 y Muon con tasa máxima 0,016, momento 0,95 y decaimiento 0,01 para las matrices 2D internas salvo el enrutador. AdamW usa betas 0,9 y 0,95 y tasas máximas 0,006 para el embedding, 0,002 para la salida, 0,0015 para los expertos enrutados y 0,001 para el resto. El decaimiento es 0,1 salvo en este último grupo, donde es cero. El factor de tasa sube linealmente hasta el 3 % del cómputo planificado, se mantiene hasta el 70 % y baja con una raíz cuadrada hasta el 5 % de la tasa máxima.

## Reproducción

Ejecutar desde la raíz de este repositorio con Python 3.12. La ejecución de referencia usa una H200, la imagen `pytorch/pytorch:2.16.0-cuda13.2-cudnn9-devel` y las [versiones fijadas](requirements.txt). Los módulos `configuration_dory2.py` y `modeling_dory2.py` se conservan sin cambios respecto al [commit de la PR 54](https://github.com/EduardGilM/parametro-golfo/tree/030e80d67ec2c34c9904a6ce9bd9b25157d3a4c6/dory2). El [resumen](s101/resumen.json) conserva la huella SHA-256 de los cinco archivos empleados en el entrenamiento.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r parametrominigolfo/requirements.txt
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests -v
python -m unittest discover -s parametrominigolfo -t . -v
python -m parametrominigolfo.train --plan
python -m parametrominigolfo.audit_flops parametrominigolfo/s101
python evals/bpb_heldout/tools/bpb_ponderado.py parametrominigolfo/s101/results_ck_100.json
```

Para comprobar atención, MoE y AttnRes en FP32, descargar [la versión de referencia de Open-Neon](https://github.com/kyegomez/Open-Neon/tree/4631a278d2552a20a7275a13d1ab6d18dc3c01d4) en `../Open-Neon` y ejecutar el siguiente comando. Es una dependencia opcional de esta prueba.

```bash
PYTHONPATH=../Open-Neon python -m parametrominigolfo.check_open_neon
```

El entrenador descarga el primer fichero de [rubenfb23/parametro-golfo-train](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285) si no existe `datos/train-00000-of-00004.parquet`. Verifica su SHA-256 `1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766` y la forma de 500.000 filas de 1.001 tokens. Cada objetivo desplaza la entrada un token.

```bash
R=resultados/replica-doryneon
python -m parametrominigolfo.train --semilla 101 --compile --salida "$R/s101" --eval-dir "$R/eval_bpb"
python evals/bpb_heldout/tools/evaluar_ejecucion.py "$R/s101" --salida "$R/eval_bpb" \
  --model-args-extra dtype=bfloat16,trust_remote_code=True --batch-size 16 --log-samples
python -m parametrominigolfo.audit_flops "$R/s101" --csv "$R/pasos.csv" > "$R/auditoria_flops.json"
python -m parametrominigolfo.verify "$R/s101" "$R/eval_bpb" > "$R/verificacion.json"
python -m parametrominigolfo.compare "$R"
```

Para una prueba de entrenamiento separada se puede añadir `--pasos 10`. Si existe `resume.pt`, el mismo comando recupera los pesos y ambos optimizadores después de verificar la firma del entrenamiento. El evaluador consolida los cinco cortes y repite cualquier evaluación pendiente. Solo se debe habilitar `trust_remote_code` para el código revisado en los checkpoints propios.

### Consultar un checkpoint local

Cada ZIP contiene un modelo causal en formato de Transformers con pesos en Safetensors, tokenizador, configuración y módulos Python. Por ejemplo, para descargar el último corte desde la raíz del proyecto y verificarlo antes de usarlo, elegir una carpeta nueva.

```bash
(
  set -eu
  mkdir -p resultados/descarga-doryneon
  cd resultados/descarga-doryneon
  URL=https://github.com/EduardGilM/parametro-golfo/releases/download/doryneon-minigolfo-s101
  curl -fLO "$URL/SHA256SUMS"
  curl -fLO "$URL/ck_100.zip"
  grep '  ck_100.zip$' SHA256SUMS | sha256sum --check
  unzip -n ck_100.zip -d ck_100
  cmp ck_100/modeling_doryneon.py ../../parametrominigolfo/modeling_doryneon.py
  cmp ck_100/modeling_dory2.py ../../dory2/modeling_dory2.py
  cmp ck_100/configuration_dory2.py ../../dory2/configuration_dory2.py
)
```

Revisar el código antes de habilitar `trust_remote_code`. Esta prueba en CPU carga el modelo y el tokenizador sin contactar con Hugging Face. El checkpoint final emplea cuatro vueltas de forma predeterminada. Se puede pasar `num_loops=1` al modelo para consultar los mismos pesos con menor profundidad.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ruta = "resultados/descarga-doryneon/ck_100"
tok = AutoTokenizer.from_pretrained(ruta, local_files_only=True)
modelo = AutoModelForCausalLM.from_pretrained(ruta, local_files_only=True, trust_remote_code=True).eval()
ids = [tok.eos_token_id] + tok.encode("La costa del golfo", add_special_tokens=False)
with torch.inference_mode():
    logits = modelo(torch.tensor([ids])).logits[0, -1]
    print([(tok.decode([int(i)]), float(p)) for p, i in zip(*logits.softmax(-1).topk(5))])
```

### Evaluación y controles

BPB v1.2 mide bits por byte en 600 documentos, 159 ES, 117 CA, 138 GL y 186 EU. Se usa `prefix_token_id=1` y el tokenizador oficial, sin limitar la muestra. **Menos es mejor**. El agregado es `0,40 ES + 0,20 CA + 0,20 GL + 0,20 EU`. Las diferencias se calculan antes de redondear. Dentro de cada lengua se dividen los bits totales por los bytes totales.

Para la comparación con la PR, guardar los cinco JSON y el ZIP final de la [release dory2-minigolfo-s101](https://github.com/EduardGilM/parametro-golfo/releases/tag/dory2-minigolfo-s101) en una carpeta separada.

```bash
D=resultados/revision-dory2
mkdir -p "$D"
URL=https://github.com/EduardGilM/parametro-golfo/releases/download/dory2-minigolfo-s101
for f in SHA256SUMS ck_100.zip results_ck_{010,025,050,075,100}.json
do
  curl -fL "$URL/$f" -o "$D/$f"
done
(cd "$D" && sha256sum --check --ignore-missing SHA256SUMS)
python -m parametrominigolfo.controls "$R/s101" "$D/ck_100.zip" "$R"
python -m parametrominigolfo.compare "$R" --dory "$D" --pares --json "$R/comparativa.json"
python -m parametrominigolfo.routing "$R/s101/ck_100" > "$R/rutas_finales.json"
```

El control de profundidad cambia únicamente las vueltas de inferencia del checkpoint final, manteniendo el condicionamiento activo. El otro control parte de los pesos y la configuración publicados de Dory 2.0 y utiliza los archivos Python revisados de la PR. El [script de controles](controls.py) reproduce ambas evaluaciones sin ejecutar código del ZIP. En la ejecución original se usó un directorio temporal de trabajo en la H200. Se evalúan los dos controles con el mismo lote de 16, precisión BF16 y examen que DoryNeon.

Para repetir el control adicional en FP32 y la medición de latencias hay que usar la carpeta del corte final original. El comando prepara dos copias con los mismos pesos y solo cambia `n_recurrent_loops`. El evaluador requiere una salida nueva para cada control.

```bash
NVIDIA_TF32_OVERRIDE=0 python -m parametrominigolfo.inference "$R/s101/ck_100" "$R/precision" --modo fp32
NVIDIA_TF32_OVERRIDE=0 python -m parametrominigolfo.inference "$R/s101/ck_100" "$R/precision" --modo tiempos
python - "$R/precision" <<'PY'
import sys
from pathlib import Path
from parametrominigolfo.compare import paired
from parametrominigolfo.verify import verify_evaluation

root = Path(sys.argv[1])
for name in ("eval_k1", "eval_bpb"):
    print(name, verify_evaluation(root / name, "ck_100", dtype="float32"))
print(paired(root / "eval_bpb/ck_100", root / "eval_k1/ck_100"))
PY
```

El [comparador](compare.py) valida los resultados y en el análisis pareado comprueba la identidad de cada documento, los bytes y la suma de log-verosimilitudes. Los intervalos del 95 % se obtienen mediante 10.000 remuestreos pareados por documento dentro de cada lengua con semilla 101. Describen la variación entre documentos a pesos fijos. Una sola semilla de entrenamiento no permite inferir la variación entre réplicas ni aislar el efecto del MoE frente al del optimizador o la atención. Las referencias de entrenamiento se comparan por cortes nominales, con convenciones de FLOPs distintas.

El [diagnóstico de rutas](routing.py) usa FP32 en CPU, sin gradientes, y solo las 16 primeras filas del corpus de entrenamiento. Cuenta asignaciones por capa y vuelta e informa del solapamiento entre rutas consecutivas. Con dos selecciones por token se esperan 32.000 asignaciones por visita. El número efectivo de expertos es la exponencial de la entropía de las frecuencias de asignación, con máximo ocho. También calcula la norma L2 del cambio de estado en cada vuelta dividida por la norma del estado anterior, concatenando todas las posiciones de la muestra. Las tres cifras de AttnRes son los coeficientes medios del softmax previo al factor tres. Ni el solapamiento ni estos pesos describen por sí solos la aportación causal de una vuelta al BPB.

### Procedencia

- Recurrencia y código base de la [PR 54](https://github.com/cervanteslabs/parametro-golfo/pull/54), inspirada en [Dory 2.0 de NVIDIA Nemotron-Labs](https://research.nvidia.com/labs/nemotron/dory2.0/).
- Gomez, Kye (2026). [Open-Neon, versión 0.2.0](https://github.com/kyegomez/Open-Neon/tree/4631a278d2552a20a7275a13d1ab6d18dc3c01d4). Referencia de diseño y contraste numérico de los módulos.
- Aceleración mediante [flash-linear-attention](https://github.com/fla-org/flash-linear-attention), licencia MIT. Solo se instala `fla-core`.
- El código del repositorio se distribuye bajo [Apache-2.0](../LICENSE). Se mantienen las [atribuciones de los datos](../README.md#licencia-y-contribuciones).
