# Mega-Fusion NS5

Una única arquitectura para Minigolfo. Conserva el tronco de [moe128g-ns5-memoria de Neorichi](https://github.com/cervanteslabs/parametro-golfo/pull/255) y la memoria de frases de [Baciyelmo v2 de fj-blanco](https://github.com/cervanteslabs/parametro-golfo/pull/265). Entrena una compuerta causal que estima cuándo y con qué orden conviene usar un conteo. La decisión depende del contexto, de la memoria disponible y de lo bien que esa memoria ha predicho las piezas ya leídas. La [revisión de arquitecturas](DECISION.md) explica qué se conserva de cada trabajo.

## Arquitectura

- **Tronco congelado.** W7 Alberti v4 con 18 capas de ancho 512, GQA 6/2, 128 expertos por capa y seis activos. Conserva los pesos NS-5, los bloques Spline-KAN7, MorphEmbed, MoS-Morph, la memoria léxica y la copia del contexto.
- **Conteos.** Las tablas de órdenes 3 a 7 y la compuerta original de 4.744 parámetros proceden de [#246](https://github.com/cervanteslabs/parametro-golfo/pull/246) a través de #255. El denominador incluye los sucesores observados una sola vez. Su masa vuelve al modelo neuronal.
- **MoME.** Para el token presente, un lector selecciona dos de cuatro vectores de ocho componentes y suma un vector compartido. La tabla tiene 16.384 filas. Se leen 24 valores por token. Es una adaptación de [#227](https://github.com/cervanteslabs/parametro-golfo/pull/227) a la compuerta.
- **DPCNet.** Dos cabezas DeltaProduct de rango dos y un bloque AxisWrite resumen la secuencia de aciertos y errores. La convolución y el estado recurrente se reinician en cada `<eos>`. Se adaptan [#88](https://github.com/cervanteslabs/parametro-golfo/pull/88) y [#100](https://github.com/cervanteslabs/parametro-golfo/pull/100).
- **Stable LatentMoE++.** Dos subespacios intercalados de rango ocho, cada uno con cuatro expertos y dos activos, usan doble RMSNorm, ganancia radial acotada y activaciones KAN. Esta adaptación de [#236](https://github.com/cervanteslabs/parametro-golfo/pull/236) actúa sobre los 32 canales de la compuerta. Se conserva el reparto uniforme del tronco. Tapered cambiaría el número de expertos por capa y MoRE cambiaría qué pesos comparten.
- **Predicción.** La compuerta recibe 41 valores por posición. Usa entropía, confianza, posición, presencia y frecuencia de los conteos, mezcla del tronco y evidencia del token que acaba de entrar. Produce cinco factores entre ¼ y 4, inicialmente iguales a 1. No tiene acceso a la etiqueta siguiente.

### Combinación causal y cierre

Se adaptan el posterior y la interpolación de [Baciyelmo](https://github.com/cervanteslabs/parametro-golfo/pull/253). Una sola pasada neuronal alimenta seis escalas fijas de confianza en la memoria (0, 1, 2, 4, 8, 16) y la corrección aprendida. La escala 1 conserva probabilidad inicial 0,50. Cada una de las otras cinco escalas fijas recibe 0,08 y la corrección aprendida recibe 0,10. Se normaliza cada distribución antes de actualizar la probabilidad posterior.

En la posición `t` se usa el token ya visible `x[t]` para puntuar la predicción de `t-1`. La evidencia se acumula en FP64 dentro de la ventana y se reinicia en `<eos>`. No se guarda estado entre llamadas, documentos o filas de un lote. En evaluación cada fila se procesa por separado y se rellena internamente hasta 1.000 posiciones para fijar las formas de los productos matriciales. El resultado solo contiene las posiciones solicitadas.

En `ck_100` se combinan los parámetros neuronales con pesos 0,80 para `ck_100` y 0,20 para `ck_075`. Los 714.224.790 parámetros se identifican por nombre. Los buffers, las tablas y la compuerta de conteos provienen del corte final. La nueva compuerta se ajusta después. Cada corte anterior utiliza exclusivamente su propio estado.

### Memoria de frases

Se conservan los cuatro tensores enteros de [Baciyelmo v2, revisión fijada](https://huggingface.co/fj-blanco/baciyelmo-v2/tree/65001e7060dc4255c281f3dfadb1f6f6592c1c2c) y se adapta su [algoritmo de inferencia](https://github.com/cervanteslabs/parametro-golfo/pull/264). El primer archivo de pesos de cada corte de #265 coincide por SHA-256 con el de #255. El segundo contiene solo el índice, el diccionario y las reglas léxicas.

1. Se penalizan por 1/256 pares incompatibles con las fusiones BPE en contextos seguros. Las continuaciones y los finales de palabra observados reciben un factor de 1,65. Se normaliza la distribución.
2. Se busca la coincidencia más larga entre sufijos de 4, 5, 7, 11 y 19 tokens. Se admite una sola aparición. Si hay más de 128 se omite la consulta. Las firmas de 50 bits admiten colisiones. La búsqueda divide el índice sin signo en dos tramos ordenados con signo y agrupa las continuaciones repetidas antes de sumar su masa.
3. Un filtro causal estima si el texto sigue la misma frase. Su probabilidad inicial depende de la longitud y la frecuencia de la coincidencia. El filtro conserva el 94 % del estado anterior y usa solo transiciones ya observadas. Una mezcla bayesiana con probabilidades iniciales iguales combina la distribución léxica y la filtrada. El estado se reinicia al cambiar de ventana o documento.

El índice contiene el prefijo completo de cada corte. La extracción y el ajuste de la nueva compuerta usan solo el tronco y los conteos de #255. El índice de frases interviene después, en la inferencia. Las dos últimas instantáneas comparten el mismo índice de 500.000 filas.

## Datos y coste

Se descargan los pesos `safetensors` y la configuración JSON de la [revisión fijada de NS5](https://huggingface.co/neorichi/minigolfo-moe128g-ns5-memoria-s101/tree/d4a569d746a5d0ca694b0e073b584227821d7e72), junto con el segundo archivo de cada corte de #265. El cargador local valida sus SHA-256, los del tokenizador y el primer fichero del [corpus oficial](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285). Los límites siguientes son intervalos de filas con el extremo derecho excluido.

| Corte | Filas para conteos | Filas de calibración | Filas distintas vistas |
|---|---:|---:|---:|
| 10 % | [0, 62.400) | [76.230, 76.480) | 76.480 |
| 25 % | [0, 187.200) | [190.932, 191.232) | 191.232 |
| 50 % | [0, 374.400) | [382.164, 382.464) | 382.464 |
| 75 % | [0, 499.200) | [499.600, 500.000) | 500.000 |
| 100 % | [0, 499.200) | [499.200, 500.000) | 500.000 |

Se heredan 767.042 filas de #255 y se vuelven a leer 2.050 para extraer características de la red congelada. Son 500.000 filas distintas y 269.092 lecturas repetidas. La calibración hace cuatro pasadas en orden sobre las características guardadas. Si se incluyen estas 8.200 filas de trabajo, el total es de 777.292.000 posiciones. Se usa AdamW con semilla 101, lote 16, tasa inicial 0,003, descenso coseno al 10 %, decaimiento 0,02 y recorte de norma a 0,5. El examen se usa solo para evaluar.

| Componente | FLOPs presupuestados |
|---|---:|
| #255, red y memoria originales, redondeo hacia arriba | 299.412.000.000.000.000 |
| Extracción de características, 2.050.000 × 250.000.000 | 512.500.000.000.000 |
| Ajuste, 8.200.000 × 2.000.000 | 16.400.000.000.000 |
| Interpolación final | 2.142.674.370 |
| **Total presupuestado** | **299.940.902.142.674.370** |

Es una estimación conservadora de entrenamiento frente al límite de 300.000.000.000.000.000 FLOPs. La extracción reserva atención densa, el relleno máximo de 63 posiciones por experto y margen para el resto del cálculo. El ajuste incluye propagación hacia atrás y AdamW. El script de auditoría comprueba los cinco cortes y los importes antes del ajuste.

El modelo tiene 714.894.187 parámetros neuronales, de los que 664.653 corresponden a la nueva compuerta. Se estiman 65.177.347 activos por token con la convención de #255. Los dos archivos de `ck_100` suman 1.850.979.456 elementos. Incluyen 600.084.378 elementos de los conteos, 535.401.760 de la memoria de frases y 599.131 de otros buffers persistentes. El índice final añade 4,05 GB de almacenamiento y consultas en inferencia. Su construcción y verificación se hacen con enteros en CPU.

## Reproducción desde la raíz del repositorio

Los comandos siguientes usan Python 3.12 o 3.13 y un entorno con PyTorch. Los pesos públicos completos y los cuatro índices distintos ocupan unos 35 GB. Las cinco exportaciones requieren 25 GB adicionales si se admiten enlaces duros en el mismo sistema de archivos. En otro caso se copian también los índices.

```bash
python -m pip install 'lm_eval[hf]==0.4.13' 'transformers==4.57.6' 'datasets==4.4.2' torch
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests
python experimentos/mega-fusion/test_megafusion.py
python experimentos/mega-fusion/flops_audit_megafusion.py
```

El ajuste conserva un único resultado por corte. Las características se guardan por bloques para reanudar una extracción interrumpida. El código rechaza reutilizar otra receta, un ajuste de otro corte o un directorio ya evaluado.

```bash
set -e
for corte in ck_010 ck_025 ck_050 ck_075 ck_100
do
  python experimentos/mega-fusion/train_megafusion.py --cut "$corte" --device cuda
  python experimentos/mega-fusion/evaluate.py --checkpoint "resultados/mega-fusion/$corte" --device cuda
done
python experimentos/mega-fusion/verify_run.py --out resultados/mega-fusion --check-weights
```

`evaluate.py` ejecuta `lm_eval` en FP32, lote 1, con `prefix_token_id=1` y las tareas oficiales. Guarda los resultados y las muestras en `resultados/mega-fusion/eval/`. El agregado usa el validador del repositorio y exige los 600 documentos, los cuatro idiomas y la versión 1.2. Una ejecución con `--limit` queda excluida.

Si ya se dispone de `fit.json` y `confidence.safetensors`, se pueden reconstruir los pesos sin repetir la calibración. El directorio del checkpoint debe estar libre.

```bash
python experimentos/mega-fusion/train_megafusion.py --cut ck_100 \
  --restore resultados/mega-fusion/fit/ck_100
```

Las dos auditorías opcionales reconstruyen las tablas con enteros a partir del primer fichero. La primera compara los 25 tensores de n-gramas de un corte. La segunda verifica los cuatro tensores de frases de los cinco cortes, los límites y las huellas de los prefijos. Requieren varios GB de RAM y espacio temporal.

```bash
python experimentos/mega-fusion/ngram_memory.py --cut ck_100
python experimentos/mega-fusion/audit_phrases.py --report resultados/mega-fusion/frases_verificadas.json
```

## Una sesión de Kaggle con dos T4

`kaggle_job.py` empaqueta el código local en un script privado. El conjunto de datos privado indicado debe contener `tokenizer/tokenizer.json` y los ficheros originales de `bpb_heldout/data/`. El código de las tareas se incluye desde este repositorio. No se ejecutan scripts del conjunto de datos adjunto. La CLI de Kaggle se autentica fuera del paquete.

```bash
python experimentos/mega-fusion/kaggle_job.py --pack resultados/mega-fusion/kaggle \
  --owner "$KAGGLE_USERNAME" --dataset "$KAGGLE_USERNAME/megafusion-code-eval"
kaggle kernels push -p resultados/mega-fusion/kaggle --accelerator NvidiaTeslaT4 --timeout 21600
```

Se verifica que Kaggle asigne exactamente dos T4. Cada GPU procesa un corte de la misma arquitectura. El trabajo devuelve los ajustes, las métricas, las muestras y los registros. Los pesos completos son temporales y se pueden reconstruir con `--restore`. Hay que comprobar `complete` en `run.json` y validar los cinco resultados después de descargarlos. Una ejecución privada no reserva una posición en la clasificación.

Las atribuciones se conservan en [NOTICE](NOTICE), [NOTICE-ns5](NOTICE-ns5), [NOTICE-moe128-memoria](NOTICE-moe128-memoria) y [NOTICE-baciyelmo-v2](NOTICE-baciyelmo-v2).
