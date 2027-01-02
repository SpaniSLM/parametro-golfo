# Afinidad léxica sobre UltraGolfo-v9

En Minigolfo, esta lectura baja el BPB ponderado de **0,927032059 a 0,925171512** sobre la misma red de [ikergarcia1996, #348](https://github.com/cervanteslabs/parametro-golfo/pull/348). Mejora en los cuatro idiomas. El único corte que cambia es `ck_100`. Los cinco archivos `model.safetensors` conservan exactamente los pesos publicados en [Iker/UltraGolfo-v9](https://huggingface.co/Iker/UltraGolfo-v9/tree/f003b871168cd37eb29661634ef011f84589d396).

Se puede [descargar el modelo](https://huggingface.co/FranJAndreo/ultragolfo-v9-afinidad-lexica) o reconstruirlo con el procedimiento de abajo. La [ficha de procedencia](NOTICE.md) identifica la arquitectura, los autores, las modificaciones y las licencias. El código de la base se encuentra en [este commit](https://github.com/ikergarcia1996/parametro-golfo/commit/a06bb93d63ec33ae65574a2a6de17adb14f2cbd1).

## Qué se ha medido

BPB del examen v1.2 con 600 documentos, ventana de 1.000, prefijo 1 y ponderación 40/20/20/20. Las cifras se muestran redondeadas. Los enlaces llevan a los JSON que puntúa el agregador.

| Corte | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|
| [ck_010](results_ck_010.json) | 1,069447909 | 1,207317673 | 1,258328815 | 1,367106268 | 1,194329715 |
| [ck_025](results_ck_025.json) | 0,945096381 | 1,042041098 | 1,100114271 | 1,194263247 | 1,045322276 |
| [ck_050](results_ck_050.json) | 0,891821721 | 0,976702930 | 1,032200201 | 1,117862889 | 0,982081892 |
| [ck_075](results_ck_075.json) | 0,865795256 | 0,942975734 | 0,997475052 | 1,078161992 | 0,950040658 |
| [ck_100](results_ck_100.json) | 0,845773780 | 0,917022158 | 0,970916969 | 1,046370873 | 0,925171512 |

Los cuatro primeros resultados proceden del [envío original a revisión fija](https://github.com/ikergarcia1996/parametro-golfo/tree/b68e94e66891470dcdfaa40b2048cff89ec3b7d7/leaderboard/envios/2026-S53/ultragolfo-v9/bpb). Esos cuatro directorios se conservan íntegros. El último resultado procede de una ejecución completa con lm-eval, FP32 y lote 1 sobre la lectura nueva. Los cinco JSON se han reducido mediante `preparar_envio.filtrar`. El comparador local de la red original dio 0,927033716, a menos de dos millonésimas de su resultado publicado.

| Lengua | #348 | Afinidad léxica | Δ en milésimas de BPB |
|---|---:|---:|---:|
| ES | 0,847594743 | 0,845773780 | −1,8210 |
| CA | 0,918639066 | 0,917022158 | −1,6169 |
| GL | 0,972581498 | 0,970916969 | −1,6645 |
| EU | 1,048750243 | 1,046370873 | −2,3794 |

## Lectura del corte final

1. **Cinco rutas.** Se recuperan una vez los candidatos de n-gramas y frases de la base. Se ejecuta la misma red congelada con 6, 10, 14, 19 y 26 expertos por token. La suma de los pesos del enrutador es 1,125 en las tres primeras rutas y 1,25 en las restantes. Cada ruta contribuye un quinto. Se promedian las probabilidades, los estados y las señales auxiliares antes de las dos compuertas. Estas se aplican una sola vez. La modificación de la base permite observar qué proporción de cada predicción proviene de la memoria.
2. **Calibración causal.** En cada posición se comparan los estados ocultos normalizados con los anteriores del documento. Los errores observados en esos prefijos modulan la confianza, el pico de la distribución y la contribución de la memoria. Para la predicción de la posición `t`, el error en `j` usa el símbolo `j+1` solo cuando `j<t`. Los dos núcleos anulan las posiciones actuales y futuras. Los factores de la corrección son 1,5, con escalas internas 0,05, 0,25 y 0,5 y regularización 5, 3 y 2.
3. **Evidencia léxica.** Se descuentan ln(256) unidades a los dos separadores, como en [#325](https://github.com/cervanteslabs/parametro-golfo/pull/325). Un par ausente del índice y del prefijo local recibe una penalización de hasta 0,4, atenuada si la frecuencia esperada es pequeña. Un trío presente recibe 0,15 por su sorpresa acotada. Las continuaciones del contexto de tres símbolos del índice original reciben 0,075. La asociación temática aporta 0,075 veces una señal obtenida de símbolos distintos al menos cuatro posiciones atrás. Se renormaliza en cada paso.
4. **Independencia.** Cada fila se evalúa por separado en una ventana de 1.000 posiciones. Las entradas cortas se rellenan por la derecha y el resultado se recorta. Las tablas de entrenamiento se mantienen fijas. No se actualizan pesos ni se arrastran historiales entre ventanas. Solo los logits determinan la predicción. Las etiquetas opcionales se usan para la pérdida.

[lectura.py](lectura.py) contiene las operaciones anteriores. [construir.py](construir.py) verifica la revisión y modifica puntos concretos del código de la base. El ensamblado falla si el texto de un punto de edición no aparece exactamente una vez. [base.json](base.json) contiene las huellas de los 35 ficheros originales.

## Cómo se eligió

Se usó la red del 50 % con 391.936 filas vistas. Los índices adicionales de selección solo ven las primeras 389.600. La comparación empleó paneles disjuntos posteriores del conjunto de entrenamiento en orden, separados de los usados para elegir la lectura de cinco rutas. Se probaron nueve combinaciones léxicas en 96 ventanas, tres en 384 y una en 1.280. La última mejoró los cuatro idiomas en confirmación. Frente a la versión que ya empleaba cinco rutas y calibración causal, el cambio ponderado fue de −1,7917 milésimas de BPB, con intervalo pareado del 95 % de −1,9137 a −1,6923.

Se fijó la regla `tema-ptv` antes de medirla en el examen. La lectura intermedia dio 0,926269329 en el corte final. Al añadir las señales léxicas mejoraron 519 de 600 documentos, 66 de 83 boletines y 453 de 517 artículos. El intervalo del 95 % para la reducción frente a esa lectura intermedia fue de 0,9772 a 1,2268 milésimas en 10.000 remuestreos pareados. Esta comparación incluye la penalización de separadores y las tablas, por lo que no aísla el efecto de cada una.

## Datos, parámetros y cómputo

El entrenamiento y la calibración neuronal son los de #348. Se heredan la semilla 101, las primeras 500.000 filas en orden y 285.856 filas repetidas desde el comienzo, incluidas las 2.048 de calibración. Son 785.856.000 objetivos. Los datos se fijan en la revisión [afaac338583a34e7437504a26f2bfb12f7424285](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285). La memoria de frases de la base recupera su prefijo desde el primer fichero oficial y comprueba su SHA-256. En una instalación sin caché hace falta red para esa primera lectura.

| Contabilidad del 100 % | Cantidad |
|---|---:|
| Parámetros aprendidos heredados | 1.994.857.022 |
| Matrices activas por token durante el entrenamiento | 51.074.248 |
| Elementos persistentes de la base | 3.156.362.183 |
| Elementos de soporte adicionales | 283.719.796 |
| Total que cuenta `verificar.py` | 3.440.081.979 |
| FLOPs de entrenamiento y calibración de #348 | 298.410.596.479.252.882 |
| Reserva del índice temático | 64.000.000.000 |
| FLOPs declarados | 298.410.660.479.252.882 |

Los pares se codifican con un bit por combinación. El histograma contiene ocho estratos de lengua y fuente. Las claves de tríos se guardan ordenadas y sin duplicados. Para el índice temático, [asociar.cpp](asociar.cpp) cuenta coocurrencias en ventanas de hasta 200 objetivos, separadas por documento. [tema_orden.py](tema_orden.py) condiciona los recuentos esperados por estrato y tres franjas de longitud, suaviza los logaritmos y cuantiza el triángulo simétrico. El límite de 192 FLOPs por par y 64 por símbolo y estrato de cálculo cabe en 64 GFLOPs. Las otras tablas se construyen con aritmética entera. Se cuentan los índices como elementos persistentes. Las cinco rutas añaden coste de inferencia. Las medidas de la H200 del envío corresponden exclusivamente a la red entrenada por ikergarcia1996.

## Reconstrucción

Desde la raíz del proyecto con el entorno de [AGENTS.md](../../AGENTS.md), Python 3.12 y un compilador C++17. Se usaron `lm_eval[hf]==0.4.13`, `transformers==4.57.6`, `datasets<4.5`, PyTorch, NumPy, PyArrow, Safetensors y Hugging Face Hub. El código de construcción no ejecuta el modelo remoto. Antes de ejecutar la comprobación de inferencia, revisa los módulos de la revisión indicada.

```bash
set -eu
D=experimentos/afinidad_lexica
R=resultados/afinidad-lexica
mkdir -p "$R"
python -m unittest discover -s "$D" -v
c++ -O3 -std=c++17 -pthread "$D/asociar.cpp" -o "$R/asociar"
export MAREA_ASSOC_BUILDER="$PWD/$R/asociar"
python "$D/indices.py" --cache "$R/cache" --rows 500000 --out "$R/soporte.safetensors"
python "$D/construir.py" --out "$R/pesos" --support "$R/soporte.safetensors" --link
```

La opción `--link` ahorra espacio cuando el destino y la caché están en el mismo volumen. Trata los pesos enlazados como inmutables. Se puede omitir para hacer una copia completa. [indices.json](indices.json) fija las formas, tipos y SHA-256 de los cuatro tensores. El identificador de cada modelo queda fijado antes de descargarlo.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python "$D/comprobar.py" --model "$R/pesos/ck_100" --device cuda --report "$R/causalidad.json"
```

La comprobación usa secuencias sintéticas. Cambia el futuro, acorta el prefijo, altera las etiquetas y añade otra fila al lote. Comprueba también el tamaño, la normalización, la pérdida, la huella del prefijo y el restablecimiento del modo determinista. La comparación local con la lectura medida produjo exactamente los mismos logits en cuatro entradas de control.

```bash
for corte in ck_010 ck_025 ck_050 ck_075 ck_100; do
  python -m lm_eval --model hf \
    --model_args "pretrained=$R/pesos/$corte,prefix_token_id=1,trust_remote_code=True" \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
    --batch_size 1 --output_path "$R/eval/$corte"
done
python evals/bpb_heldout/tools/bpb_ponderado.py "$R/eval"
```

El lote 1 permite evaluar el corte final con tablas grandes en CPU. Se recomienda fijar `CUBLAS_WORKSPACE_CONFIG` antes de iniciar Python. Los resultados pueden variar ligeramente según la GPU y las versiones de las bibliotecas.
