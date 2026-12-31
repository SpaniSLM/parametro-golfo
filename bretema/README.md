# Brétema v9c

Entrenamos desde cero en las primeras 500.000 filas del parquet oficial, en orden, durante tres vueltas con 1.000.000 de filas repetidas y 1.000 predicciones por fila. [Recetas anteriores](HISTORICO.md).

```bash
args=(--doble-par --semilla 101 --alpha 0.25 --variante c --salida resultados/bretema-v9c/s101)
BRETEMA_STOP=3750 torchrun --standalone --nproc_per_node=1 -m bretema.train "${args[@]}"
BRETEMA_STOP=9375 torchrun --standalone --nproc_per_node=2 -m bretema.train "${args[@]}"
torchrun --standalone --nproc_per_node=4 -m bretema.train "${args[@]}"
python -m unittest bretema.test_model bretema.test_transitions bretema.test_routes bretema.test_stages -v
```

El Transformer de 12 capas y ancho 384 conserva las dos tablas de parejas de v2.1. Añadimos parte del embedding anterior a la entrada y restamos una fracción aprendida de la proyección sobre el valor actual en cada cabeza. La recuperación de tokens combina una clave del token y otra de su predecesor con una escala aprendida. Conservamos la mezcla de generación, copia y continuación de sufijos.

Cada capa tiene una MLP compartida de 512 unidades y veinticuatro expertos de 192. Para cada posición, el selector elige dos expertos. Durante el entrenamiento ajustamos el sesgo de selección con las cargas agregadas de las GPU de cada tramo y usamos una pérdida auxiliar con coeficiente 0,005. Al evaluar, el sesgo permanece fijo.

Cada capa presenta a estas redes dos diferencias hacia atrás sobre los estados normalizados. La primera compara la posición precedente con la actual. La segunda compara las dos posiciones precedentes entre sí. Dos coeficientes aprendidos por canal, acotados entre −0,5 y 0,5, ponderan estos términos. Las diferencias se anulan si cruzan EOS o faltan posiciones previas. Las conexiones entre capas simétricas también tienen una escala por canal.

El lote global es de 40 filas durante 37.500 pasos. Usamos Muon con tres iteraciones y AdamW, precisión mixta BF16 y una media móvil de los pesos. El exponente de ponderación de idiomas sube de 0 a 0,25 hasta el 60 % del entrenamiento. Normalizamos los factores (4/7)^α para castellano y 2^α para las otras lenguas por su media nominal. Entre el 60 y el 85 % del entrenamiento sube linealmente la masa nominal de Wiki del 20 al 45 %. Multiplicamos cada pérdida por la masa de su fuente dividida por la proporción original de esa fuente. El peso de cada fila es positivo y en evaluación solo se usan los tokens.


## Memoria de transiciones

Además de la rama neuronal, el modelo ajusta cuatro tablas discretas en paralelo con el entrenamiento. Para cada token del lote se forman claves de 3, 5, 8 y 12 tokens terminadas en la posición actual. Se descartan claves incompletas o que incluyan EOS. Cada clave selecciona una de 2²⁵ celdas y una etiqueta de comprobación. Las colisiones pueden sustituir una transición por otra.

Tras cada paso de la primera vuelta se escribe el identificador de la continuación observada, su etiqueta y un indicador de coincidencia con el estado del lote anterior. En caso de escrituras múltiples en una celda se conserva la última del lote en orden de fila y posición. La rama neuronal recibe su propia pérdida. La memoria se actualiza sin gradiente y se incluye en el estado para reanudar el entrenamiento.

A partir de la fila 500.000 las tablas quedan congeladas, tanto al releer como durante la inferencia. Así evitamos que una transición se confirme solo porque se vuelve a leer la misma fila. El modelo selecciona la coincidencia más larga y pondera su propuesta según longitud, repetición y probabilidad neuronal del token propuesto. No consulta el corpus, los objetivos de evaluación ni otros documentos del lote. La atención del tronco sigue siendo causal dentro del bloque completo. La memoria puede favorecer la reproducción de continuaciones del entrenamiento y no debe usarse con datos confidenciales.

Para cada documento se acumula la diferencia de logaritmos de probabilidad que asignan la distribución con tabla y la distribución original a los tokens ya observados. Una sigmoide sobre la mitad de esa suma da el peso de la primera distribución al predecir el siguiente token. Se reinicia en EOS y al inicio de cada ventana. Ninguna de las dos ramas se actualiza durante la evaluación.

## Cómputo y reproducción

El [resumen](resumen_v9c_s101.json) registra 71.263.324 parámetros neuronales y 134.217.728 celdas de 32 bits (512 MiB) con un máximo de cuatro consultas por posición. Declaramos 205.481.052 elementos totales y 32.334.944 activos, contando dos expertos por capa. La estimación 6ND activo es de 2,9101 × 10¹⁷ FLOPs.

Declaramos el mayor de ambos cálculos, 2,9101 × 10¹⁷ FLOPs. El desglose de operaciones da 2,5061 × 10¹⁷. Incluye productos matriciales sin tablas de consulta, atención causal, recuperación, enrutamiento, los productos de Muon para todos los expertos, diferencias locales y cotas para las transiciones y la vista léxica.

Tras revisar el código de los pesos, evaluar en un entorno aislado sin red desde la raíz de la versión actual del proyecto con el tokenizador oficial, prefijo 1 y ventana de 1.000 tokens.

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/bretema-v9c/s101 --salida resultados/bretema-v9c/eval101 --batch-size 8 --model-args-extra trust_remote_code=True
```

Dividimos el lote en cuatro grupos fijos de diez filas y acumulamos gradientes cuando hay menos de cuatro GPU. Reanudamos en los pasos 3.750 y 9.375 con los estados del modelo, optimizadores, media móvil y tablas. Las 19,50 horas GPU suman los tres tramos seleccionados y excluyen las otras variantes del cribado. El máximo registrado fue de 7,44 GiB por GPU.

Las variantes a y b planificaban dos vueltas con 16 expertos. Las variantes c y d planificaban tres con 24 expertos. En b y d alternamos las pistas de parejas que ocultamos. En cada pareja elegimos una variante al 10 % y comparamos a y c al 25 %. El control mide 3.200 filas del entrenamiento desde los índices 151.000 y 376.000 respectivamente, sin actualizar pesos. Estas filas se entrenan en su turno. Solo la variante c pasó al examen completo. El cribado terminó antes de la primera repetición, por lo que no aísla el efecto de volver a leer filas.

Resultados de una semilla en el examen v1.2.

| Corte | Tokens | ES | CA | GL | EU | Ponderado |
|---|---:|:---:|:---:|:---:|:---:|:---:|
| ck_010 | — | 1,0507 | 1,1727 | 1,2289 | 1,3556 | 1,1717 |
| ck_025 | — | 0,9966 | 1,1094 | 1,1682 | 1,2819 | 1,1106 |
| ck_050 | — | 0,9740 | 1,0777 | 1,1365 | 1,2423 | 1,0809 |
| ck_075 | — | 0,9485 | 1,0485 | 1,1062 | 1,2106 | 1,0525 |
| **ck_100** | **1.500.000.000** | **0,9169** | **1,0083** | **1,0628** | **1,1628** | **1,0135** |
