# Brétema v10a

Entrenamos desde cero en las primeras 500.000 filas del parquet oficial, en orden, con 249.600 filas repetidas desde la primera y 1.000 predicciones por fila. [Recetas anteriores](HISTORICO.md).

```bash
args=(--semilla 101 --alpha 0.25 --variante a --salida resultados/bretema-v10a/s101)
BRETEMA_STOP=1874 torchrun --standalone --nproc_per_node=1 -m bretema.train "${args[@]}"
BRETEMA_STOP=4685 torchrun --standalone --nproc_per_node=1 -m bretema.train "${args[@]}"
torchrun --standalone --nproc_per_node=4 -m bretema.train "${args[@]}"
python -m unittest bretema.test_model bretema.test_transitions bretema.test_routes bretema.test_stages bretema.test_muon bretema.test_memory -v
```

El Transformer de 16 capas y ancho 512 conserva las dos tablas de parejas de v2.1. Añadimos parte del embedding anterior a la entrada y restamos una fracción aprendida de la proyección sobre el valor actual en cada cabeza. La recuperación de tokens combina una clave del token y otra de su predecesor con una escala aprendida. Conservamos la mezcla de generación, copia y continuación de sufijos.

Cada capa tiene una MLP compartida de 1.024 unidades y 32 expertos de 192. Para cada posición, el selector elige dos expertos. Durante el entrenamiento ajustamos el sesgo de selección con las cargas agregadas de las GPU de cada tramo y usamos una pérdida auxiliar con coeficiente 0,005. Al evaluar, el sesgo permanece fijo.

Cada capa presenta a estas redes dos diferencias hacia atrás sobre los estados normalizados. La primera compara la posición precedente con la actual. La segunda compara las dos posiciones precedentes entre sí. Dos coeficientes aprendidos por canal, acotados entre −0,5 y 0,5, ponderan estos términos. Las diferencias se anulan si cruzan EOS o faltan posiciones previas. Las conexiones entre capas simétricas también tienen una escala por canal.

El lote global es de 40 filas durante 18.740 pasos. Usamos Muon con tres iteraciones y AdamW, precisión mixta BF16 y una media móvil de los pesos. El exponente de ponderación de idiomas sube de 0 a 0,25 hasta el 60 % del entrenamiento. Normalizamos los factores (4/7)^α para castellano y 2^α para las otras lenguas por su media nominal. Entre el 60 y el 85 % del entrenamiento sube linealmente la masa nominal de Wiki del 20 al 45 %. Multiplicamos cada pérdida por la masa de su fuente dividida por la proporción original de esa fuente. El peso de cada fila es positivo y en evaluación solo se usan los tokens.


En el entrenamiento se omite cada pista de pareja con probabilidad 0,10. Siempre queda al menos una y al repetir la misma aparición se intercambian las dos máscaras. Aplicamos dropout de 0,03 en las ramas residuales y decaimiento de 0,03 en las tablas léxicas. La implementación agrupada de [Muon](https://github.com/KellerJordan/Muon) mantiene una norma y un momento por matriz.

## Memoria de transiciones

Además de la rama neuronal, el modelo ajusta cuatro tablas discretas en paralelo con el entrenamiento. Para cada token del lote se forman claves de 3, 5, 8 y 12 tokens terminadas en la posición actual. Se descartan claves incompletas o que incluyan EOS. Cada clave selecciona una de 2²⁵ celdas y una etiqueta de comprobación. Las colisiones pueden sustituir una transición por otra.

Tras cada paso de la primera vuelta se escribe el identificador de la continuación observada, su etiqueta y un indicador de coincidencia con el estado del lote anterior. En caso de escrituras múltiples en una celda se conserva la última del lote en orden de fila y posición. La rama neuronal recibe su propia pérdida. La memoria se actualiza sin gradiente y se incluye en el estado para reanudar el entrenamiento.

A partir de la fila 500.000 las tablas quedan congeladas, tanto al releer como durante la inferencia. Así evitamos que una transición se confirme solo porque se vuelve a leer la misma fila. El modelo selecciona la coincidencia más larga y pondera su propuesta según longitud, repetición y probabilidad neuronal del token propuesto. No consulta el corpus, los objetivos de evaluación ni otros documentos del lote. La atención del tronco sigue siendo causal dentro del bloque completo. La memoria puede favorecer la reproducción de continuaciones del entrenamiento y no debe usarse con datos confidenciales.

Para cada documento se acumula la diferencia de logaritmos de probabilidad que asignan la distribución con tabla y la distribución original a los tokens ya observados. Una sigmoide sobre la mitad de esa suma da el peso de la primera distribución al predecir el siguiente token. Se reinicia en EOS y al inicio de cada ventana. Ninguna de las dos ramas se actualiza durante la evaluación.

## Cómputo y reproducción

El [resumen](resumen_v10a_s101.json) registra 155.606.308 parámetros neuronales y 134.217.728 celdas de 32 bits (512 MiB) con un máximo de cuatro consultas por posición. Declaramos 289.824.036 elementos totales y 61.234.472 activos, contando dos expertos por capa. La estimación 6ND activo es de 2,7541 × 10¹⁷ FLOPs.

Declaramos el mayor de ambos cálculos, 2,7541 × 10¹⁷ FLOPs. El desglose de operaciones da 2,7248 × 10¹⁷. Incluye productos matriciales sin tablas de consulta, atención causal, recuperación, enrutamiento, los productos de Muon para todos los expertos, diferencias locales y cotas para las transiciones y la vista léxica.

Tras revisar el código de los pesos, evaluar en un entorno aislado sin red desde la raíz de la versión actual del proyecto con el tokenizador oficial, prefijo 1 y ventana de 1.000 tokens.

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/bretema-v10a/s101 --salida resultados/bretema-v10a/eval101 --batch-size 8 --model-args-extra trust_remote_code=True
```

Dividimos el lote en cuatro grupos fijos de diez filas. Reanudamos en los pasos 1.874 y 4.685 con los estados del modelo, optimizadores, media móvil y tablas. Las 13,41 horas GPU suman los tres tramos seleccionados y excluyen las otras variantes del cribado. El máximo registrado fue de 12,21 GiB por GPU.

## Selección y resultados

Las variantes a y b activan dos de 32 expertos de ancho 192. Las variantes c y d activan cuatro de 64 de ancho 96. En a y c se usan dos tablas de 65.521 y 65.519 entradas de ancho 32. En b y d se usan dos de 131.072 entradas de ancho 16. Las cuatro pasaron por los controles del 10 y del 25 %. Cada control mide 3.200 filas del entrenamiento desde el índice 151.000 o 376.000 respectivamente, sin actualizar pesos. Esas filas se entrenan en su turno.

En el segundo control, dividir los expertos empeoró el BPB entre 0,0084 y 0,0087 con la misma anchura activa. La diferencia entre los repartos de memoria fue mucho menor. Elegimos la variante a por el menor BPB interno. El cribado terminó antes de la primera repetición y por tanto no mide el efecto de alternar las pistas al repetir filas.

Resultados de la semilla 101 en el examen v1.2.

| Corte | Tokens | ES | CA | GL | EU | Ponderado |
|---|---:|:---:|:---:|:---:|:---:|:---:|
| ck_010 | — | 1,0963 | 1,2257 | 1,2801 | 1,4107 | 1,2219 |
| ck_025 | — | 1,0096 | 1,1236 | 1,1786 | 1,2982 | 1,1239 |
| ck_050 | — | 0,9717 | 1,0767 | 1,1336 | 1,2454 | 1,0798 |
| ck_075 | — | 0,9422 | 1,0396 | 1,0946 | 1,2002 | 1,0438 |
| **ck_100** | **749.600.000** | **0,9118** | **1,0005** | **1,0559** | **1,1552** | **1,0070** |
