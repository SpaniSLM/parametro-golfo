# Brétema v8c

Entrenamos desde cero en las primeras 500.000 filas del parquet oficial, en orden, con cero filas repetidas y 1.000 predicciones por fila. [Recetas anteriores](HISTORICO.md).

```bash
args=(--doble-par --semilla 101 --alpha 0.25 --variante c --salida resultados/bretema-v8c/s101)
BRETEMA_STOP=2500 torchrun --standalone --nproc_per_node=1 -m bretema.train "${args[@]}"
BRETEMA_STOP=6250 torchrun --standalone --nproc_per_node=2 -m bretema.train "${args[@]}"
torchrun --standalone --nproc_per_node=4 -m bretema.train "${args[@]}"
python -m unittest bretema.test_model bretema.test_transitions bretema.test_routes bretema.test_stages -v
```

El Transformer de 16 capas y ancho 640 conserva las dos tablas de parejas de v2.1. Añadimos parte del embedding anterior a la entrada y restamos una fracción aprendida de la proyección sobre el valor actual en cada cabeza. La recuperación de tokens combina una clave del token y otra de su predecesor con una escala aprendida. Conservamos la mezcla de generación, copia y continuación de sufijos.

Cada capa tiene una MLP compartida de 1.024 unidades y doce expertos de 384. Para cada posición, el selector elige dos expertos. Durante el entrenamiento ajustamos el sesgo de selección con las cargas agregadas de las GPU de cada tramo y usamos una pérdida auxiliar con coeficiente 0,005. Al evaluar, el sesgo permanece fijo.

Cada capa presenta a estas redes dos diferencias hacia atrás sobre los estados normalizados. La primera compara la posición precedente con la actual. La segunda compara las dos posiciones precedentes entre sí. Dos coeficientes aprendidos por canal, acotados entre −0,5 y 0,5, ponderan estos términos. Las diferencias se anulan si cruzan EOS o faltan posiciones previas. Las conexiones entre capas simétricas también tienen una escala por canal.

El lote global es de 20 filas durante 25.000 pasos. Usamos Muon con tres iteraciones y AdamW, precisión mixta BF16 y una media móvil de los pesos. El exponente de ponderación de idiomas sube de 0 a 0,25 hasta el 60 % del entrenamiento. Normalizamos los factores (4/7)^α para castellano y 2^α para las otras lenguas por su media nominal. Entre el 60 y el 85 % del entrenamiento sube linealmente la masa nominal de Wiki del 20 al 45 %. Multiplicamos cada pérdida por la masa de su fuente dividida por la proporción original de esa fuente. El peso de cada fila es positivo y en evaluación solo se usan los tokens.


## Memoria de transiciones

Además de la rama neuronal, el modelo ajusta cuatro tablas discretas en paralelo con el entrenamiento. Para cada token del lote se forman claves de 3, 5, 8 y 12 tokens terminadas en la posición actual. Se descartan claves incompletas o que incluyan EOS. Cada clave selecciona una de 2²⁵ celdas y una etiqueta de comprobación. Las colisiones pueden sustituir una transición por otra.

Tras cada paso se escribe el identificador de la continuación observada, su etiqueta y un indicador de coincidencia con el estado del lote anterior. En caso de escrituras múltiples en una celda se conserva la última del lote en orden de fila y posición. La rama neuronal recibe su propia pérdida. La memoria se actualiza sin gradiente y se incluye en el estado para reanudar el entrenamiento.

En inferencia las tablas se mantienen fijas. El modelo selecciona la coincidencia más larga y pondera su propuesta según longitud, repetición y probabilidad neuronal del token propuesto. No consulta el corpus, los objetivos de evaluación ni otros documentos del lote. La atención del tronco sigue siendo causal dentro del bloque completo. La memoria puede favorecer la reproducción de continuaciones del entrenamiento y no debe usarse con datos confidenciales.

## Cómputo y reproducción

El [resumen](resumen_v8c_s101.json) registra 169.157.796 parámetros neuronales y 134.217.728 celdas de 32 bits (512 MiB) con un máximo de cuatro consultas por posición. Declaramos 303.375.524 elementos totales y 90.514.600 activos, contando dos expertos por capa. La estimación 6ND activo es de 2,7154 × 10¹⁷ FLOPs.

Para el envío usamos la estimación mayor de 2,9378 × 10¹⁷. Incluye los productos matriciales sin tablas de consulta, atención causal, recuperación, el enrutamiento, los productos de Muon en todos los expertos, las diferencias locales y una cota adicional de 512 operaciones enteras por token para las transiciones. No es una medición de instrucciones de hardware.

Tras revisar el código de los pesos, evaluar en un entorno aislado sin red desde la raíz de la versión actual del proyecto con el tokenizador oficial, prefijo 1 y ventana de 1.000 tokens.

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/bretema-v8c/s101 --salida resultados/bretema-v8c/eval101 --batch-size 8 --model-args-extra trust_remote_code=True
```

Dividimos el lote en cuatro grupos fijos de cinco filas y acumulamos gradientes cuando hay menos de cuatro GPU. Reanudamos en los pasos 2.500 y 6.250 con los estados del modelo, optimizadores, media móvil y tablas. Las 18,76 horas GPU suman los tres tramos de esta ejecución, sin incluir las otras variantes del cribado. El máximo registrado fue de 9,16 GiB por GPU.

La variante a elevó la tasa del selector y la d la de Muon. La variante b usó ocho expertos de 512 unidades y una rama compartida de 768. La c aumentó el número de expertos y redujo su anchura. Seleccionamos b y c al 10 % y c al 25 % con un control interno en las siguientes 3.200 filas del entrenamiento tras un margen de 1.000, sin actualizar el modelo durante el control. Esas filas se entrenan en su turno. Solo la variante c pasó al examen completo.

Resultados de una semilla en el examen v1.2.

| Corte | Tokens | ES | CA | GL | EU | Ponderado |
|---|---:|:---:|:---:|:---:|:---:|:---:|
| ck_010 | — | 1,1170 | 1,2487 | 1,3067 | 1,4436 | 1,2466 |
| ck_025 | — | 1,0344 | 1,1562 | 1,2114 | 1,3387 | 1,1550 |
| ck_050 | — | 0,9962 | 1,1054 | 1,1611 | 1,2785 | 1,1075 |
| ck_075 | — | 0,9630 | 1,0659 | 1,1244 | 1,2317 | 1,0696 |
| **ck_100** | **500.000.000** | **0,9245** | **1,0204** | **1,0742** | **1,1774** | **1,0242** |
