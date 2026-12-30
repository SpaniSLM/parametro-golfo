# Brétema v7

Entrenamos desde cero en las primeras 500.000 filas del parquet oficial, en orden, con cero filas repetidas y 1.000 predicciones por fila. [Recetas anteriores](HISTORICO.md).

```bash
torchrun --standalone --nproc_per_node=4 -m bretema.train --doble-par --semilla 101 --alpha 0.25 --salida resultados/bretema-v7/s101
python -m unittest bretema.test_model bretema.test_transitions bretema.test_routes -v
```

El Transformer de 16 capas y ancho 640 conserva las dos tablas de parejas de v2.1. Añadimos parte del embedding anterior a la entrada y restamos una fracción aprendida de la proyección sobre el valor actual en cada cabeza. La recuperación de tokens combina una clave del token y otra de su predecesor con una escala aprendida. Conservamos la mezcla de generación, copia y continuación de sufijos.

Cada capa tiene una MLP compartida de 896 unidades y ocho expertos de 448. Para cada posición, el selector elige dos expertos. Durante el entrenamiento ajustamos el sesgo de selección con las cargas agregadas de las cuatro GPU y usamos una pérdida auxiliar con coeficiente 0,005. Al evaluar, el sesgo permanece fijo.

Cada capa presenta a estas redes dos diferencias hacia atrás sobre los estados normalizados. La primera compara la posición precedente con la actual. La segunda compara las dos posiciones precedentes entre sí. Dos coeficientes aprendidos por canal, acotados entre −0,5 y 0,5, ponderan estos términos. Las diferencias se anulan si cruzan EOS o faltan posiciones previas. Las conexiones entre capas simétricas también tienen una escala por canal.

El lote global es de 20 filas durante 25.000 pasos. Usamos Muon con tres iteraciones y AdamW, precisión mixta BF16 y una media móvil de los pesos. El exponente de ponderación de idiomas sube de 0 a 0,25 hasta el 60 % del entrenamiento. Normalizamos los factores (4/7)^α para castellano y 2^α para las otras lenguas por su media nominal. Entre el 60 y el 85 % del entrenamiento sube linealmente la masa nominal de Wiki del 20 al 45 %. Multiplicamos cada pérdida por la masa de su fuente dividida por la proporción original de esa fuente. El peso de cada fila es positivo y en evaluación solo se usan los tokens.


## Memoria de transiciones

Además de la rama neuronal, el modelo ajusta cuatro tablas discretas en paralelo con el entrenamiento. Para cada token del lote se forman claves de 3, 5, 8 y 12 tokens terminadas en la posición actual. Se descartan claves incompletas o que incluyan EOS. Cada clave selecciona una de 2²⁵ celdas y una etiqueta de comprobación. Las colisiones pueden sustituir una transición por otra.

Tras cada paso se escribe el identificador de la continuación observada, su etiqueta y un indicador de coincidencia con el estado del lote anterior. En caso de escrituras múltiples en una celda se conserva la última del lote en orden de fila y posición. La rama neuronal recibe su propia pérdida. La memoria se actualiza sin gradiente y se incluye en el estado para reanudar el entrenamiento.

En inferencia las tablas se mantienen fijas. El modelo selecciona la coincidencia más larga y pondera su propuesta según longitud, repetición y probabilidad neuronal del token propuesto. No consulta el corpus, los objetivos de evaluación ni otros documentos del lote. La atención del tronco sigue siendo causal dentro del bloque completo. La memoria puede favorecer la reproducción de continuaciones del entrenamiento y no debe usarse con datos confidenciales.

## Cómputo y reproducción

El [resumen](resumen_v7_s101.json) registra 145.523.876 parámetros neuronales y 134.217.728 celdas de 32 bits (512 MiB) con un máximo de cuatro consultas por posición. Declaramos 279.741.604 elementos totales y 90.473.640 activos, contando dos expertos por capa. La estimación 6ND activo es de 2,7142 × 10¹⁷ FLOPs.

Para el envío usamos la estimación mayor de 2,9178 × 10¹⁷. Incluye los productos matriciales sin tablas de consulta, atención causal, recuperación, el enrutamiento, los productos de Muon en todos los expertos, las diferencias locales y una cota adicional de 512 operaciones enteras por token para las transiciones. No es una medición de instrucciones de hardware.

Tras revisar el código de los pesos, evaluar en un entorno aislado sin red desde la raíz de la versión actual del proyecto con el tokenizador oficial, prefijo 1 y ventana de 1.000 tokens.

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/bretema-v7/s101 --salida resultados/bretema-v7/eval101 --batch-size 8 --model-args-extra trust_remote_code=True
```

Reanudamos con los mismos estados después de los controles del 10 y del 25 %. El resumen original refleja los 8,17 GiB del último tramo. En el envío se usa el máximo de los tres tramos registrado en log.jsonl, 8,17 GiB por GPU. Para repetir las pausas, define BRETEMA_STOP=2500 en la primera ejecución y BRETEMA_STOP=6250 en la segunda. En la tercera se omite la variable. Se usa siempre el mismo directorio de salida.

Resultados de una semilla en el examen v1.2.

| Corte | Tokens | ES | CA | GL | EU | Ponderado |
|---|---:|:---:|:---:|:---:|:---:|:---:|
| ck_010 | — | 1,1199 | 1,2519 | 1,3089 | 1,4444 | 1,2490 |
| ck_025 | — | 1,0363 | 1,1595 | 1,2149 | 1,3400 | 1,1574 |
| ck_050 | — | 0,9977 | 1,1079 | 1,1625 | 1,2792 | 1,1090 |
| ck_075 | — | 0,9645 | 1,0685 | 1,1254 | 1,2329 | 1,0711 |
| **ck_100** | **500.000.000** | **0,9265** | **1,0233** | **1,0761** | **1,1786** | **1,0262** |
