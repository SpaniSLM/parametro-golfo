# Brétema v5

Entrenamos desde cero en las primeras 500.000 filas del parquet oficial, en orden, con 1.000 predicciones por fila. [Recetas anteriores](HISTORICO.md).

```bash
torchrun --standalone --nproc_per_node=4 -m bretema.train --doble-par --semilla 101 --alpha 0.25 --salida resultados/bretema-v5/s101
python -m unittest bretema.test_model bretema.test_transitions -v
```

El Transformer de 12 capas y ancho 768 conserva las dos tablas de parejas de v2.1. Añadimos parte del embedding anterior a la entrada y restamos una fracción aprendida de la proyección sobre el valor actual en cada cabeza. La recuperación de tokens combina una clave del token y otra de su predecesor con una escala aprendida. Conservamos la mezcla de generación, copia y continuación de sufijos.

El lote global es de 20 filas durante 25.000 pasos. Usamos Muon con tres iteraciones y AdamW, precisión mixta BF16 y una media móvil de los pesos. El exponente de ponderación de idiomas sube de 0 a 0,25 hasta el 60 % del entrenamiento. Normalizamos los factores (4/7)^α para castellano y 2^α para las otras lenguas por su media nominal. Entre el 60 y el 85 % del entrenamiento sube linealmente la masa nominal de Wiki del 20 al 45 %. Multiplicamos cada pérdida por la masa de su fuente dividida por la proporción original de esa fuente. El peso de cada fila es positivo y en evaluación solo se usan los tokens.


## Memoria de transiciones

Además de la rama neuronal de v2.3, el modelo ajusta cuatro tablas discretas en paralelo con el entrenamiento. Para cada token del lote se forman claves de 3, 5, 8 y 12 tokens terminadas en la posición actual. Se descartan claves incompletas o que incluyan EOS. Cada clave selecciona una de 2²⁵ celdas y una etiqueta de comprobación. Las colisiones pueden sustituir una transición por otra.

Tras cada paso se escribe el identificador de la continuación observada, su etiqueta y un indicador de coincidencia con el estado del lote anterior. En caso de escrituras múltiples en una celda se conserva la última del lote en orden de fila y posición. La rama neuronal recibe su propia pérdida. La memoria se actualiza sin gradiente y se incluye en el estado para reanudar el entrenamiento.

En inferencia las tablas se mantienen fijas. El modelo selecciona la coincidencia más larga y pondera su propuesta según longitud, repetición y probabilidad neuronal del token propuesto. No consulta el corpus, los objetivos de evaluación ni otros documentos del lote. La atención del tronco sigue siendo causal dentro del bloque completo. La memoria puede favorecer la reproducción de continuaciones del entrenamiento y no debe usarse con datos confidenciales.

## Cómputo y reproducción

El [resumen](resumen_v5_s101.json) registra 97.743.874 parámetros neuronales y 134.217.728 celdas de 32 bits (512 MiB) con un máximo de cuatro consultas por posición. Declaramos 231.961.602 elementos totales y 97.743.878 activos, contando la rama neuronal completa. La estimación 6ND activo es de 2,9323 × 10¹⁷ FLOPs.

Para el envío usamos la estimación mayor de 2,9383 × 10¹⁷. Incluye los productos matriciales sin tablas de consulta, atención causal, recuperación, los productos de Muon y una cota adicional de 512 operaciones enteras por token para las transiciones. No es una medición de instrucciones de hardware.

Tras revisar el código de los pesos, evaluar en un entorno aislado sin red desde la raíz de la versión actual del proyecto con el tokenizador oficial, prefijo 1 y ventana de 1.000 tokens.

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/bretema-v5/s101 --salida resultados/bretema-v5/eval101 --batch-size 8 --model-args-extra trust_remote_code=True
```

Resultados de una semilla en el examen v1.2.

| Corte | Tokens | ES | CA | GL | EU | Ponderado |
|---|---:|:---:|:---:|:---:|:---:|:---:|
| ck_010 | — | 1,1245 | 1,2597 | 1,3135 | 1,4520 | 1,2549 |
| ck_025 | — | 1,0459 | 1,1715 | 1,2243 | 1,3504 | 1,1676 |
| ck_050 | — | 1,0076 | 1,1189 | 1,1735 | 1,2891 | 1,1193 |
| ck_075 | — | 0,9744 | 1,0800 | 1,1379 | 1,2441 | 1,0822 |
| **ck_100** | **500.000.000** | **0,9385** | **1,0375** | **1,0900** | **1,1927** | **1,0394** |
