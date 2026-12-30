# Brétema v2.3

Entrenamos desde cero en las primeras 500.000 filas del parquet oficial, en orden, con 1.000 predicciones por fila. [Recetas anteriores](HISTORICO.md).

```bash
torchrun --standalone --nproc_per_node=4 -m bretema.train --doble-par --semilla 101 --alpha 0.25 --salida resultados/bretema-v23/s101
python -m unittest bretema.test_model -v
```

El Transformer de 12 capas y ancho 768 conserva las dos tablas de parejas de v2.1. Añadimos parte del embedding anterior a la entrada y restamos una fracción aprendida de la proyección sobre el valor actual en cada cabeza. La recuperación de tokens combina una clave del token y otra de su predecesor con una escala aprendida. Conservamos la mezcla de generación, copia y continuación de sufijos.

El lote global es de 20 filas durante 25.000 pasos. Usamos Muon con tres iteraciones y AdamW, precisión mixta BF16 y una media móvil de los pesos. El exponente de ponderación de idiomas sube de 0 a 0,25 hasta el 60 % del entrenamiento. Normalizamos los factores (4/7)^α para castellano y 2^α para las otras lenguas por su media nominal. Entre el 60 y el 85 % del entrenamiento sube linealmente la masa nominal de Wiki del 20 al 45 %. Multiplicamos cada pérdida por la masa de su fuente dividida por la proporción original de esa fuente. El peso de cada fila es positivo y en evaluación solo se usan los tokens.

El [resumen](resumen_v23_s101.json) incluye el desglose de cómputo. La estimación 6ND es de 2,9323 × 10¹⁷ FLOPs. La suma alternativa de productos de matrices sin tablas de consulta, atención causal, recuperación y Muon da 2,9383 × 10¹⁷. Son dos estimaciones del mismo entrenamiento. La función `audit` comprueba ambas.

Tras revisar el código de los pesos, evaluar en un entorno aislado sin red desde la raíz de la versión actual del proyecto con el tokenizador oficial, prefijo 1 y ventana de 1.000 tokens.

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/bretema-v23/s101 --salida resultados/bretema-v23/eval101 --batch-size 8 --model-args-extra trust_remote_code=True
```

Resultados de una semilla en el examen v1.2.

| Corte | Tokens | ES | CA | GL | EU | Ponderado |
|---|---:|:---:|:---:|:---:|:---:|:---:|
| ck_010 | — | 1,1296 | 1,2648 | 1,3195 | 1,4620 | 1,2611 |
| ck_025 | — | 1,0488 | 1,1745 | 1,2289 | 1,3580 | 1,1718 |
| ck_050 | — | 1,0093 | 1,1220 | 1,1768 | 1,2955 | 1,1226 |
| ck_075 | — | 0,9752 | 1,0808 | 1,1391 | 1,2485 | 1,0838 |
| **ck_100** | **500.000.000** | **0,9391** | **1,0377** | **1,0900** | **1,1951** | **1,0402** |
