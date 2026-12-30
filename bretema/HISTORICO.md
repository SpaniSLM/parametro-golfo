# Brétema

Brétema aprende a elegir entre generar un token, recuperar uno ya leído y continuar un sufijo repetido. Las tres ramas se entrenan juntas por máxima verosimilitud. La salida de inferencia contiene logaritmos de probabilidades normalizadas.

## Arquitectura

El Transformer tiene 12 capas de ancho 768, 12 cabezas, RoPE, normalización RMS de consultas y claves, MLP de 2.048 unidades con ReLU al cuadrado y conexiones entre capas simétricas. Las tablas de entrada y salida son independientes. En la entrada, tres tablas hash de 48 dimensiones codifican grupos de dos, tres y cuatro tokens. Cada grupo tiene una puerta aprendida.

Para predecir la posición t+1, la rama de continuación considera las posiciones j ≤ t del documento actual. Si los últimos k tokens hasta t coinciden con los k que preceden a j, el token j recibe un peso de 1, 8, 64 o 512 según la coincidencia más larga, hasta cuatro tokens. Se normalizan los pesos entre todas las posiciones. Sin coincidencias, la puerta de esta rama se anula. Los grupos léxicos y las continuaciones se reinician en EOS. La atención del Transformer sigue siendo causal dentro del bloque completo.

La interfaz espera bloques sin relleno o con relleno a la derecha para la puntuación de prefijos. No implementa generación incremental con caché ni enmascarado de relleno a la izquierda.

## Entrenamiento

Usa el entorno del proyecto con PyTorch 2.14.1 y Transformers 4.57.6. Ejecuta desde la raíz con el primer parquet de la revisión oficial en la caché de Hugging Face o con acceso a la descarga oficial. El entrenador comprueba su SHA-256.

```bash
python -m unittest bretema.test_model -v
torchrun --standalone --nproc_per_node=4 -m bretema.train --salida resultados/bretema/s101
```

Para una prueba de integración añade `--pasos 40` y elige una salida separada. Repite el comando original para reanudar desde el último estado guardado. Cada 500 pasos y en cada corte se guarda un estado con modelo, media móvil y optimizadores. Los cinco cortes para evaluación usan la media móvil de pesos.

Los 12.500 lotes de 40 filas recorren las 500.000 filas en orden una sola vez. Cada GPU procesa diez filas de cada lote. El optimizador Muon actúa en las matrices de los bloques y AdamW en el resto. La pérdida de cada fila se pondera por (cuota de evaluación / cuota de entrenamiento) elevada a un exponente que crece linealmente desde cero hasta 0,5 durante el primer 60 % del recorrido. La normalización usa las cuotas globales. Con `--alpha 0` se desactiva esta ponderación. El idioma solo interviene en la pérdida de entrenamiento.

## Presupuesto

Para 95.371.953 parámetros y 500 millones de predicciones, 6ND da 286.115.859.000.000.000 FLOPs. El recuento matricial alternativo suma 284.007.235.742.400.000 FLOPs.

| Componente | FLOPs estimados |
|---|---:|
| Proyecciones y parámetros distintos de las tablas de consulta | 236.570.643.000.000.000 |
| Atención causal triangular y recuperación cuadrada | 27.867.648.000.000.000 |
| Productos de las cuatro iteraciones de Muon | 19.568.944.742.400.000 |

Son estimaciones algorítmicas. El desglose excluye índices, comparaciones de sufijos, operaciones elemento a elemento y detalles de ejecución de los kernels.

## Evaluación

Revisa el código exportado y ejecuta el comando dentro de un entorno aislado sin red. Usa una carpeta nueva para cada ejecución.

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/bretema/s101 \
  --salida resultados/bretema/eval101 --batch-size 8 --model-args-extra trust_remote_code=True
```

Los cinco cortes se puntúan con el tokenizador oficial, prefijo 1 y ventana de 1.000. La prueba corta queda excluida. Para estimar la variación entre semillas se necesitan ejecuciones independientes.

## Brétema v2.1

Esta variante cambia la memoria léxica de entrada. Para la pareja formada por el token anterior `a` y el actual `b` calculamos dos índices.

```text
u = (65599 b + a) mod 65521
v = (32771 a + b) mod 65519
```

Cada índice recupera un vector de 48 componentes en su propia tabla. Aplicamos una puerta a cada vector, concatenamos ambos y proyectamos las 96 componentes al ancho del modelo. La aportación se anula al comienzo del bloque y para cualquier pareja que incluya EOS. La salida conserva la recuperación de continuaciones de hasta cuatro tokens.

En el vocabulario de 16.384 tokens dos parejas distintas pueden compartir una fila, pero nunca las dos. La prueba `test_indices` recorre las posibles diferencias entre tokens actuales. Para cada diferencia, el primer residuo restringe las diferencias posibles entre tokens anteriores y el segundo descarta las que quedan. Este resultado concierne a los índices. Los vectores siguen compartiendo parámetros y su proyección puede perder información.

### Reproducción

```bash
torchrun --standalone --nproc_per_node=4 -m bretema.train --doble-par --semilla 101 --salida resultados/bretema-v21/s101
```

Sin `--doble-par` se usa la receta inicial. Entrenamos desde cero. Para la misma semilla, los 91.326.897 parámetros compartidos fuera del módulo léxico tienen idénticos valores iniciales en ambas versiones. Se mantienen 12.500 pasos de 40 filas. El número de parámetros de las tablas, las puertas y la proyección cambia junto con la forma de representar las parejas.

| Magnitud | Brétema v2.1 |
|---|---:|
| Parámetros | 97.692.081 |
| FLOPs 6ND | 293.076.243.000.000.000 |
| Proyecciones y parámetros distintos de las tablas de consulta | 236.457.747.000.000.000 |
| Atención y recuperación | 27.867.648.000.000.000 |
| Muon | 19.568.944.742.400.000 |
| Total matricial alternativo | 283.894.339.742.400.000 |

En el entorno aislado, evalúa cada corte con el siguiente comando. Sustituye el valor de `corte` por `ck_010`, `ck_025`, `ck_050`, `ck_075` o `ck_100`. Usa un destino vacío por corte.

```bash
corte=ck_100
lm_eval --model hf --model_args "pretrained=resultados/bretema-v21/s101/$corte,prefix_token_id=1,max_length=1000,trust_remote_code=True" \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size 8 --output_path "resultados/bretema-v21/eval101/$corte"
python evals/bpb_heldout/tools/bpb_ponderado.py "resultados/bretema-v21/eval101/$corte"
```
