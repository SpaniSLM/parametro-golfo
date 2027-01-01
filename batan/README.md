# Batán-98M

*Batán Transformer · [@fj-blanco](https://github.com/fj-blanco)*

> Predecir el siguiente golpe es fácil. Comprender qué lo produce exige contexto.

En el [capítulo XX de la primera parte del Quijote](https://cvc.cervantes.es/literatura/clasicos/quijote/edicion/parte1/cap20/cap20_04.htm), el estruendo que inquieta a don Quijote y Sancho durante la noche resulta venir de seis mazos de batán. De ahí el nombre de **Six-Hammer Attention** para las seis cabezas de transición del modelo, tres en la capa 4 y tres en la 8.

Batán comparte una estimación del siguiente token entre la salida y seis cabezas de atención. La salida corrige las probabilidades locales a partir del contexto completo. Las seis cabezas recuperan el error de predicción de transiciones anteriores. La pregunta experimental es cuánto ahorra esta referencia y cuánto cuesta equivocarse cuando la continuación queda fuera de su lista.

## Qué cambia

Se conserva el GPT de Minigolfo con 12 capas, ancho 768, 12 cabezas, MLP de 3.072, GELU, RoPE, Pre-LayerNorm y embeddings compartidos. El modelo añade una compuerta de 768 coeficientes.

1. **Estadística del prefijo.** Con los lotes ya entrenados, se estima el unigrama de los objetivos \(u\) con pseudoconteo 0,5. Para cada token \(x\) se guardan las 32 continuaciones más frecuentes con al menos dos apariciones. Los empates se resuelven por identificador. Se asigna a cada una masa \(m_{xy}=(c_{xy}-1)/(c_x+8)\) y al resto cero. Queda una fracción \(r_x=1-\sum_y m_{xy}\) para el unigrama. Así, \(\pi_x(y)=r_x u_y + m_{xy}\) tiene soporte completo. Para antecedentes 0 y 1 se usa solo el unigrama.
2. **Salida.** Al logit compartido \(h^T E_y\) se añade \(\log u_y + 2\sigma(h^T w)\log(1+m_{xy}/(r_xu_y))\), salvo una constante común. Con la compuerta inicial \(w=0\), el softmax es proporcional a \(\pi_x(y)\exp(h^T E_y)\). Una sola normalización conserva el vocabulario completo.
3. **Atención.** Tres cabezas en cada una de las capas 4 y 8 asocian la clave anterior a la transición ya observada. Para \(z_y=\operatorname{LayerNorm}(E_y)\) proyectan el valor \(z_y-\mathbb E_{v\sim\pi_x}z_v\). Es el gradiente en el origen de la logprobabilidad de una distribución proporcional a \(\pi_x(y)\exp(a^Tz_y)\) respecto a \(a\). Se reutilizan las proyecciones y una operación SDPA causal por capa. La primera posición y las adyacentes a un token especial anulan esa entrada. La atención convencional sigue viendo el bloque completo.
4. **Optimización.** Se usa una variante de Muon para las matrices del cuerpo. Cinco iteraciones de Newton–Schulz actúan sobre grupos de 192 canales, de forma que las proyecciones de las cabezas especiales se actualizan por separado. AdamW actualiza el embedding y los vectores. La tasa de referencia se repite en dos pasos de 64 filas. Sus máximos son 0,00096 para AdamW y 0,0024 antes del ajuste RMS por matriz. Se aplica calentamiento del 2 %, coseno hasta el 10 % del máximo y recorte global de norma a 1.

La tabla parte de un unigrama uniforme. Se refresca tras 1, 2, 4, …, 256 pasos y después cada 256. El centroide se recalcula con el embedding actual una vez por paso, sin propagar gradiente a través de su media. Se guarda la tabla instalada y la inferencia la mantiene fija. El último corte usa estadísticas de las primeras 491.520 filas. El histograma de entrenamiento ocupa 1 GiB de RAM. Al reanudar, el siguiente refresco reconstruye el histograma con el prefijo que corresponda.

## Reproducir

Desde la raíz, en el [entorno del proyecto](../AGENTS.md), con una GPU NVIDIA compatible con BF16 y las dependencias de entrenamiento PyArrow, NumPy y safetensors.

```bash
python -m unittest -v batan.test_batan
python -m batan.train --semilla 101 --microbatch 16
```

Para reanudar, repetir el comando. El microbatch debe dividir 64. El conjunto de entrenamiento y su orden se comprueban con SHA-256. Se procesan 499.968 filas del primer fichero de la revisión `afaac338583a34e7437504a26f2bfb12f7424285`. El estado local de reanudación, los cinco cortes Hugging Face y el resumen se guardan bajo `resultados/batan/minigolfo/batan-98m-s101/`. Los cortes corresponden a los pasos 781, 1.953, 3.906, 5.859 y 7.812.

Tras revisar [el módulo de inferencia](modeling_innovation.py), usar la [evaluación común](../evals/bpb_heldout/README.md). El módulo implementa log-verosimilitud de ventanas completas sin caché KV. El envoltorio emplea GPTNeoXConfig para la compatibilidad con Hugging Face y el modelo comparte directamente la tabla de embedding con la salida.

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py \
  resultados/batan/minigolfo/batan-98m-s101 \
  --salida resultados/eval-batan-98m-s101 --batch-size 2 --device cuda \
  --model-args-extra dtype=float32,trust_remote_code=True
```

Para atribuir efectos, repetir el entrenamiento con el mismo lote y optimizador, cambiando solo `--receta`. Cada control usa un directorio diferente. El examen se reserva para las ejecuciones definitivas.

| Receta | Salida | Cabezas de transición |
|---|---|---|
| dense | GPT | Ninguna |
| unigram | Unigrama | Ninguna |
| prior | Referencia condicional | Ninguna |
| shift | Referencia condicional | Valores sin centrar |
| memory | GPT | Valores centrados |
| full (predeterminada) | Referencia condicional | Valores centrados |

## Presupuesto por ejecución completa

| Concepto | Valor |
|---|---:|
| Parámetros entrenables y activos | 97.639.680 |
| Elementos adicionales en seis buffers estadísticos | 1.622.016 |
| Total de elementos en safetensors, incluidos índices | 99.261.696 |
| Bytes de la referencia persistente | 8.585.216 |
| Objetivos | 499.968.000 |
| FLOPs de entrenamiento según 6ND | 292.900.293.181.440.000 |
| Productos matriciales adicionales del optimizador | 2.707.118.893.301.760 |
| Cota para los productos de centroides | 6.487.648.763.904 |
| Subtotal | 295.613.899.723.505.664 |

El [verificador](../leaderboard/verificar.py) suma todos los elementos de safetensors. El cálculo 6ND usa los parámetros entrenables. Las tablas se consultan por índice. El centroide es derivado y no se serializa. En cada iteración del optimizador, un bloque de \(t\times b\) requiere \(4t^2b+2t^3\) FLOPs en productos. Para los centroides se acotan 33 términos por token de vocabulario y por canal en cada paso. Se mantienen los cinco cortes y se cuenta el mismo número de proyecciones densas que en la base.

El subtotal es una aproximación. Se desglosa aparte en el resumen la estimación del término de atención causal común (27.646.230.528.000.000 FLOPs fuera de 6ND). Tampoco incluye el coste físico de conteos, selección de continuaciones, operaciones elementales, tráfico de memoria, escritura o evaluación. La comparación de tiempo requiere medir el equipo de destino.

## Procedencia

El modelo y el formato de entrenamiento adaptan [baseline/model.py](../baseline/model.py) y [baseline/train.py](../baseline/train.py) de Parámetro golfo bajo [Apache-2.0](../LICENSE). Se incluye el GPT en el módulo de inferencia para cargar cada corte de forma autónoma. La implementación añade la referencia condicional, las cabezas de transición y el optimizador por grupos.

Referencias de diseño sobre [sesgos de frecuencia](https://arxiv.org/abs/2212.09686), [modelos log-lineales con conocimiento previo](https://arxiv.org/abs/1607.02467), [desplazamiento de claves y valores](https://arxiv.org/abs/2411.19574) y [Muon](https://arxiv.org/abs/2502.16982).
