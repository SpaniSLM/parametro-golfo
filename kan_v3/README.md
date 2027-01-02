# SplineKAN v3 para Minigolfo

Experimento de una semilla (101) derivado de kan_v2. La selección usa solo la pérdida de entrenamiento del prefijo. El piloto ejecuta 551 pasos desde cero para cada configuración, con el calendario largo y sin guardar modelos. El bootstrap omite los ficheros del examen y el servidor termina tras el piloto. La comparación usa los pasos 451–550 y añade el 551 al ancla para igualar el cómputo acumulado con una diferencia del 0,0021 % o menor. Se exige una ventaja de 0,01 nats por token en ambas comparaciones. La tasa de tokens se calcula en los últimos dos bloques completos de 50 pasos, excluyendo compilación. El trabajo definitivo reinicia modelo, optimizador y semilla.

## Arquitectura

Doce bloques independientes de ancho 704 y once cabezas de 64. Cada FFN proyecta a 2528 canales, evalúa una curva cuadrática C¹ distinta por canal y proyecta su resultado al residual. Hay 30 336 curvas con 273 024 coeficientes. Con R(z) = max(z,0), la función es

    z [a + b R(z) + c R(-z)] + Σ [d_j R(z-j)² + e_j R(-z-j)²]
    j ∈ {0.6, 1.5, 3.0}

Solo b se inicia a uno, el resto a cero. Los dos nudos nuevos cubren la escala de las capas profundas observada en v2. Las curvas se miden en 81 puntos de −4 a 4, una rejilla más amplia que en v2. Las intervenciones congeladas se miden en las ocho primeras filas de entrenamiento. La sensibilidad a una intervención no estima la mejora que habría frente a otra arquitectura reentrenada.

Antes de QKV se suma al estado normalizado una convolución causal por canal con pesos aprendidos para los dos pasos anteriores y peso actual fijo de uno. Se conservan RoPE, RMSNorm, normalización QK, ganancia por cabeza, mezcla con los valores del primer bloque e inyección de la entrada inicial. La entrada y la salida tienen matrices independientes. Se añaden dos tablas de bigramas y una de trigramas con 131 072 filas de 96 componentes cada una, mediante una proyección conjunta. Los índices admiten colisiones. El relleno izquierdo usa EOS.

Dos cabezas de copia de 64 componentes comparan consultas con claves que incluyen el estado anterior salvo en EOS. La escala de cada cabeza y el reparto entre cabezas se aprenden. Una puerta sigmoide mezcla la copia y el vocabulario. Solo pueden copiarse posiciones hasta la actual en el mismo segmento EOS. El resto del modelo conserva el contexto causal de toda la fila. En entrenamiento se marginaliza solo el objetivo. La inferencia devuelve logaritmos de probabilidades.

## Optimización y presupuesto

La proyección QKV sigue fusionada en el avance. El optimizador separa Q, K y V antes de las cinco iteraciones Newton–Schulz de v2. Normaliza las filas con una media móvil de la energía (β = 0,95), restaura la norma de cada matriz y aplica decaimiento de 0,05 donde peso y actualización tienen el mismo signo. AdamW actualiza el resto, incluidas todas las filas de las tablas. Calentamiento de 75 pasos, descenso lineal en el último 60 % hasta el 1,5 % del pico. No se promedian checkpoints.

La auditoría suma dos operaciones por producto y suma, cobra el cuadrado completo para QK y AV y triplica el avance. Incluye 56 operaciones por spline, seis por componente para la convolución y seis para las mezclas residuales, además del margen de v2 para normas y rotaciones. Incluye proyecciones léxicas, índices, ambas cabezas de copia, puerta y reparto. Cada iteración del optimizador cuesta 4r²s + 2r³ por matriz con r ≤ s. Se añaden 104 operaciones escalares por elemento de estas matrices, 32 por parámetro AdamW, ocho por parámetro para recorte y diez millones por paso para gastos auxiliares. La actividad por token cuenta una fila de entrada y tres filas léxicas, y la salida completa. Los cortes son los últimos lotes completos dentro de cada fracción del límite. El piloto, la evaluación y los diagnósticos son ejecuciones separadas del entrenamiento oficial.

## Reproducción

Desde la raíz, con el entorno CPU de la carpeta hermana y el cliente de huggingface_hub 2.8.0 de v1. Cada lanzamiento requiere una salida nueva y utiliza un H200 de pago. Mantener el cliente conectado. Para recuperar una transferencia usar collect en lugar de launch. Las carpetas .private contienen claves temporales y se excluyen de la copia.

```sh
V=../parametro-golfo/.venv/bin/python
H=resultados/kan_minigolfo/hub
mkdir -p resultados/kan_v3
bash kan_v3/check.sh
PYTHONPATH=$H "$V" kan_v3/client.py launch pilot
"$V" -m kan_v3.select_recipe
# Comprobar que PEAK coincide con la selección antes de congelar.
sha256sum kan_v3/*.py kan_v3/requirements.txt > resultados/kan_v3/frozen.sha256
PYTHONPATH=$H "$V" kan_v3/client.py launch
bash kan_v3/finish.sh
```

El servidor verifica el primer parquet fijado en get_data.py. Para el diagnóstico local se requiere el mismo fichero en datos/ o ../parametro-golfo/datos/. La comparación usa los JSON del baseline y de los tres experimentos. Todas las diferencias del CSV restan la referencia indicada al modelo nuevo.
