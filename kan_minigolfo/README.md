# SplineKAN para Minigolfo

Receta congelada en 52b3f45 sobre 9426559. Semilla 101, contexto 1000 y lote de 64 filas consecutivas. Se comprueba el SHA-256 del primer parquet de rubenfb23/parametro-golfo-train en afaac338583a34e7437504a26f2bfb12f7424285. La evaluación se inicia tras el último paso y no interviene en la selección del modelo.

## Arquitectura

Cada bloque suma atención causal SDPA y una red de dos proyecciones sin sesgo. Entre las proyecciones, cada canal j aprende la función

    f_j(x) = x [a_j + b_j max(x,0) + c_j max(-x,0)]
    y_i = Σ_j W_ij f_j(x_j)

Es una spline cuadrática C¹ con nudo fijo en cero. Las aristas que salen de un mismo canal comparten la forma, cada una con su propia escala W_ij. Los tres coeficientes por canal arrancan en (0,1,0), equivalente a ReLU². Toda la rama pasa por las 33.792 funciones. El cálculo en FP32 evita acumular los términos de la base en BF16. La factorización permite aplicar la base una sola vez por canal y usar GEMM para combinar las salidas. Las curvas de control de cada corte usan 81 puntos equidistantes de −2 a 2 y un canal de ejemplo por capa. El RMSE usa todos los canales, con pesos uniformes sobre la cuadrícula.

12 capas de ancho 704, 11 cabezas de 64, expansión a 2816, RMSNorm sin parámetros salvo en la salida, RoPE, normalización QK, ganancia por cabeza y tabla léxica compartida con la salida. Proyecciones de salida de atención y FFN inicializadas a cero. Muon aplica cinco iteraciones por matriz, con QKV conjunta y lotes de matrices por tipo. AdamW actualiza tabla, coeficientes, ganancias y norma final. El código de train.py fija las tasas, el recorte y la caída lineal del tramo final.

## Contabilidad

Ejecutar `python -m kan_minigolfo.audit`. Una multiplicación y suma cuesta dos FLOPs. Para cada token se cuentan las cuatro proyecciones de atención, dos de FFN y la proyección a vocabulario. La consulta de tabla es indexación, se reserva margen para la acumulación de gradientes. QK y AV se cobran como cuadrados completos aun con máscara triangular. Se asignan 16 operaciones por puntuación para máscara, escalado y softmax, 16 por logit para entropía cruzada, 12 por componente para cada norma de entrada y salida, 64 por componente de cada bloque para las cuatro normas, rotaciones, ganancia y sumas residuales. Cada spline recibe 12 operaciones para dos máximos, una negación, tres productos, dos sumas y margen. El total anterior se multiplica por tres para incluir retropropagación.

Para una matriz de lados r ≤ s cada iteración de Muon cuesta 4r²s + 2r³ por los tres productos. Se añaden 24 operaciones por elemento para momento, normalización y actualización y ocho por iteración para el polinomio. Se reservan 32 por parámetro de AdamW, ocho por parámetro para recorte y diez millones por paso para escalares, registros y preparación de constantes. Es una cota contable de operaciones matemáticas, independiente de precisión y de las instrucciones internas de cada kernel. El examen, la serialización y el diagnóstico de curvas quedan fuera del entrenamiento. Cada corte usa el último lote completo que cabe en su fracción del límite.

## Reproducción desde la raíz

Con las dependencias de requirements.txt y PyTorch CPU para las pruebas locales, crear primero resultados/kan_minigolfo. Las pruebas del repositorio también requieren Pillow.

```sh
mkdir -p resultados/kan_minigolfo
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests -v
python -m unittest kan_minigolfo.test_kan -v
python -m kan_minigolfo.audit
```

En una GPU con el primer parquet en datos/ se puede ejecutar `python -m kan_minigolfo.train`. Para entrenar y evaluar en HF Jobs, el cliente local requiere otra versión de huggingface_hub para exponer el puerto privado. El lanzador crea un trabajo H200 de pago con un máximo de 6500 segundos. Usar una carpeta de resultados nueva. Mantener el cliente conectado hasta la confirmación.

```sh
uv pip install --target resultados/kan_minigolfo/hub huggingface_hub==2.8.0 httpx
PYTHONPATH=resultados/kan_minigolfo/hub python kan_minigolfo/client.py launch
python -m kan_minigolfo.verify
```

El cliente y el servidor de transferencia adaptan la infraestructura local de Minigolfo. Solo el cliente usa la sesión de Hugging Face. El trabajo recibe una clave aleatoria de transferencia mediante secrets. Para reconectar desde el mismo equipo se usa collect en lugar de launch. El servidor espera confirmación tras verificar los SHA-256 locales. La carpeta s101 contiene los cinco modelos HF autónomos, curvas, auditoría, registro y resumen. eval_bpb contiene los JSON completos de lm-eval. verify.py vuelve a comprobar el manifiesto, los pesos, las curvas, la contabilidad y las cuatro lenguas mediante el agregador oficial.
