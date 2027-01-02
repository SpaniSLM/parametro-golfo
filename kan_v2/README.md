# KAN léxica de cinco nudos para Minigolfo

Receta de semilla 101 congelada antes del entrenamiento. Los hashes se guardan en resultados/kan_v2/frozen.sha256. Se eligió una sola arquitectura sin piloto. Se mantienen independientes las matrices de las doce capas para conservar la capacidad de v1. El examen se ejecuta después de entrenar los cinco cortes. Los cambios se evalúan conjuntamente y una semilla no permite aislar su efecto.

## Modelo

Ancho 704, 11 cabezas de 64, atención causal SDPA, RMSNorm, normalización QK, RoPE y ganancia por cabeza. En cada bloque se añade una copia escalada por canal de la entrada inicial. Desde el segundo bloque cada cabeza interpola su valor con el de la primera capa mediante una escala aprendida sin acotar. La tabla léxica de salida se comparte con la entrada.

Cada FFN proyecta a 2560 canales sin sesgo. La proyección de vuelta recibe exclusivamente la salida de 2560 funciones aprendidas independientes. En todo el modelo hay 30 720 curvas y 215 040 coeficientes. Con R(z) = max(z,0), cada canal calcula en FP32

    z [a + b R(z) + c R(-z)]
    + d R(z-0.6)² + e R(-z-0.6)²
    + f R(z-1.5)² + g R(-z-1.5)²

Es una spline cuadrática C¹ con cinco nudos fijos y valor cero en el origen. Las aristas de salida comparten la forma de su canal con escala individual. Solo b arranca a uno, el resto a cero. Las proyecciones de salida de atención y FFN arrancan a cero. En cada corte se mide el RMSE respecto a ReLU² y la contribución de los cuatro nudos nuevos en 81 puntos uniformes de −2 a 2. El diagnóstico posterior también mide activaciones reales y pérdida al quitar términos, restablecer las curvas o rotarlas entre capas. Solo usa las primeras ocho filas del entrenamiento, sin actualizar pesos. Mide sensibilidad del modelo entrenado, no la ventaja frente a reentrenar sin esos términos.

Para memorizar pares frecuentes se concatenan dos vectores de 128 dimensiones de tablas separadas con 65 536 entradas, indexadas por dos funciones modulares del token previo y el actual. Una proyección los suma a la entrada. Ambos índices admiten colisiones. La primera posición usa EOS como predecesor. La salida mezcla mediante una puerta sigmoide el softmax léxico y una distribución de copia. Una consulta de 64 dimensiones compara con claves que suman la proyección actual y otra del estado precedente. Solo son elegibles posiciones hasta la actual en el mismo segmento delimitado por EOS. El resto de la red mantiene el contexto causal de la fila. Durante el entrenamiento se calcula la probabilidad marginal del objetivo sumando la atención sobre todas sus apariciones elegibles. La inferencia devuelve logaritmos de probabilidades para el vocabulario entero.

## Cómputo y reproducción

La auditoría suma dos operaciones por producto y suma, cobra el cuadrado completo para QK y AV y triplica el avance por token para incluir retropropagación. Se añaden 40 operaciones por spline, 64 por componente para normas, rotaciones, ganancia y residuales, otras seis para mezcla de valores y entrada inicial, 16 por puntuación de atención y por logit de entropía cruzada. Los pares pagan la proyección densa, la suma y margen para indexación. La copia paga proyecciones, puerta, QK cuadrado y 32 operaciones por posición más 4096 por token para normas, máscaras, softmax, reducción y mezcla. Se cuentan operaciones matemáticas independientemente de la precisión y de los detalles internos del kernel.

Muon agrupa QKV, salida, expansión y contracción por tipo. Cada matriz r × s con r ≤ s cuesta 5 × (4r²s + 2r³) para las iteraciones de Newton-Schulz y 64 operaciones escalares por elemento. AdamW paga 32 por parámetro, incluidas las tablas completas. Se añaden ocho por parámetro para recorte y diez millones por paso para escalares. La actividad por token cuenta solo dos filas de las tablas de pares y toda la matriz de vocabulario compartida. Los cinco cortes son los últimos lotes completos dentro de su fracción del límite. Diagnósticos, evaluación y serialización quedan fuera del entrenamiento.

Desde la raíz, usar las dependencias de requirements.txt con PyTorch CPU para las pruebas locales y Pillow para las del repositorio. El cliente de trabajos usa un entorno separado con huggingface_hub 2.8.0 y httpx. El código de lanzamiento y transferencia deriva de kan_minigolfo. Usar una salida nueva para lanzar un trabajo H200 de pago. Mantener el cliente conectado y usar collect si se interrumpe. La carpeta .private contiene la clave temporal de transferencia y se excluye de las copias.

```sh
mkdir -p resultados/kan_v2
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests -v
python -m unittest kan_v2.test_kan -v
python -m kan_v2.audit
PYTHONPATH=resultados/kan_minigolfo/hub python kan_v2/client.py launch
python -m kan_v2.verify
python -m kan_v2.diagnose
python -m kan_v2.compare
```

El trabajo descarga el primer parquet fijado en get_data.py y comprueba su SHA-256 antes de tomar el prefijo en orden. El diagnóstico local requiere el mismo parquet en datos/ o ../parametro-golfo/datos/. La comparación usa los JSON del baseline y de resultados/kan_minigolfo/eval_bpb. El CSV conserva los decimales originales. Los deltas restan la referencia indicada al resultado nuevo, por lo que un valor negativo es favorable.
