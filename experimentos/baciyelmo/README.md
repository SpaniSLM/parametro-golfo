# Baciyelmo

La memoria de [moe128-memoria, PR 246](https://github.com/cervanteslabs/parametro-golfo/pull/246) consulta continuaciones frecuentes del corpus. Su compuerta estima en cada posición qué masa asignar a esas continuaciones. Baciyelmo añade una segunda escala de tiempo. Si la memoria lleva varias predicciones acertadas en la ventana actual, su peso puede aumentar. Si se equivoca, el modelo puede volver a confiar más en la red.

La otra intervención ocurre una vez al preparar los pesos. Al cerrar el entrenamiento se interpolan dos cortes de una misma trayectoria. Se evalúa una sola red. El experimento reutiliza pesos ya entrenados, con semilla de origen 101, sin pasos adicionales de gradiente.

## Predicción causal

Sea $p_t$ la distribución de la red. Escribimos la salida de la PR 246 como $c_t p_t + a_t$. El vector disperso $a_t$ es la aportación de los conteos de órdenes 3 a 7 y suma $1-c_t$. Para cada multiplicador $r$ usamos

$$
q_{r,t}(v)=\frac{c_t p_t(v)+r a_t(v)}{c_t+r(1-c_t)}.
$$

Con $r=0$ se usa directamente $p_t$. Con $r=1$ recuperamos la compuerta publicada. Los seis valores de $r$ son 0, 1, 2, 4, 8 y 16. Al inicio de cada ventana, $r=1$ recibe probabilidad 1/2 y los otros cinco 1/10 cada uno.

1. Predecimos con la media de esas distribuciones ponderada por el posterior del prefijo.
2. Una vez observada la pieza, multiplicamos cada peso por la probabilidad que esa alternativa le había asignado y normalizamos. BOS y EOS no actualizan el posterior.
3. Reiniciamos al abrir otra ventana. No se conserva estado entre llamadas, documentos del examen ni filas del lote.

El cálculo por lotes desplaza la evidencia una posición. La red, los conteos y la compuerta se calculan una sola vez. Las seis alternativas solo necesitan dos coeficientes por posición para producir el vector final. El código se encuentra en [predictive_weights y MambrinoForCausalLM](modeling_mambrino.py). El nombre interno Mambrino se conserva para mantener la compatibilidad exacta con los archivos del experimento.

En aritmética exacta, sobre las posiciones que actualizan el posterior, la probabilidad conjunta es la mezcla de los seis productos de probabilidades. Contiene al menos la mitad del producto correspondiente a la compuerta original. La pérdida adicional queda acotada por un bit por ventana frente a esa compuerta **sobre la misma red**. La cota no cubre cambios en los pesos ni se traslada directamente a una métrica que puntúa solo parte de una ventana solapada.

## Construcción de los cortes

- **10, 25, 50 y 75 %**. Se usan exclusivamente la red, las tablas y la compuerta publicadas para el corte en cuestión. El posterior funciona desde el primer corte.
- **100 %**. Para cada parámetro aprendido de la red se calcula en FP32 $0{,}8\,W_{100}+0{,}2\,W_{75}$. La operación incluye las tablas léxicas aprendidas. Se dejan intactos los buffers de enrutamiento del corte final, sus tablas de conteos y los 4.744 parámetros de su compuerta. Se comprueban las huellas SHA-256 de ambas redes de origen y de la interpolación.

El modelo contiene 714.229.534 parámetros. Con el criterio de actividad de la [PR 212](https://github.com/cervanteslabs/parametro-golfo/pull/212) son 65.164.310 de la red y 4.744 de la compuerta. La interpolación requiere dos multiplicaciones y una suma por cada uno de los 714.224.790 parámetros de la red, unos 2,14 × 10⁹ FLOPs. El coste de preparación se añade al cómputo heredado de la PR 246, estimado por sus autores en 2,9941 × 10¹⁷ FLOPs. Hay además operaciones de inferencia y almacenamiento de tablas. La admisibilidad de este procedimiento queda sujeta a revisión.

El entrenamiento de origen y el ajuste de las compuertas se documentan en las PR de referencia. Para el análisis previo se usaron ventanas de desarrollo independientes del examen, tomadas del segundo fichero del corpus. Se usaron para comparar variantes sin actualizar pesos ni tablas. El ejecutable de esta carpeta solo necesita los cortes de origen y los ficheros del proyecto. La receta se fijó antes del examen.

## Reproducción

Desde la raíz del repositorio en Linux con Python 3.12, git y curl. Para el examen se necesita PyTorch con CUDA. La prueba pequeña no descarga modelos.

```bash
python -m pip install 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5' torch safetensors numpy
python -m unittest discover -s experimentos/baciyelmo -v
python -u experimentos/baciyelmo/baciyelmo.py evaluar
```

El programa comprueba las huellas de los pesos de [esta revisión de moe128-memoria](https://huggingface.co/Pablosc528/minigolfo-moe128-memoria-s101/tree/e735b776d6123bafcce1345a527b55a61cc06d40). Descarga 25,13 GB y pide 34 GB libres. Genera los cinco directorios de Hugging Face en `resultados/baciyelmo/hf/`. La carpeta `evaluacion/` conserva los JSON de lm-eval. El programa obtiene por separado la [revisión fijada del evaluador oficial](https://github.com/cervanteslabs/parametro-golfo/tree/0a1a2a83f438ece7d37dc1e9dd0f99041cbb2b62) y verifica el tokenizador y el examen. Se usa una ventana de 1.000 tokens, FP32, lote 1 y `prefix_token_id=1`. Revisa el módulo local de inferencia antes de ejecutar la evaluación con `trust_remote_code=True`.

Se evalúa primero el último corte. El evaluador lo reutiliza al completar los cinco. Si se interrumpe, se puede repetir la orden con el mismo entorno. No publica archivos. El informe local se llama `resultados/baciyelmo/examen_baciyelmo_101.json`.

## Procedencia

- [Alberti v4, Iznardo, PR 193](https://github.com/cervanteslabs/parametro-golfo/pull/193). Arquitectura y entrenamiento de partida.
- [MoE-128, Neorichi, PR 212](https://github.com/cervanteslabs/parametro-golfo/pull/212). Expertos de grano fino y pesos originales.
- [moe128-memoria, pablosanchezcontento-afk, PR 246](https://github.com/cervanteslabs/parametro-golfo/pull/246). Tablas, compuerta, representación de claves y pesos por corte.

Se conserva la atribución Apache-2.0 dentro del módulo de inferencia. Las notas del componente de terceros describen la versión de origen. La fusión final, la actualización bayesiana, el despacho agrupado y la preparación de esta variante se describen arriba.
