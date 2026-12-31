# Baciyelmo v2

¿Cuándo conviene fiarse de una continuación que apareció una sola vez en el entrenamiento? Si el modelo reconoce una frase y la memoria acierta varias palabras que la red consideraba improbables, la coincidencia resulta cada vez más informativa. Si falla, la red recupera el control.

Esta versión parte directamente de los cinco cortes congelados de [moe128g-ns5-memoria, PR 255](https://github.com/cervanteslabs/parametro-golfo/pull/255). Conserva la red, sus tablas y su compuerta. Sustituye la mezcla de cortes de Baciyelmo v1 por un filtro de frases sobre el estado de cada corte. La preparación solo necesita CPU. El examen se ejecuta en GPU.

## Reproducción desde la raíz

Entorno de referencia con Python 3.12 en Linux, Git, curl y PyTorch con CUDA. Reservar unos 40 GB libres en un sistema de archivos que admita enlaces duros.

```bash
python -m pip install 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5' torch numpy safetensors pyarrow
python -m unittest discover -s experimentos/baciyelmo_v2 -v
python -u experimentos/baciyelmo_v2/baciyelmo_v2.py evaluar
```

El comando valida el tokenizador, los pesos y los prefijos, genera los cinco modelos y utiliza el [evaluador v1.2 fijado](https://github.com/cervanteslabs/parametro-golfo/tree/432399651af685cd0a3fef36b2c112b7a786bd9f) con contexto de 1.000, prefijo 1, FP32 y lote 1. El primer corte evaluado es el final. El evaluador reutiliza su resultado para la tabla completa. Para reanudar, repetir el comando con la misma configuración.

Las salidas quedan en `resultados/baciyelmo-v2/`. Cada carpeta `hf/ck_XXX` contiene la red original y los nuevos índices en dos archivos safetensors, con el mapa de tensores, configuración, código y tokenizador. El módulo `modeling_baciyelmo_real.py` conserva el nombre interno empleado en la ejecución y su SHA-256 es `9cffa14b14dbd00f9f1467a19425f8704700f24f438b550f0ddd213f94f806f1`. El evaluador carga este módulo local con `trust_remote_code=True`. El examen genera `evaluacion/evolucion_bpb.json` y el resumen filtrado `examen_baciyelmo_v2_101.json`.

## Datos y límites

Se usa el [primer fichero oficial](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285/data) en orden. Se verifica el SHA-256 del prefijo en cada frontera antes de serializar el índice. La última columna indica el número de filas distintas disponibles para la memoria nueva.

| Corte | Red de origen | Filas del primer fichero |
|---|---|---:|
| 10 % | ck_010 | 76.480 |
| 25 % | ck_025 | 191.232 |
| 50 % | ck_050 | 382.464 |
| 75 % | ck_075 | 500.000 |
| 100 % | ck_100 | 500.000 |

Los dos últimos cortes comparten el índice adicional. El desarrollo de v2 utilizó ventanas posteriores al prefijo de los cortes del 10 % y 50 % dentro del primer fichero. Las variantes de corrección semántica que fallaron en esa réplica se descartaron antes de ejecutar el examen. La evaluación oficial solo puntúa la receta fijada. Las tablas permanecen congeladas y el estado de confianza se reinicia al cambiar de ventana o documento.

## Cómo se calcula la predicción

1. **Distribución léxica.** Se penalizan por un factor 1/256 pares incompatibles con las fusiones BPE en segmentos seguros. Un diccionario multiplica por 1,65 la masa de las continuaciones y finales de palabra observados. Se normaliza tras cada corrección.
2. **Recuperación.** Una entrada de 64 bits por posición válida conserva una firma de contexto de 50 bits y el siguiente token en 14 bits. Se buscan sufijos de 4, 5, 7, 11 y 19 tokens sobre un índice ordenado. Se usa el mayor orden con coincidencias. Si quedan más de 128 entradas se omite la consulta. Las firmas admiten colisiones. El histograma de continuaciones conserva incluso las observadas una sola vez.
3. **Persistencia.** La probabilidad inicial depende del orden y del número de coincidencias. El filtro conserva con factor 0,94 la probabilidad posterior de estar siguiendo una cita. Si el peso predictivo de la memoria era `w`, su posterior tras observar `y` es `w·m(y) / ((1−w)·q(y) + w·m(y))`, con `m` el histograma y `q` la distribución léxica. Solo interviene en la predicción siguiente.
4. **Protección.** Una mezcla bayesiana da probabilidad inicial 1/2 a cada alternativa, la léxica y la filtrada. Sobre las posiciones que actualizan la mezcla, su probabilidad conjunta es al menos la mitad de la léxica. El sobrecoste queda acotado por un bit por segmento frente a esa alternativa, en aritmética exacta. La cota no cubre los cambios léxicos respecto a la PR 255.

## Costes y atribución

Se emplean los [pesos de Neorichi](https://huggingface.co/neorichi/minigolfo-moe128g-ns5-memoria-s101/tree/d4a569d746a5d0ca694b0e073b584227821d7e72) con semilla 101. La PR 255 declara 767.042.000 tokens, 267.042 filas repetidas y 2,99411 × 10¹⁷ FLOPs. V2 añade cero pasos de optimización. Se indexan en CPU hasta 500 millones de transiciones en una pasada, con operaciones enteras de generación de firmas, ordenación, unión y búsqueda. La tabla principal ocupa hasta 4 GB. Se añaden el diccionario, las máscaras y las operaciones de inferencia. El informe separa los parámetros entrenables de todos los elementos en safetensors, incluidos los enteros. Las cifras de entrenamiento proceden del modelo base.

La red deriva de [Alberti v4](https://github.com/cervanteslabs/parametro-golfo/pull/193) de Iznardo, [MoE-128](https://github.com/cervanteslabs/parametro-golfo/pull/212) y [NS5](https://github.com/cervanteslabs/parametro-golfo/pull/251) de Neorichi. La memoria base y la compuerta son de [pablosanchezcontento-afk](https://github.com/cervanteslabs/parametro-golfo/pull/246). Como antecedente, [Brétema v9c](https://github.com/cervanteslabs/parametro-golfo/pull/214) ya calibraba la confianza en las transiciones con el prefijo. Se conservan los avisos en [NOTICE](NOTICE) y en el módulo de inferencia, bajo Apache-2.0.
