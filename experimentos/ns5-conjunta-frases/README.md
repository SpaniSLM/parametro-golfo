# ns5-conjunta-frases: moe128g-ns5-memoria-conjunta + interpolación de cortes + memoria de frases

No entrena ni ajusta nada. Parte de pesos ya publicados y los combina con una receta fijada antes de puntuar:

| Pieza | De quién | Qué se hace aquí |
|---|---|---|
| Red, compuerta y tablas de n-gramas de cada corte | moe128g-ns5-memoria-conjunta, de Neorichi (PR #285/#286): la memoria conjunta de pablosanchezcontento-afk (PR #267/#268) con 5 iteraciones de Newton-Schulz en los expertos (PR #251), sobre moe128 (PR #212) y alberti-v4 de Iznardo (PR #193) | Se usan tal cual |
| Interpolación de cortes | Idea de Baciyelmo, de fj-blanco (PR #254) | En `ck_100`, los parámetros entrenados son 0,8·W(ck_100) + 0,2·W(ck_075). Es lo mismo que publica Neorichi en la PR #287 |
| Memoria de frases | Baciyelmo v2, de fj-blanco (PR #264/#265) | Su índice publicado de cada corte y su código, sin cambios, aplicados a la salida de la red con memoria conjunta |

**Lo único que este envío añade a la PR #287 es la memoria de frases de Baciyelmo v2**, en los cinco cortes. Mide si esa memoria,
construida para otra red (moe128g-ns5-memoria, PR #255), se suma a una red entrenada junto a su memoria de n-gramas.

## Resultado (examen v1.2, FP32, lote 1, ventana 1.000, `prefix_token_id=1`)

| Corte | #286 | #287 | Este apilado | Δ frente a #287 |
|---|---:|---:|---:|---:|
| ck_010 | 1,175840 | 1,175840 | 1,172058 | −0,003782 |
| ck_025 | 1,047519 | 1,047519 | 1,045926 | −0,001593 |
| ck_050 | 0,989096 | 0,989096 | 0,987756 | −0,001340 |
| ck_075 | 0,958129 | 0,958129 | 0,957033 | −0,001096 |
| ck_100 | 0,941551 | 0,940296 | **0,939441** | −0,000855 |

`ck_100` por lengua: ES 0,858397 · CA 0,930947 · GL 0,987246 · EU 1,062219.

La misma receta sobre moe128-memoria-conjunta (PR #268, sin ns5) se probó antes como piloto y dio 0,940797 en `ck_100` (0,942923 en la
base). Fue la única prueba previa en el examen; la receta no se cambió después.

## Qué no se ha elegido con el examen

- El peso 0,8/0,2 es el de la PR #273/#274 y no se ha tocado.
- La memoria de frases se usa con los valores publicados en Baciyelmo v2, sin reajustar nada.
- No hay compuerta nueva ni parámetros nuevos.

## Reproducir

`job.py` descarga los pesos y el código de terceros en revisiones fijas (y comprueba sus huellas SHA-256), monta `modeling_w7ngjf.py`,
empaqueta cada corte en un único `model.safetensors`, lo comprueba y lo evalúa con `evals/bpb_heldout/tools/evaluar_ejecucion.py`.
Necesita una GPU de 24 GB y unos 15 minutos por corte.

```bash
CUTS=ck_010,ck_025,ck_050,ck_075,ck_100 WORK=/w python -u experimentos/ns5-conjunta-frases/job.py
```

`modeling_w7ngjf.py` es `modeling_w7ngj.py` de la PR #267 (sin cambios salvo un comentario acortado), el bloque de la memoria de frases de
`modeling_baciyelmo_real.py` (sin cambios) y dos clases nuevas que los unen: la salida es
`real_probs(exp(logits de la red con memoria conjunta), ids, índice de frases)`, renormalizada.

`registro.txt` recoge las líneas principales de las ejecuciones que produjeron los pesos publicados. Cada corte se ejecutó por separado.
En `ck_075` y `ck_100` la primera subida de pesos falló por cuota de almacenamiento; se repitió el empaquetado sin examen y las huellas
del fichero subido coinciden con las del evaluado. El `job.py` de esta carpeta acorta un comentario del código heredado; el resto es el
script ejecutado.

## Comprobaciones de cada corte (antes del examen)

- Carga estricta: sin claves que falten o sobren.
- La distribución suma 1 (error ≤ 5,4e-7) con tokens aleatorios y con filas de entreno.
- Causalidad: cambiar los tokens a partir de la posición 600 no altera las probabilidades anteriores (≤ 1,4e-9).
- La memoria de frases reconoce filas que ha visto: en las filas de entreno 0 y 1, la nll baja de 2,66 y 2,98 a 0,12 y 0,18 en `ck_100`.

## FLOPs y filas

Los del entreno de la PR #286 (2,99122e17) más las pasadas de comprobación sin gradiente: 7 ejecuciones × (2 secuencias aleatorias +
2 filas de entreno × 2 pasadas) = 42 pasadas de 1.000 tokens, unos 6,1e12 FLOPs. Las 28 pasadas sobre las filas 0 y 1 se declaran como
filas repetidas.

Desarrollo asistido por IA.
