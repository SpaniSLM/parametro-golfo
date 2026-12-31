# ns5-conjunta-compuerta: frases, pares BPE y compuerta de la PR #283 sobre moe128g-ns5-memoria-conjunta-interp

No entrena ni ajusta nada. Une dos publicaciones tal como están, con una receta fijada antes de puntuar:

| Pieza | De quién | Qué se hace aquí |
|---|---|---|
| Pesos de la red, compuerta de n-gramas y tablas de cada corte | moe128g-ns5-memoria-conjunta-interp, de Neorichi (PR #285–#287): memoria conjunta de pablosanchezcontento-afk (PR #267/#268) con 5 iteraciones de Newton-Schulz en los expertos, e interpolación 0,8/0,2 en `ck_100` | `model.safetensors` de cada corte, byte a byte |
| Recuperación de frases, penalización de pares BPE y compuerta de 483 valores | frases-compuerta-s101, de CalvoSeko (PR #283/#284) | `modeling_w7ngj.py` y `config.json` de cada corte, sin cambios salvo un comentario acortado y dos campos de procedencia |

La compuerta de la PR #283 se ajustó sobre otra red (moe128-memoria-conjunta, PR #268, sin ns5). **Aquí se usa tal como se publicó, sin
reajustarla sobre esta red.** El envío mide si esa capa posterior se transfiere a una red distinta de la misma arquitectura.

## Resultado (examen v1.2, FP32, lote 1, ventana 1.000, `prefix_token_id=1`)

| Corte | #287 (red) | #284 (frases y compuerta sobre #268) | Este apilado | Δ frente a #287 |
|---|---:|---:|---:|---:|
| ck_010 | 1,175840 | 1,172450 | 1,171922 | −0,003918 |
| ck_025 | 1,047519 | 1,046559 | 1,045259 | −0,002260 |
| ck_050 | 0,989096 | 0,987607 | 0,986367 | −0,002729 |
| ck_075 | 0,958129 | 0,957218 | 0,955900 | −0,002229 |
| ck_100 | 0,940296 | 0,940893 | **0,938196** | −0,002100 |

`ck_100` por lengua: ES 0,857533 · CA 0,930159 · GL 0,985600 · EU 1,060154.

La ganancia de la capa de la PR #283 es casi la misma que sobre su red de origen (−2,03 mBPB en `ck_100` sobre #268; −2,10 aquí sobre
#287), así que se suma a ns5 y a la interpolación de cortes.

## Qué hay que saber antes de fiarse

- **La compuerta es heredada.** Sus 483 valores los ajustó CalvoSeko con las filas de entreno 191.232–192.255 y 382.464–383.487 y las
  predicciones de la red de la PR #268. Él mismo pide en su PR que la organización revise si esas dos lecturas cumplen la regla de orden;
  este envío hereda esa duda. Su cómputo (6,17e14 FLOPs) y sus 2.048 filas se suman a lo declarado aquí.
- **El índice de frases** de cada corte usa las filas ya recorridas en ese punto (76.480, 191.232, 382.464 y 500.000). La red de la PR
  #286 sigue el mismo orden y calendario que la de la PR #268, así que esas filas también las ha visto esta red.
- **No se eligió nada con el examen.** Esta receta se evaluó una sola vez. Antes se había evaluado otra distinta sobre la misma red
  (memoria de frases de Baciyelmo v2, PR #292/#293: 0,939441). El autor de la PR #283 indica que comparó varias propuestas en el examen
  al diseñar su capa.
- Una semilla. Sin probar: reajustar la compuerta sobre esta red y la mezcla de probabilidades de dos cortes de la PR #288.

## Reproducir

`job.py` descarga pesos, código y configuración de terceros en revisiones fijas (y comprueba sus huellas SHA-256), monta cada corte, lo
comprueba y lo evalúa con `evals/bpb_heldout/tools/evaluar_ejecucion.py`. Necesita una GPU de 24 GB, unos 32 GB de RAM (la primera
inferencia reconstruye el índice de frases en CPU) y unos 15 minutos por corte.

```bash
CUTS=ck_010,ck_025,ck_050,ck_075,ck_100 WORK=/w python -u experimentos/ns5-conjunta-compuerta/job.py
```

`registro.txt` recoge las líneas principales de las cinco ejecuciones (una por corte) que produjeron los pesos publicados.

## Comprobaciones de cada corte (antes del examen)

- Carga estricta: sin claves que falten o sobren. El código comprueba la huella del índice de frases reconstruido.
- La distribución suma 1 (error ≤ 5,6e-7) con tokens aleatorios y con filas de entreno.
- Causalidad: cambiar los tokens a partir de la posición 600 no altera las probabilidades anteriores (≤ 4,4e-9).
- El índice reconoce filas vistas: en las filas de entreno 0 y 1 la nll es 0,11 y 0,16 en `ck_100`.

## FLOPs y filas

2,99122e17 del entreno de la red (PR #286) + 6,17e14 del ajuste de la compuerta heredada (estimación de la PR #283) + 2,9e12 de las
20 pasadas de comprobación de este apilado (5 cortes × 2 secuencias aleatorias y 2 filas de entreno) = 2,99742e17 ≤ 3e17.
Filas repetidas: 264.992 de la red + 2.048 de la calibración heredada + 10 de comprobación.

Desarrollo asistido por IA.
