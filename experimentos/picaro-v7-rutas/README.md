# picaro-v7-rutas: mezcla de rutas de expertos sobre picaro-v7-2027

No entrena ni ajusta nada. Es picaro-v7-2027 de ArthurOstapenko (PR #302/#303), con sus pesos y tablas byte a byte, y
**un solo cambio, en `ck_100`**: al evaluar, la salida es una mezcla en probabilidad de tres pasadas del mismo modelo:

- 0,50 · ruta normal (los 6 expertos mejor puntuados de 128 en cada capa),
- 0,25 · ruta con el 6.º experto sustituido por el 7.º,
- 0,25 · ruta con 7 expertos.

Cada pasada es el modelo completo de la PR #303 (red, memorias, frases y sus tres módulos de post-entrenamiento). No hay
parámetros nuevos. Es la receta de ns5-compuerta-rutas (PR #304/#305) aplicada a otro modelo con la misma MoE.

## Resultado (examen v1.2, FP32, ventana 1.000, `prefix_token_id=1`)

| Corte | picaro-v7-2027 (#303) | Este repositorio |
|---|---:|---:|
| ck_010 | 1,139940 | 1,139941 (mismo modelo, vuelto a examinar) |
| ck_025 | 1,043735 | 1,043735 (ídem) |
| ck_050 | 0,987862 | 0,987862 (ídem) |
| ck_075 | 0,959845 | 0,959845 (ídem) |
| ck_100 | 0,937024 | **0,936596** |

`ck_100` por lengua: ES 0,856161 · CA 0,929459 · GL 0,983845 · EU 1,057353.

Frente a la PR #303, `ck_100` cambia -0.429 mBPB. `ck_010` a `ck_075` son sus mismos cortes; se han vuelto a
examinar aquí (lote 1) y coinciden con los suyos. `ck_100` se examinó con lote 4.

## Cómo se comprobó la receta en este modelo, sin el examen

La receta venía fijada de la PR #305. `piloto_rutas.py` la midió en este modelo con dos paneles de 96 filas de entreno
que el corte no había visto (ni la red ni sus tablas): filas 380.000–380.095 con `ck_050` y 190.400–190.495 con `ck_025`.

| Mezcla (mitad ruta normal, mitad el resto) | ck_050 | ck_025 |
|---|---:|---:|
| 6.º por 7.º y 7 expertos (la del envío, 3 pasadas) | −0,51 mBPB [−0,62; −0,41] | −0,37 mBPB [−0,47; −0,26] |
| las cinco rutas alternativas (6 pasadas) | −0,56 [−0,65; −0,47] | −0,45 [−0,55; −0,36] |

Intervalos bootstrap por fila al 95 %, en bits por byte del panel sin ponderar por lengua. Los cortes intermedios no
llevan los tres módulos de post-entrenamiento de `ck_100`, así que el piloto mide la red con sus memorias y frases. El
examen se ejecutó una sola vez.

## Qué hay que saber

- Todo salvo la mezcla de rutas es trabajo de ArthurOstapenko y de las PR en las que se apoya (ver `NOTICE`).
- Las 1.156 pasadas del piloto y las 30 de comprobación sobre filas de entreno se declaran como filas repetidas y su
  cómputo se suma al de la PR #303. Son lecturas sin gradiente: no ajustan ningún parámetro.
- Se heredan las cautelas de la PR #303: sus módulos se calibraron con 4.000 filas repetidas, y eso depende de cómo se
  aplique la regla de orden.
- La mezcla solo va en el último corte, como en las PR #289, #299 y #305.
- La evaluación de `ck_100` cuesta tres pasadas del modelo por documento.

## Reproducir

```bash
CUTS=ck_100 LOTE=4 WORK=/w python -u experimentos/picaro-v7-rutas/job.py     # ck_100 con la mezcla de rutas
CUTS=ck_075 WORK=/w python -u experimentos/picaro-v7-rutas/job.py            # cortes sin mezcla (también ck_050, ck_025, ck_010)
CUTS=ck_050 WORK=/w python -u experimentos/picaro-v7-rutas/piloto_rutas.py   # piloto (también ck_025)
```

`registro.txt` recoge las líneas principales del piloto y de las cinco ejecuciones.

Desarrollo asistido por IA.
