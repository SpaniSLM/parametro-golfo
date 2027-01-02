# ns5-compuerta-rutas: mezcla de rutas de expertos sobre ns5-conjunta-compuerta

No entrena ni ajusta nada. Es ns5-conjunta-compuerta (PR #294/#295) con **un solo cambio, en `ck_100`**: al evaluar, la
salida es una mezcla en probabilidad de tres pasadas de la misma red, con los mismos pesos:

- 0,50 · ruta normal (los 6 expertos mejor puntuados de 128 en cada capa),
- 0,25 · ruta con el 6.º experto sustituido por el 7.º,
- 0,25 · ruta con 7 expertos.

Cada pasada es completa (red, memoria de n-gramas, frases, compuerta y pares BPE). No hay parámetros nuevos. `ck_010` a
`ck_075` son los de la PR #295, sin tocar, con sus evaluaciones.

## Resultado (examen v1.2, FP32, lote 1, ventana 1.000, `prefix_token_id=1`)

| Corte | #295 | Este repositorio |
|---|---:|---:|
| ck_010 | 1,171922 | 1,171922 (el mismo) |
| ck_025 | 1,045259 | 1,045259 (el mismo) |
| ck_050 | 0,986367 | 0,986367 (el mismo) |
| ck_075 | 0,955900 | 0,955900 (el mismo) |
| ck_100 | 0,938196 | **0,937867** |

`ck_100` por lengua: ES 0,857321 · CA 0,929808 · GL 0,985124 · EU 1,059761.

Frente a la PR #295, `ck_100` cambia -0.329 mBPB.

## Cómo se eligió la receta, sin el examen

`piloto_rutas.py` midió seis rutas (normal, 6.º por 7.º, 6.º por 7.º solo con margen pequeño, 7 expertos, 8 expertos y
5 expertos) con el modelo completo en dos paneles de 96 filas de entreno que el corte no había visto: filas
383.488–383.583 con `ck_050` y 192.256–192.351 con `ck_025`. Ninguna ruta alternativa mejora por sí sola, pero mezcladas
con la normal sí:

| Mezcla (mitad ruta normal, mitad el resto) | ck_050 | ck_025 |
|---|---:|---:|
| 6.º por 7.º y 7 expertos (la elegida, 3 pasadas) | −0,41 mBPB [−0,50; −0,31] | −0,41 mBPB [−0,50; −0,32] |
| las cinco rutas alternativas (6 pasadas) | −0,49 [−0,57; −0,41] | −0,49 [−0,57; −0,41] |

Los intervalos son bootstrap por fila al 95 %, en bits por byte del panel sin ponderar por lengua. Se eligió la de tres
pasadas por coste. La receta se fijó con esos paneles y el examen se ejecutó una sola vez.

## Qué hay que saber

- Las 1.156 pasadas del piloto sobre filas de entreno se declaran como filas repetidas y su cómputo se suma al del envío.
  Son lecturas de bloques posteriores a un corte congelado, como las de la calibración de la PR #283; no ajustan ningún
  parámetro (los pesos de la mezcla son fijos), pero sí sirvieron para elegir la receta.
- Se heredan las cautelas de la PR #295: la compuerta de la PR #283 se usa sin reajustar y depende de cómo se aplique la
  regla de orden a su calibración.
- La mezcla solo va en el último corte, como en las PR #289 y #299.
- La evaluación de `ck_100` cuesta tres pasadas de la red por documento.

## Reproducir

```bash
CUTS=ck_100 WORK=/w python -u experimentos/ns5-compuerta-rutas/job.py        # ck_100 con la mezcla de rutas
CUTS=ck_050 N_FILAS=96 WORK=/w python -u experimentos/ns5-compuerta-rutas/piloto_rutas.py   # piloto (también ck_025)
```

`ck_010` a `ck_075` se montan con `experimentos/ns5-conjunta-compuerta/job.py` (PR #294). `registro.txt` recoge las líneas
principales del piloto y de la ejecución de `ck_100`.

Desarrollo asistido por IA.
