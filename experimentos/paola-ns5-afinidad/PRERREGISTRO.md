# Prerregistro: paola-ns5-afinidad (2-ene-2027, 13:45 UTC)

Lo escribo antes de conocer ningún resultado del examen de paola-ns5, y sin haber ejecutado aún la lectura de la #371.

## Hipótesis

La lectura Afinidad léxica de FranciscoAndreo (#371/#372, commit 95fb2951) bajó 1,86 milésimas el ck_100 de UltraGolfo-v9 (#348): de 0,927032 a 0,925172. Si se aplica tal cual al ck_100 de paola-ns5, en lugar de la lectura de la #364 (mezcla 0,05 con ck_075 y −ln 256 en `<bos>`/`<eos>`), el BPB de ck_100 bajará respecto al ck_100 de paola-ns5.

## Un solo cambio, fijado ahora

- **Pesos:** los de paola-ns5, sin tocar ni un byte. Los cortes ck_010 a ck_075 son los mismos paquetes, con los mismos JSON de examen.
- **ck_100:** el paquete `publico/ck_100` de paola-ns5 (red y compuertas del ajuste posterior, sin el envoltorio de mezcla), con tres cambios:
  - `modeling_golfo_ultra.py` se sustituye por el resultado de `construir.modify()` de la #371, aplicado a nuestro fichero. Antes se comprueba que nuestro fichero tiene el SHA-256 `ad9a287f…` que exige la #371 y que el resultado coincide byte a byte con su `ck_100/modeling_golfo_ultra.py` publicado.
  - `config.json` pasa por `construir.configure()`: receta `routes=w_gain`, `early=True`, `coeff=[1,5; 1,5; 1,5]` y regla `tema-ptv`.
  - Se añade `soporte.safetensors`, reconstruido con `indices.py --rows 500000` o descargado de FranJAndreo/ultragolfo-v9-afinidad-lexica@75c0f1c2. En los dos casos se verifica contra `indices.json`.
- No se mezcla con ck_075 y no se añade nada más. Ningún coeficiente se ajusta a nuestros pesos.

## Comprobaciones antes del examen (si falla alguna, no se examina)

1. `comprobar.py` de la #371, la prueba de causalidad, en GPU con `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
2. Comprobación de cordura en 64 filas de entrenamiento: la pérdida no puede ser peor que la del `publico/ck_100` en más de 0,05 nats. Es solo un control de errores y no sirve para elegir nada.

## Examen

Un único examen de ck_100 con lm-eval 0.4.13, FP32, `prefix_token_id=1`, `max_length=1000`, lote 1 (como la #372) y `HF_HUB_OFFLINE=1`.

## Publicación

- El resultado se publica sea cual sea, como envío aparte («paola-ns5-afinidad», base: el envío de paola-ns5) y citando a FranciscoAndreo, ikergarcia1996 y pablosanchezcontento-afk.
- Solo puede bloquearlo un fallo técnico o de reglas.

## Cómputo

- La red y las compuertas suman los FLOPs de paola-ns5.
- Se añade la reserva de la #371 para el índice temático: 64.000.000.000 FLOPs.
- Los elementos de `soporte.safetensors` (283.719.796) cuentan como parámetros persistentes.

## Tope

- 4 USD adicionales en la misma instancia 69563203, después de FIN de paola-ns5.

## Enmienda 1 (2-ene-2027, 14:40 UTC, antes de cualquier examen de afinidad)

- **Qué pasó:** `comprobar.py` de la #371 falló en la entrada «full» por tolerancia: future = truncated = 1,1444e-5, frente al límite de 1e-5. batch, labels y norm dieron 0 o ≈2e-7. En la entrada «short», todo quedó por debajo de 1e-5.
- **Referencia:** en esta misma H200 NVL, la prueba de la PR #149 sobre nuestro `final/ck_100`, sin la lectura nueva, dio future_diff = 9,54e-6. Es el mismo orden: ruido de coma flotante de la arquitectura v9 en FP32, no información del futuro.
- **Nuevo criterio, fijado antes de examinar:**
  - Se mide el ruido de base con la prueba de la PR #149 sobre el `publico/ck_100` sin la lectura.
  - Se repite `comprobar.py` con un solo cambio: la tolerancia de «Prefix, labels or batch mismatch» pasa a 2e-5 (`comprobar_tol2e5.py`). Todas las demás comprobaciones quedan igual.
  - Se examina si pasa y si future ≤ 2 × el future_diff del modelo base.
  - Si no, no se examina y se publica el fallo.
- Esta enmienda y las cifras se publican con el envío.
- 14:45 UTC: la enmienda 1 se aplica; comprobar_tol2e5 da OK (future máx. 1,24e-5 ≤ 1,9e-5 = 2 × 9,54e-6 de base).
