# paola-ns5-afinidad: la lectura Afinidad léxica (#371) sobre paola-ns5

Este envío no entrena nada. Toma los pesos de **paola-ns5** (Neorichi, un reentreno de Paola Conjunta, #363/#364,
con los 5 pasos de Polar Express en los expertos) y cambia solo la lectura del último corte. En lugar de la mezcla
0,05 con `ck_075` y la penalización de `<bos>`/`<eos>`, el ck_100 usa **Afinidad léxica** de FranciscoAndreo
([#371](https://github.com/cervanteslabs/parametro-golfo/pull/371)/#372) sin cambios: cinco rutas de expertos,
calibración causal con los errores del prefijo, evidencia de pares, tríos y continuaciones, y asociación temática.

| Corte | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|
| `ck_010` (paola-ns5) | 1,065282 | 1,201120 | 1,251844 | 1,360238 | 1,188753 |
| `ck_025` (paola-ns5) | 0,941120 | 1,038904 | 1,095344 | 1,189897 | 1,041277 |
| `ck_050` (paola-ns5) | 0,887293 | 0,971897 | 1,027852 | 1,112037 | 0,977274 |
| `ck_075` (paola-ns5) | 0,861124 | 0,937762 | 0,992388 | 1,070595 | 0,944599 |
| `ck_100` con Afinidad léxica | 0,842823 | 0,913786 | 0,969145 | 1,042098 | **0,922135** |

Pesos: [neorichi/minigolfo-paola-ns5, rama `afinidad`](https://huggingface.co/neorichi/minigolfo-paola-ns5/tree/6c8f78ccd6b8f65ba71ffc665fbd2c570821308f) (revisión `6c8f78ccd6b8f65ba71ffc665fbd2c570821308f`). Los cortes ck_010 a ck_075 y `ck_100/model.safetensors` son los de la rama `main` (paola-ns5, revisión `38fd82de849700ab39675bf9a6799e172c290a14`).

Con la misma red, la lectura de la #364 da 0,923596 y el ck_100 sin lectura (control), 0,924009. Afinidad léxica
baja 1,46 milésimas sobre la lectura de la #364. En la v9 bajó 1,86 (de 0,927032 a 0,925172).

Los cuatro primeros cortes son los paquetes de paola-ns5, byte a byte, con sus mismos JSON de examen. El examen del
ck_100 es el de la #372: lm-eval 0.4.13, FP32, `prefix_token_id=1`, `max_length=1000`, lote 1 y `HF_HUB_OFFLINE=1`,
en una H200 NVL (815 s). Se examinó una sola vez.

## Cómo se montó el ck_100 (`vast/afinidad_ns5.sh`)

1. Se comprueba que el `modeling_golfo_ultra.py` de paola-ns5 tiene el SHA-256 `ad9a287f…` que exige la #371. Es el
   mismo fichero que el de la v9.
2. `construir.modify()` se aplica a ese fichero. El resultado coincide byte a byte con el `ck_100/modeling_golfo_ultra.py`
   publicado en FranJAndreo/ultragolfo-v9-afinidad-lexica@75c0f1c2.
3. `construir.configure()` escribe en `config.json` la receta de la #371: `w_gain`, `early`, coeficientes 1,5 y regla
   `tema-ptv`.
4. `soporte.safetensors` es el publicado en esa misma revisión, verificado contra `indices.json`. Solo depende de las
   500.000 filas, no del modelo.
5. `model.safetensors` es el de paola-ns5 (`cc5b405b…`), sin tocar.

## Comprobaciones

- **Causalidad.** `comprobar.py` de la #371 falló por tolerancia: al cambiar el futuro, la salida varía 1,14e-5 y el
  límite es 1e-5. Lote, etiquetas y normalización dieron 0 exacto o ~2e-7.
  - En esa misma GPU, la prueba de la PR #149 sobre el ck_100 de paola-ns5 **sin** la lectura da 9,54e-6
    (`pr149_base.json`). Es ruido de FP32 de la arquitectura, no información del futuro.
  - Antes de examinar se registró una enmienda (PRERREGISTRO.md): tolerancia de 2e-5 y future ≤ 2 × el ruido de base.
  - `comprobar_tol2e5.py` pasa: el máximo de future es 1,24e-5 (`causalidad.json`).
- **Cordura.** En 64 filas de entreno, la pérdida es 0,15652 con la lectura y 0,15612 sin ella (`cordura.json`). Es
  solo un control de errores.

## Cómputo y datos

- Red, memoria y ajuste posterior: los de paola-ns5, 298.537.681.510.173.069 FLOPs (su `posthoc_audit.json`).
- Se suma la reserva de la #371 para el índice temático, 64.000.000.000. Total: 298.537.745.510.173.069.
- Los índices de la #371 se construyen con aritmética entera.
- 500.000 filas distintas y 274.784 repetidas (las de paola-ns5). La lectura no añade pasos de optimizador.
- Parámetros persistentes del ck_100: 3.656.862.183 de la red y sus tablas, más 283.719.796 del soporte.

## Material de terceros

- FranciscoAndreo: Afinidad léxica (#371/#372), todo el código de esta carpeta salvo README.md, `comprobar_tol2e5.py`
  (una línea) y `vast/` (Apache-2.0). Su NOTICE se conserva.
- pablosanchezcontento-afk: Paola Conjunta (#363/#364). ikergarcia1996: UltraGolfo-v9 (#347/#348).
- Neorichi: paola-ns5, la red y los pesos que se leen aquí.

Licencia: Apache-2.0. Véase NOTICE.md.
