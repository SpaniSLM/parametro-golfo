# llull-v6-frases (E5F): resultado negativo

**Resultado negativo.** La capa de frases de la #284, que mejoró picaro-v8, **empeora** llull-v6 en 0,061 mBPB. Empeoran las cuatro lenguas. Según su prerregistro, E5F no se envía y no se vuelve a examinar.

- **Base:** **llull-v6** (Greg3001, envío [#329](https://github.com/cervanteslabs/parametro-golfo/pull/329), 0,933871), que lee Marea F (FranciscoAndreo, [#325/#326](https://github.com/cervanteslabs/parametro-golfo/pull/326)) sin tocar sus pesos.
- **Cambio, solo en `ck_100`:** la capa de frases de CalvoSeko ([#283/#284](https://github.com/cervanteslabs/parametro-golfo/pull/284)) sobre la salida de llull-v6:
  - en su modo fijo, con 1.024 huecos y profundidad 32;
  - sin ningún parámetro ajustado;
  - es la misma capa que en [picaro-v8-frases-rutas6](https://github.com/cervanteslabs/parametro-golfo/pull/330) (#330/#331);
  - tiene un único cambio: las apariciones cuya continuación es un token especial (ids 0 y 1) no cuentan como coincidencia.
- **No se reentrena nada** y no se toca ningún peso, tabla, ruta ni mezcla de la #329. Con `e5f_frases_slots = 0`, el modelo es la #329 tal cual.

## Resultado

Examen común de `ck_100`, en FP32 con lm-eval 0.4.13, `prefix_token_id=1`, ventana de 1.000 y lote 4, en una RTX A6000. Ficheros: [examen_e5f.json](examen_e5f.json) y [examen_x0p.json](examen_x0p.json).

| ck_100 | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|
| llull-v6 (#329) | 0,853734 | 0,926501 | 0,980301 | 1,055085 | 0,9338709 |
| x0': la #329 examinada aquí | 0,853734 | 0,926501 | 0,980302 | 1,055085 | 0,9338711 |
| **E5F** | **0,853806** | **0,926547** | **0,980363** | **1,055137** | **0,9339318** |
| Δ E5F − x0' (mBPB) | +0,072 | +0,045 | +0,062 | +0,052 | **+0,061** |

- **Regla de envío prerregistrada:** E5F < min(0,933871; x0') = 0,9338709. **No se cumple.**
- **Control x0':** la #329 sin tocar, examinada en el mismo entorno, reproduce su envío con +2,0e-7.
- **Duración en la RTX A6000:** el examen de E5F tardó 93 min y x0', 89 min.

### Por qué las frases ayudan en V8 y no aquí

Sobre picaro-v8 las frases sí ayudaron, según los exámenes prerregistrados de E3 (en el comentario de la #330):
- en una sola pasada (`e3_1p` frente a `x1`), −0,132 mBPB;
- con seis rutas, −0,206 mBPB.

Esa mejora de `e3_1p` frente a `x1` era la condición para hacer E5F.

En Marea F no suman. El prerregistro ya lo advertía como riesgo: el archivo de frases largas de Marea («Marea Larga») ya recupera las apariciones por encima del tope de 128, y sobre V8 eso era casi todo lo que aportaban las frases en exclusiva.

Lo más probable es que la compuerta fija de la #284 dé a las frases un peso pensado para un modelo sin memoria de n-gramas. Marea ya tiene esa memoria y ese archivo, así que la misma evidencia se cuenta dos veces y la distribución se vuelve demasiado confiada. No se probó ninguna otra compuerta, porque el prerregistro no lo permite.

**Conclusión:** una capa de frases en modo fijo no se suma sin más a una pila que ya tiene memoria de corpus. Para combinarlas habría que ajustar su peso en filas de entreno, y eso sería otro experimento.

## Qué cambia

Solo cambia `ck_100`. Todos los demás ficheros de la #329 se enlazan byte a byte: pesos `final__`/`prev__`, índices, módulos de Marea y tokenizador. Lo mismo vale para `ck_010` a `ck_075`.

**`modeling_llull_mezcla.py`:** el de la #329 byte a byte, con el aviso de modificación en la línea 3 y, debajo:
- [frases32.py](frases32.py), el mismo de E3 (#330);
- el bloque de E5F, de [e5f_parche.py](e5f_parche.py). Su `_e5f_lookup` es el `lookup` de la #296 con un solo cambio, marcado en el código: descarta las apariciones que continúan con los ids 0 o 1.

**`config.json`:** el de la #329, más `e5f_frases_slots: 1024` y `e5f_receta`.

**SHA-256 de la variante examinada** ([sha256_e5f_ck100.txt](sha256_e5f_ck100.txt)):
- `config.json`: `47efe7d6…7d36`;
- `modeling_llull_mezcla.py`: `62929238…29ef1`.

**Scripts:**
- [descarga_329.py](descarga_329.py) comprueba cada fichero de la #329 contra el Hub.
- [empaqueta_e5f.py](empaqueta_e5f.py) monta la variante.
- [test_e5f_cpu.py](test_e5f_cpu.py) es la prueba en CPU del bloque nuevo.

## Comprobaciones

Todas sobre `ck_100` y antes del examen de E5F:

- **Identidad** ([identidad.txt](identidad.txt)): con 0 huecos, la salida coincide exactamente (0,0) con la #329 en 2 filas de entreno. La #329 contra sí misma también da 0,0.
- **PR #149** ([pr149_criterio.json](pr149_criterio.json)):
  - en E5F, `future_diff` 0,0, lote 0,0 y logsumexp 2,4e-7;
  - en la #329, 0,0, 0,0 y 4,8e-7.
- **Huella del índice de frases:** es la de la #284/#296 (`d5337ee9…`), y se comprueba al cargar.

## Cómputo

Se parte de los 298.211.452.237.154.574 FLOPs de la #329. Se suma cada pasada de la red sobre filas de entreno o en la prueba de la #149, medida con `FlopCounterMode` ([flops_e5f.py](flops_e5f.py), [flops_329.json](flops_329.json) y [flops_e5f.json](flops_e5f.json)).

- **Coste por fila de 1.000 tokens:** 2,098070e12 FLOPs en la #329 y 2,098074e12 en E5F. Las frases suman 4e6.
- **Añadido:** 62.942.157.863.424 FLOPs ([cuentas.json](cuentas.json)).
- **Total:** 298.274.394.395.017.998, por debajo de 3e17.
- **Tokens:** 745.546.000. **Filas repetidas:** 245.546.
- **Los exámenes** son inferencia y no se cuentan.
- **Uso de GPU:** ≈ 3,2 GPU-h en una RTX A6000, contando comprobaciones y los dos exámenes.

## Prerregistro

[preregistro_e5f.md](preregistro_e5f.md) se escribió el 1-ene a las 13:54 UTC.
- En ese momento no se conocían ni `e3_1p` ni `x1` de E3, ni ningún examen de E5F.
- Fija la receta, la regla de activación (hacer E5F solo si `e3_1p` < `x1`) y las comprobaciones.
- También fija la regla de envío (< 0,933871) y qué hacer si no mejora: publicarlo como negativo sin volver a examinar.

A las 13:57 UTC, antes de conocer cualquiera de esos exámenes, se añadió el control x0' y la regla pasó a ser E5F < min(0,933871; x0').

Se examinó E5F una sola vez.

## Reproducir

En una GPU de 48 GB: `bash job_e5f.sh`, con el código en `/root/code5f`. El script:
1. descarga la #329 y comprueba sus ficheros;
2. monta las variantes;
3. hace las comprobaciones;
4. examina x0' y E5F una vez cada uno.

## Créditos

- Greg3001: llull-v6 (#329).
- FranciscoAndreo: Iberia Marea Rutas Foco Plus F (#325/#326) y la penalización de `<bos>`/`<eos>` en su lectura.
- CalvoSeko: la capa de frases (#283/#284).
- fj-blanco: la idea de buscar frases, de Baciyelmo v2 (#264/#265).
- pablosanchezcontento-afk: la memoria conjunta (#267).
