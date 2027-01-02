# apilado-ns5: moe128g-ns5 + memoria de n-gramas + interpolación de los dos últimos cortes

No entrena ninguna red. Parte de pesos ya publicados y los combina:

| Pieza | De quién | Qué se hace aquí |
|---|---|---|
| Red de cada corte | moe128g-ns5, de Neorichi (PR #251), sobre moe128 (PR #212) y alberti-v4 de Iznardo (PR #193) | Se usa tal cual en `ck_010`–`ck_075` |
| Memoria de n-gramas 3–7 | moe128-memoria, de pablosanchezcontento-afk (PR #246) | Mismas tablas y mismo código; la compuerta de 4.744 parámetros se reajusta sobre la red ns5 en las mismas filas de entreno |
| Interpolación de cortes | Idea de Baciyelmo, de fj-blanco (PR #254) | En `ck_100`, los parámetros de la red son 0,8·W(ck_100) + 0,2·W(ck_075) |

La combinación de red y memoria, sin la interpolación, es la misma que publicó Neorichi en la PR #255 mientras esto se preparaba.
**Lo único que este envío añade a #255 es la interpolación en `ck_100`.** Los otros cuatro cortes son una reproducción independiente de #255
(difieren en menos de 0,06 mBPB).

## Resultado (examen v1.2, FP32, lote 1, ventana 1.000, `prefix_token_id=1`)

| Corte | #255 | Este apilado | Δ |
|---|---:|---:|---:|
| ck_010 | 1,176773 | 1,176801 | +0,000028 |
| ck_025 | 1,048767 | 1,048814 | +0,000047 |
| ck_050 | 0,989945 | 0,990000 | +0,000055 |
| ck_075 | 0,960164 | 0,960178 | +0,000014 |
| ck_100 | 0,943396 | **0,942099** | −0,001297 |

`ck_100` por lengua: ES 0,860734 · CA 0,933139 · GL 0,990146 · EU 1,065741.

## Cómo se decidió, sin mirar el examen

Las dos decisiones se tomaron con las filas de entreno 499.200–499.999 (las de ajuste de `ck_100` en #246), con reglas fijadas en el
script antes de puntuar:

- **Interpolación: se usa.** La nll de la red sola en esas filas baja de 2,42226 a 2,40507. Ojo: esas filas son de entreno y `ck_075`
  las vio hace menos pasos, así que esta medida favorece a la interpolación; no es una estimación limpia de la mejora.
- **Posterior causal por ventana** sobre seis escalas de la compuerta (idea de Baciyelmo, implementación propia): **no se usa.** La nll de
  la mezcla no baja (2,38595 → 2,38604). El código queda en `modeling_w7ng.py`, desactivado con `ng_posterior=false`.

## Reproducir

`job.py` lo hace todo: descarga los pesos y el código de terceros en revisiones fijas (y comprueba sus huellas SHA-256), reajusta la
compuerta, empaqueta cada corte, lo comprueba y lo evalúa con `evals/bpb_heldout/tools/evaluar_ejecucion.py`. Necesita una GPU de 24 GB.

```bash
FUSE=1 POSTERIOR=0 ROW_BATCH=1 WORK=/w python -u experimentos/apilado-ns5/job.py
```

Sin `FUSE` ni `POSTERIOR` mide las dos decisiones en las filas de entreno y aplica las reglas. Los cinco cortes tardan unas 2 h en una
A10G, casi todo en el examen (unos 770 s por corte).

`registro.txt` recoge las líneas principales de las dos ejecuciones que produjeron los pesos publicados (la primera, `ck_100` y `ck_075`;
la segunda, los otros tres cortes). El script de esta carpeta solo difiere del ejecutado en textos (comentarios y la ficha de los pesos).

## Comprobaciones de cada corte

Sobre filas de entreno, antes del examen (`comprobaciones` en `registro.txt`):

- Con la compuerta toda en la red, la salida coincide con la de la red original (diferencia máxima ≤ 1,4e-6).
- La distribución suma 1 (error ≤ 3,6e-7).
- Causalidad: cambiar un token no altera las probabilidades anteriores (≤ 1,2e-7 en probabilidad).
- Dependencia del lote: en `ck_050` una posición cambia 1,1e-3 en probabilidad al evaluar la fila sola o en un lote de dos (6e-7 en nll
  media). Viene de un casi empate en el top-k del router MoE de la red original, no de la memoria. El examen se evalúa con lote 1.

## Cómputo

Se cuenta todo lo que se ejecutó, incluidas las repeticiones por fallos del script:

- Red (PR #251): 2,99101e17.
- Pasadas hacia delante sin gradiente: 5.160 filas × 1,44166e11 = 7,439e14 (las 2.050 filas de ajuste, la pasada adicional de 800 filas con
  la red sin interpolar y las repeticiones).
- Ajustes de la compuerta: 6 × 4.744 × 250 iteraciones × 4.758.000 tokens = 3,39e13.
- Total: 2,99879e17 ≤ 3e17. Las tablas solo usan enteros. No se lee ninguna fila más allá de la 500.000.

## Créditos

Ver `NOTICE`. Desarrollo asistido por IA.
