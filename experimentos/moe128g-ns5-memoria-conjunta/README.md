# moe128g-ns5-memoria-conjunta: la memoria conjunta de la PR #267 con Newton-Schulz de 5 iteraciones en los expertos

## Qué es

Junta dos cambios ya publicados, cada uno con su envío:

- **La receta es moe128-memoria-conjunta**, de **pablosanchezcontento-afk** (PR #267, 0,94292). Es moe128-sobre-alberti-v4 (PR #212) entrenado desde cero con una memoria de conteos exactos de n-gramas que aprende a la vez que la red.
  - La memoria cuenta n-gramas de órdenes 3 a 7 en las filas que la red ya ha visto.
  - Se mezcla con la red mediante una compuerta de 4.616 parámetros.
  - La pérdida es 0,5·nll(mezcla) + 0,5·nll(red sola).
  - La idea, el código, las tablas y la receta son suyos.
- **El único cambio es el de moe128g-ns5** (PR #251). Los expertos 3D (`w_up` y `w_down` de las 18 capas) se ortogonalizan con 5 iteraciones de Newton-Schulz (4 + 1 de pulido) en lugar de 3, como ya se hacía con las matrices densas. Sobre moe128 bajó ck_100 de 0,9485 a 0,9462 con la semilla 101 y de 0,9475 a 0,9462 con la 102.

Todo lo demás es idéntico a la PR #267:

- El código es el mismo byte a byte, salvo las líneas de `train_w7ng.py` marcadas con `[ns5]`. Esas líneas añaden el argumento `--expert-ns-iters` (3 por defecto, como en la PR #267), lo pasan al optimizador y lo guardan en `receta.json` y `resumen.json`. Es el mismo cambio que hace la PR #251 en `train_w7.py`.
- Los argumentos de entreno son los de `entreno_p2.sh` más `--expert-ns-iters 5`.
- La semilla (101), las filas y su orden son los mismos.
- Las tablas también: son idénticas byte a byte a las de sus pesos publicados (ver «Comprobaciones»).

No se ha probado ninguna otra variante de entreno. El examen solo se usa para puntuar. El criterio de éxito se fijó antes de ver ningún resultado del examen: ck_100 ≤ 0,9419, es decir, al menos 1 mBPB por debajo de la PR #267.

## Resultados

BPB del examen v1.2 (lm-eval 0.4.13, FP32, `prefix_token_id=1`, lote 8). Cada corte se examina empaquetado: red, compuerta y tabla del corte. La PR #267 son los `results_ck_*.json` que publicó su autor.

| Corte | ES | CA | GL | EU | Ponderado | PR #267 | Δ (mBPB) | Mejora en las 4 lenguas |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ck_010 | 1,0578 | 1,1812 | 1,2347 | 1,3478 | 1,1758 | 1,17636 | −0,5 | sí |
| ck_025 | 0,9463 | 1,0455 | 1,1020 | 1,1974 | 1,0475 | 1,04886 | −1,3 | sí |
| ck_050 | 0,8974 | 0,9840 | 1,0408 | 1,1260 | 0,9891 | 0,99033 | −1,2 | sí |
| ck_075 | 0,8729 | 0,9513 | 1,0070 | 1,0866 | 0,9581 | 0,95946 | −1,3 | sí |
| ck_100 | 0,8600 | 0,9326 | 0,9898 | 1,0655 | **0,9416** | 0,94292 | −1,4 | sí |

- **ck_100 = 0,941551**: ES 0,859954, CA 0,932607, GL 0,989757 y EU 1,065484. Mejora a la PR #267 en los 5 cortes y en las 4 lenguas de cada corte.
- **Criterio fijado de antemano: ck_100 ≤ 0,9419. Se cumple.**
- NS5 sobre moe128 había dado −2,3 y −1,3 mBPB (semillas 101 y 102). Aquí, sobre la memoria conjunta, da −1,4. Las dos mejoras casi se suman.
- Es una sola semilla. La desviación típica entre semillas del baseline es de 1,8 mBPB (PR #210). Con N5, las semillas 101 y 102 dieron 0,9462 las dos, y 0,9434 las dos con la memoria de la #246.

## Interpolación de cortes (envío aparte)

Sobre estos pesos, ck_100i = 0,8·W(ck_100) + 0,2·W(ck_075):

- Solo se interpolan los parámetros entrenables, como en la PR #273. Aquí incluyen la compuerta, que se entrena con la red.
- Los búferes se copian de ck_100: tablas de n-gramas, sesgos del router y tablas morfológicas.
- La idea es de Baciyelmo (fj-blanco, PR #253/#254), y la receta 0,8/0,2, de apilado-ns5 (VictorUceda, PR #273/#274). La fijé antes de ver el examen de ck_100 y no la ajusto.
- Está en `interpola_cortes.py` y `job_interp.sh`.

Resultado: ES 0,858868, CA 0,931441, GL 0,988202, EU 1,064102, ponderado **0,940296**. Son −1,25 mBPB frente a ck_100, con mejora en las 4 lenguas: −1,1 / −1,2 / −1,6 / −1,4. Pasan las mismas comprobaciones que ck_100.

Va en un envío aparte, con este como base. El resultado está en `results_ck_100_interpolado.json`. Lleva otro nombre para que la clasificación no lo tome como el resultado de esta PR.

## Comprobaciones

- **Tablas.** `compara_tablas_267.py` compara, tensor a tensor y por rangos HTTP, las tablas que construye `tablas_gpu.py` con las que llevan los pesos publicados de la PR #267 (`Pablosc528/minigolfo-moe128-memoria-conjunta-s101`, revisión `b5e2094`). Coinciden byte a byte las cuatro: S1 (ck_010), S3 (ck_025), S6 (ck_050) y R (ck_075 y ck_100), con 25 tensores cada una.
- **Antes de la primera tabla.** Hasta el paso 975 el entreno no tiene tabla y es igual que moe128g-ns5 s101 (PR #251). Su `unw_nll` coincide: 4,32099 frente a 4,32262 en el paso 100 y 3,72764 frente a 3,72651 en el 400.
- **Prueba corta.** Son 20 pasos que cruzan el cambio de tabla S8 → L0, ya con `--expert-ns-iters 5`. La distribución empaquetada suma 1 y la memoria baja la nll en filas de entreno.

- **ck_100 empaquetado, en filas de entreno (nunca el examen):**
  - `comprueba_ngj.py` (PR #267):
    - causalidad: dif. máx. antes del token cambiado 9,5e-7;
    - lote: 5,3e-5;
    - suma 1: |logsumexp| 2,4e-7;
    - compuerta toda en la red: 1,9e-6;
    - nll con memoria 2,4758 frente a 2,5622 con la red sola.
  - Prueba de la PR #149 (`pr149.py`): `future_diff` 0, `batch_diff` 1,9e-5, `logsumexp_err` 2,4e-7 y `resolve_max_length` 1.000, con `ok: true`.
- **ck_100 interpolado:**
  - `comprueba_ngj.py`: causalidad 9,5e-7, lote 4,6e-5, suma 1 2,4e-7, compuerta 1,9e-6, y nll 2,4584 con memoria frente a 2,5453 con la red sola.
  - PR #149: `future_diff` 0, `batch_diff` 2,1e-5, `logsumexp_err` 1,2e-7 y `ok: true`.

## Cómputo

- 6·N_act·D = 6 × 65.168.926 × 764.992.000 = **2,99122e17 ≤ 3e17** (margen 0,293 %). Es lo mismo que en la PR #267: los 4.616 parámetros de la compuerta cuentan como activos.
- La cuenta extendida da 2,89077e17, frente a 2,8240e17 en la PR #267. La diferencia, 6,68e15, sale de las 2 iteraciones extra de Newton-Schulz en los expertos, que dejan el optimizador en 1,92946e16. Se declara el máximo, que es 6·N_act·D.
- Las tablas y las consultas de la memoria solo usan enteros: hash, ordenación, búsqueda binaria y recuento.
- Datos: 764.992.000 tokens, con 500.000 filas distintas y 264.992 repetidas (1,53 vueltas).

## Hardware y tiempo

- **GPU:** 1× NVIDIA H200 NVL (Vast, interrumpible).
- **Entreno:** 1,53 h de GPU según `resumen.json`, sin contar los pasos rehechos. Van 138.673 tokens/s, con 77,46 GB de VRAM como máximo.
- **Reinicios:** la instancia se reinició 3 veces, y el entreno se reanudó desde `_resume/state.pt` en los pasos 1.400, 1.400 y 9.300.
  - La instantánea guarda la red, la EMA y el optimizador, pero no el estado aleatorio del dropout. Por eso esta ejecución no es idéntica bit a bit a una sin cortes.
  - Antes de la primera tabla, el entreno coincide con moe128g-ns5 s101 (ver arriba).

## Comandos

En la instancia de una GPU, `job_w7_envoltorio_ngj.sh` lanza `job_ngj.sh`, que hace todo en orden y se puede reanudar:

1. Construye las tablas con `tablas_gpu.py`: S1 a S8, L0 a L4 y R.
2. Hace la prueba corta de 20 pasos.
3. Entrena con `train_w7ng.py` y los argumentos de abajo.
4. Empaqueta cada corte con su tabla (`empaqueta_ngj.py`) y lo examina: lm-eval 0.4.13, FP32, `prefix_token_id=1`, `trust_remote_code=True`, lote 8.
5. Pasa `comprueba_ngj.py` y `pr149.py` sobre ck_100.

```bash
python tablas_gpu.py --tokens CACHE/shard_0_tokens.uint16 --salida TABLAS
python train_w7ng.py --out RUN --cache-dir CACHE --preset alberti_v4_b_moe128g --seed 101 \
  --max-rows 765000 --wrap-rows 500000 --batch 64 --micro 32 --cuts 10,25,50,75,100 --ademamix --save-raw-ck100 \
  --ema-rate 0.0020 --ngram-dir TABLAS --expert-ns-iters 5
python empaqueta_ngj.py --run RUN --tablas TABLAS --salida RUN_PK
python comprueba_ngj.py RUN_PK/ck_100
python -I compara_tablas_267.py TABLAS
```

`prep_tablas.sh`, `entreno_p2.sh`, `smoke.sh` y `vigila_examenes.sh` son los de la PR #267, con sus rutas.

## Ficheros

| Fichero | Origen | SHA-256 (inicio) |
|---|---|---|
| `train_w7ng.py` | PR #267 (`16fe1402…`) + líneas `[ns5]` | `8b9b558306dd176c` |
| `modeling_w7.py` | PR #267 = moe128 = moe128g-ns5 | `0139150c95888328` |
| `modeling_w7ngj.py` | PR #267 | `9d2e1c4e34b3b51a` |
| `ng_joint_addon.py` | PR #267 | `9b7e205acdc7eb8d` |
| `optim_w7.py` | PR #267 = moe128 = moe128g-ns5 | `c0721ec1b7c6c575` |
| `flops_audit_w7.py` | PR #267 | `81347325e193e7ab` |
| `tablas_gpu.py` | PR #267 | `5fedab5ee4aec2de` |
| `ng_hash_mod.py` | PR #267 | `a2cfa727e32f3547` |
| `tablas_feed.py` | PR #267 | `10824448c5d09823` |
| `empaqueta_ngj.py` | PR #267 | `5481f2ce3a82b79d` |
| `prueba_ngj.py` | PR #267 | `62555178388fd071` |
| `comprueba_ngj.py` | PR #267 | `5ef25674d19475aa` |
| `lote_red.py` | PR #267 | `3871a2649ca4ed17` |
| `diag_router.py` | PR #267 | `eeaf7242d92eb5a2` |
| `prep_tablas.sh`, `entreno_p2.sh`, `smoke.sh`, `vigila_examenes.sh` | PR #267 | `0c0b4f35…`, `0e6baaa0…`, `49bfac0b…`, `8ddbd027…` |
| `job_ngj.sh`, `job_w7_envoltorio_ngj.sh` | nuevos | |
| `compara_tablas_267.py`, `pr149.py` | nuevos | |
| `interpola_cortes.py`, `job_interp.sh` | nuevos (interpolación de cortes, envío aparte) | |
| `results_ck_*.json` | resultados de este entreno (filtrados como en `preparar_envio.py`) | |
| `results_ck_100_interpolado.json` | resultado del ck_100 interpolado | |

Licencia Apache-2.0. Atribuciones en `NOTICE` y `NOTICE-moe128-memoria-conjunta`.
