# moe128-memoria-conjunta: moe128 entrenado desde cero con una memoria de n-gramas que aprende junto a la red

## Qué es

Parte de **moe128-sobre-alberti-v4** (Neorichi, PR #212), que a su vez parte de **alberti-v4** (Iznardo, PR #193). La red, los datos, el orden, el optimizador, los calendarios y la semilla son los suyos. La red se entrena desde cero y no se usa ningún peso de terceros.

Lo nuevo es una memoria de conteos exactos de n-gramas (órdenes 3 a 7) de filas que la red ya ha visto. Se mezcla con la distribución de la red mediante una compuerta pequeña (4.616 parámetros) que **se entrena a la vez que la red**. En la PR #246 la memoria se añadía después, sobre los pesos ya entrenados de moe128 (0,94564). Aquí la red aprende sabiendo que la memoria está.

Para cada orden c y cada posición t, la memoria busca el contexto de c tokens que acaba en t. Ese contexto da:

- B: las veces que se vio;
- A(v): las veces que fue seguido de cada token v (solo pares vistos al menos 2 veces);
- S: la suma de esas A guardadas.

La mezcla es

    p(v) = p_red(v) · (w0 + Σ_c w_c · (1 − S_c/B_c)) + Σ_c w_c · A_c(v)/B_c

y suma 1 por construcción. Los pesos w = softmax(compuerta) solo pueden ir a órdenes cuyo contexto está en la tabla. La compuerta suma:

- un MLP 16 → 64 → 6 sobre log(1+t) y, por orden, si hay contexto, log(1+B) y S/B;
- una capa lineal 523 → 6 sin sesgo, iniciada a cero, sobre el estado final de la red normalizado (rms_norm de x_final, 512) y los pesos de sus 11 ramas de salida.

Al empezar, la compuerta da casi todo el peso a la red (sesgo 2 para la red y −2 para cada orden).

## Pérdida

    pérdida = 0,5 · nll(mezcla) + 0,5 · nll(red sola) + lo demás de moe128 (equilibrio del MoE y z-loss)

con los pesos de fila de moe128 en las dos nll. Sin la parte de la red sola, en un modelo propio más pequeño la red se volvía perezosa: dejaba a la memoria lo que esta ya sabía y en textos nuevos quedaba peor.

## Qué filas ve la memoria

Nunca las del propio micro-lote. moe128 lee 764.992 filas en orden y vuelve a la fila 0 al llegar a la 500.000. Las filas se agrupan en tramos de 62.400 (= 975 pasos de 64 filas). Los bordes de tramo y la vuelta a la fila 0 caen en bordes de micro-lote de 32 filas, y el código lo comprueba.

| Momento del entreno | Tabla |
|---|---|
| Primera vuelta, tramo 0 (filas 0–62.399) | ninguna |
| Primera vuelta, tramo k (k = 1…8) | filas 0 a 62.400·k − 1 (solo filas anteriores) |
| Segunda vuelta, tramo k (k = 0…4) | las 500.000 filas menos el tramo k (todas vistas en la primera vuelta) |

Al evaluar, cada corte lleva las tablas de filas que la red ya había visto en ese punto:

| Corte | Filas vistas por la red | Tabla del checkpoint |
|---|---|---|
| ck_010 | 0–76.479 | 0–62.399 |
| ck_025 | 0–191.231 | 0–187.199 |
| ck_050 | 0–382.463 | 0–374.399 |
| ck_075 | todas | 0–499.999 |
| ck_100 | todas | 0–499.999 |

El examen no se usa para nada: ni para entrenar ni para elegir la receta, que es la de un experimento anterior en un modelo propio (0,5 mezcla + 0,5 red sola, órdenes 3 a 7, compuerta con el estado de la red).

## Resultado (examen v1.2, ventana de 1.000 tokens)

BPB ponderado (0,4·ES + 0,2·CA + 0,2·GL + 0,2·EU), misma semilla (101) en las tres columnas:

| Corte | moe128 (PR #212) | moe128-memoria (PR #246, memoria a posteriori) | **Este envío** | frente a #212 | frente a #246 |
|---|---|---|---|---|---|
| ck_010 | 1,17972 | 1,17679 | **1,17636** | −0,28 % | −0,04 % |
| ck_025 | 1,05405 | 1,05046 | **1,04886** | −0,49 % | −0,15 % |
| ck_050 | 0,99704 | 0,99254 | **0,99033** | −0,67 % | −0,22 % |
| ck_075 | 0,96653 | 0,96242 | **0,95946** | −0,73 % | −0,31 % |
| ck_100 | 0,94848 | 0,94564 | **0,94292** | −0,59 % | −0,29 % |

ck_100 por lengua: ES 0,86097, CA 0,93440, GL 0,99136, EU 1,06691. La ganancia frente a la memoria a posteriori crece con el entreno: la red aprende a dejar a la memoria lo que esta acierta.

Ejecución: 764.992.000 tokens (500.000 filas distintas y 264.992 repetidas, 1,53 vueltas), 11.953 pasos de 64 filas, 1 × NVIDIA B200, 1,06 horas de GPU, 200.783 tokens/s, 77,9 GB de VRAM como máximo. Cada corte se evaluó con `evaluar_ejecucion.py`, `trust_remote_code=True,dtype=float32` y lote 8.

Pesos: https://huggingface.co/Pablosc528/minigolfo-moe128-memoria-conjunta-s101 (una carpeta por corte, cada una con su tabla).

### Otra ejecución, que no es la que se envía

Después se probó una segunda ejecución idéntica salvo el peso de la red sola: `--ngram-net-w 0.75` (pérdida = 0,25·mezcla + 0,75·red sola). Se eligió ese valor con una prueba hecha solo con filas de entreno, en un modelo propio pequeño: tabla de las filas 200.000–449.999 y medida en las filas 450.000–450.999, en las posiciones cuyo 13-grama no está en la tabla. En el examen quedó igual o un poco peor (1,1761 / 1,0488 / 0,9905 / 0,9597 / 0,9432), así que se envía la ejecución principal, que es la receta fijada antes de empezar.

### Comprobaciones (`comprueba_ngj.py`, en ck_100)

- Causalidad: cambiar los tokens desde la posición 250 no mueve nada antes de ella (diferencia máxima 1,9e-6).
- La distribución suma 1: |logsumexp| máx. 3,6e-7.
- Con la compuerta toda en la red, la salida es la de la red sola (1,9e-6).
- Lote: la misma fila sola o con otra da 5,7e-5 de diferencia máxima.

En ck_010 la diferencia de lote es mayor: hasta 0,092 en log-p, y 87 de 2.000 posiciones pasan de 1e-3. `lote_red.py` da lo mismo con la red sola (0,092) que con la memoria, así que no viene de la memoria. `diag_router.py` lo localiza en un casi empate del router del MoE: 1 elección de expertos distinta entre 36.000 (18 capas × 2.000 posiciones; hueco de 3,3e-4 entre el experto k y el k+1), que se propaga a las posiciones siguientes. En la nll media de esas filas pesa 5e-6 (3,232983 juntas frente a 3,232988 por separado). Con la red de ck_010 de moe128 (PR #212) no cambia ninguna elección.

## Cómputo

`flops_audit_w7.py` (el de moe128, que se ejecuta antes del paso 1 y aborta por encima de 3e17) ahora mide también la compuerta y la mezcla. 6·N_act·D = 6 × 65.168.926 × 764.992.000 = **2,99122e17 ≤ 3e17** (margen 0,29 %). Los 4.616 parámetros de la compuerta cuentan como activos. La cuenta extendida da 2,8240e17 y se declara el máximo.

Las tablas y las consultas de la memoria (hash, ordenación, búsqueda binaria y recuento) solo usan enteros, sin coma flotante. No hay pasadas extra de la red: la compuerta se entrena en las mismas pasadas que la red.

## Comandos

En Linux con una GPU NVIDIA (usó unos 80 GB en una B200):

```bash
bash prep_tablas.sh      # descarga el primer fichero del dataset (revisión fija, SHA-256) y construye las tablas en la GPU
bash entreno_p2.sh       # entreno; reanuda desde out/_resume si se corta
python empaqueta_ngj.py --run ~/run_p2 --tablas /root/tablas --salida ~/run_p2_pk   # mete en cada corte su tabla
python comprueba_ngj.py ~/run_p2_pk/ck_100   # causalidad, lote, suma 1, compuerta apagada
```

`smoke.sh` es la prueba corta (20 pasos, cruzando el cambio de tabla de la vuelta a la fila 0). `vigila_examenes.sh` empaqueta y examina cada corte según sale.

## Ficheros

- `ng_joint_addon.py`: la memoria, la compuerta, la pérdida conjunta y el forward de evaluación (clase `Gen27W7NGJForCausalLM`, que hereda de la de moe128 sin cambiarla).
- `modeling_w7ngj.py`: `modeling_w7.py` de moe128 byte a byte, seguido de `ng_joint_addon.py`. Es el que llevan los checkpoints.
- `train_w7ng.py`: `train_w7.py` de moe128 con las líneas marcadas con `[memoria]`.
- `flops_audit_w7.py`: el de moe128 con la compuerta dentro de la medida.
- `tablas_gpu.py`, `ng_hash_mod.py`: construcción de las tablas en la GPU.
- `tablas_feed.py`: elige la tabla de cada micro-lote y calcula sus rasgos.
- `empaqueta_ngj.py`, `prueba_ngj.py`, `comprueba_ngj.py`, `lote_red.py`, `diag_router.py`: empaquetado y comprobaciones.
- `modeling_w7.py`, `optim_w7.py`: copias exactas de moe128.
- `results_ck_*.json`: resultados del examen de los cinco cortes.
