# Prerregistro · golfo-ultra-fin-texto (E7 y E7+M) · Neorichi

Escrito el 1-ene-2027, antes de examinar nada de E7: ni el control x0, ni E7, ni E7+M. Se sella publicando el SHA-256 de este fichero en la rama `sello/e7` del fork `Neorichi/parametro-golfo` antes del primer examen. El texto completo se sube con la PR.

## Qué era público al escribirlo

- **#334/#335, GolfoUltra v8 (ikergarcia1996):** 0,931370787652329, 1.º.
  - ES 0,850854050596487; CA 0,9222847574515762; GL 0,9779193700558092; EU 1,0549417095612847.
- **#329, llull-v6 (Greg3001):** 0,9338709332.
- **#336/#337, marea-f-rutas6 (nuestra):** 0,9339441649.
- **#338, Brétema v12e (rubenfb23),** sobre la #329: 0,933813.
- Ninguna PR tiene Base #335.
- **Expectativa para E7:** −0,18 mBPB, con P10 −0,30 y P90 −0,04. Es una estimación a priori, sin medir.

## Base

- **Pesos:** `Iker/golfo-ultra-v8-posthoc-s101@0605821d746e659a976eab897a96a9699d34849a`; código `ikergarcia1996@c6f08d00e951beb8658066898fcb04d2ca80d32e`.
- **`ck_100/model.safetensors`:** 12.447.279.188 B, SHA-256 `87d3805a2aa5803776bbde47721a605d4ecc15e9f3f304839fe78e79fd20b9d3`.
- **`ck_075/model.safetensors`:** 12.447.279.188 B, SHA-256 `f5f23fd6809fc24d3cafbe8d0c3025ae428c8ba662cfef77e823be75dbe538a3`.
- **`modeling_golfo_ultra.py`:** `ad9a287fdbdb5d414207c46d7d5c4e07e7ea8b149e25487468c19b76f23b1772`. Es igual en los dos cortes.
- **`configuration_golfo_ultra.py`:** `e784cec49dc24ecbed9b210ba2bdbf37c84c16975465b6ffbe2805c15ce41dbe`.
- El código del autor se usa sin cambios, byte a byte.

## Eslabón 1: E7 («fin de texto»)

**Cambio único, solo en `ck_100`.** Sobre la salida publicada completa (red, n-gramas, frases, BPE y la mezcla de 6 rutas, ya renormalizada), en cada posición:
- `lp(v) −= ln 256` para `v ∈ {0, 1}` (`<bos>`, `<eos>`);
- `lp −= logsumexp(lp)`.

Va en `modeling_fin_texto.py`, una subclase de `GolfoUltraForCausalLM` que se activa con la clave `e7_pen_especiales` del `config.json`. Sin la clave, o con 0, se ejecuta el forward publicado.

- **La constante:** es la de la #325 (FranciscoAndreo, `lectura.py:116`, «We model continuation inside a text»), que heredan la #326 y la #329. No se prueba otra constante, ni −inf, ni una por lengua o por ruta.
- **Lo que no cambia:** pesos, tablas, compuertas, rutas, corpus y `ck_010`–`ck_075`, byte a byte.
- **Sin entreno:** no hay piloto ni ajuste, y no se lee ninguna fila de entreno.

**Premisa.**
- La tarea del examen es `loglikelihood_rolling` con `doc_to_target "{{text}}"` (`evals/bpb_heldout/tasks`), así que nunca se puntúa un `<eos>` final.
- Además, un análisis previo sin modelo tokenizó los 600 textos como lo hace lm-eval:
  - 0 objetivos con id ≤ 1 entre 1.291.570;
  - 0 cadenas «<bos>» o «<eos>»;
  - ventanas 363/409/364/434, igual que las oficiales.
- Con las longitudes tokenizadas de esos documentos se estimó a priori la expectativa de arriba.
- Son las únicas lecturas del examen, y no deciden nada.
- Por construcción, E7 sube la log-probabilidad de todo token con id ≥ 2. Así que BPB(E7) ≤ BPB(x0), salvo el ruido de FP32.

## Eslabón 2: E7+M («fin de texto» con mezcla)

Solo se examina si E7 cumple su regla de envío.

**Cambio.** Sobre E7, la mezcla de llull-v6 (Greg3001, #329) con el `ck_075` publicado, y la penalización como última operación:
- `p = 0,95·p100 + 0,05·p075`, donde:
  - `p100` es la salida publicada de `ck_100`;
  - `p075` es la salida publicada de `ck_075` tal cual: su config, su ruta única y sus compuertas;
- después, `ln 256` a los ids 0 y 1 y renormalización, como en E7.

- **El peso:** α = 0,05 es fijo, copiado de la #329. No se prueba otro.
- **Los ficheros de `ck_075`:** viajan byte a byte dentro de `ck_100/prev/`.
- **La clave:** `e7_mezcla_prev`. Con 0, el modelo es E7.

## Comprobaciones (puertas)

Con tokens sintéticos `randint(2, 16384)`, semilla 123. Si falla una, esa variante no se examina: se arregla el código, no la receta.

1. **Huellas:** las de arriba, las del shard de entreno que lee `restore_prefix` (contra el Hub) y las del módulo que de verdad se carga.
2. **Identidad del apagado frente a su base:**
   - en E7, el apagado frente al `ck_100` publicado;
   - en E7+M, el α = 0 frente a E7.
   - Se exige 0,0 exacto. Si no sale: como mucho 4 veces el ruido de la base contra sí misma, ≤ 1e-5 en log-p y ≤ 1e-6 en p.
3. **Rama encendida frente a la misma cuenta hecha en float64** sobre las salidas publicadas:
   - ≤ 1e-6 en p, ≤ 1e-5 en log-p y |logsumexp| ≤ 1e-5;
   - en E7, además, dominancia: lp_E7(y) ≥ lp_pub(y) − 1e-6 en los objetivos sintéticos.
4. **PR #149:**
   - futuro ≤ max(1e-5; 2 × el del publicado);
   - lote ≤ max(5e-5; 2 × el del publicado);
   - logsumexp < 1e-5.
5. **FLOPs** con `FlopCounterMode` y cuentas con enteros: parada si las comprobaciones pasan de 1e14 o si `ck_075` baja del 74,5 %.

## Exámenes

- **Máquina:** una sola, con 2 RTX 4090 de 48 GB (más de 40e9 B, así que las tablas van a la GPU y se trocea de 8 en 8, el camino de la H200 del autor).
- **Entorno:**
  - torch 2.11.0+cu128, transformers 4.57.6, lm-eval 0.4.13 y datasets 4.4.2;
  - FP32, `prefix_token_id=1`, `max_length=1000`;
  - `HF_HUB_OFFLINE=1`, y un `HF_MODULES_CACHE` y un `CUDA_VISIBLE_DEVICES` por proceso.
- **Lote:** 4 si la sonda sintética de 4×1.000 de la variante queda por debajo de 40 GiB de pico reservado; si no, 1.
  - x0 y E7 usan el lote de la sonda de E7.
  - Si E7+M sale con otro lote, se declara.
- **Qué se examina:**
  - x0, el `ck_100` publicado tal cual, en la GPU 0, en paralelo con las puertas de E7;
  - E7 en la GPU 1;
  - E7+M en la primera GPU libre.
- **Una vez cada uno:** un examen por configuración. Solo se repite si no hubo resultado (OOM, caída o desalojo).
- **Tolerancia de x0:** |x0 − 0,931370787652329| ≤ 1e-5. Si no se cumple, se corrige el entorno y se repite x0 una vez; si sigue fuera, se compara solo con x0 y se declara.

## Reglas de envío

- **E7** se envía si y solo si E7 < min(0,931370787652329; x0).
- **E7+M** se envía si y solo si E7+M < min(E7; x0).
- Si una no se cumple, se publica el resultado negativo sin ningún fichero puntuable, y no se prueba nada más en ese eslabón.

## Contingencia E7-G

Se decide a horas fijas: 2-ene a las 00:00, 06:00, 12:00 y 18:00 UTC, y 3-ene a las 00:00, 06:00 y 12:00 UTC. La última hora es el límite.

Se aplica si en ese momento hay un envío ajeno con base en la #335, o en uno de sus descendientes, que cumpla:
- su BPB oficial es mejor que nuestra mejor marca;
- no penaliza ya los ids 0 y 1;
- su cargador y su código son legibles.

Entonces se aplica exactamente la receta E7 sobre el mejor de ellos. Lleva su propio x0', las mismas puertas, un solo examen y la regla E7' < min(su BPB oficial; x0').

## Cuentas

- **FLOPs de E7:** 298.396.133.621.036.076 (los de la #335) + C.
  - C = filas sintéticas × max(lo medido por fila de 1.000; 1,04e12).
  - 1,04e12 está por encima de 6 × 166.648.992.922, el coste de ida de una fila y ruta que declara el autor.
  - Previsto: 51 filas, C = 5,304e13 (`cuentas_e7.py`).
- **FLOPs de E7+M:** los de E7 más sus propias comprobaciones, cobradas del mismo modo, con la fila a max(lo medido; 1,24e12).
- **Cortes:** `ck_075` queda en ≈ 74,63 % y los demás redondean a 10/25/50/75.
- **Sin cambios:** tokens 786.176.000 y `filas_repetidas` 286.176. No se lee ninguna fila de entreno: tokens − 1000·repetidas = 5e8.
- **Parámetros:**
  - E7: los de la #335, 2.887.926.150 totales y 51.073.672 activos.
  - E7+M: se suman los de `ck_075`, como hizo la #329 con su mezcla.

## Créditos

- ikergarcia1996: GolfoUltra v8 (#334/#335).
- FranciscoAndreo: la penalización de `<bos>`/`<eos>` (#325).
- Greg3001: la mezcla 0,95/0,05 con `ck_075` (#329).
- Greg3001 o el autor que corresponda, si se usa la contingencia.
