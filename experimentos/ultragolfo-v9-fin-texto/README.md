# ultragolfo-v9-fin-texto

La receta de [golfo-ultra-fin-texto](https://github.com/Neorichi/parametro-golfo/blob/5215de6f96fdff0cfc7df74f1197b722cd23b29f/experimentos/golfo-ultra-fin-texto/README.md) (#351) sobre UltraGolfo-v9 (ikergarcia1996, #347/#348), en `ck_100` y sin reentrenar nada. Después de la salida completa del modelo, en cada posición se restan ln 256 nats a `<bos>` (id 0) y a `<eos>` (id 1) y se renormaliza.

Es la penalización de la [#325](https://github.com/cervanteslabs/parametro-golfo/pull/325) (FranciscoAndreo, `lectura.py:116`, «We model continuation inside a text»), que heredan la #326 y la #329. UltraGolfo-v9 no la tenía: usa los mismos `.py` que GolfoUltra v8 (#335), byte a byte.

Se prueba sola (E7V) y, antes de penalizar, con la mezcla de llull-v6 (Greg3001, [#329](https://github.com/cervanteslabs/parametro-golfo/pull/329)) con el `ck_075` de v9 (E7V+M). Las añadió la [enmienda 5](https://github.com/Neorichi/parametro-golfo/blob/5215de6f96fdff0cfc7df74f1197b722cd23b29f/experimentos/golfo-ultra-fin-texto/enmienda5_e7.md) del prerregistro de golfo-ultra-fin-texto, y la [enmienda 6](https://github.com/Neorichi/parametro-golfo/blob/5215de6f96fdff0cfc7df74f1197b722cd23b29f/experimentos/golfo-ultra-fin-texto/enmienda6_e7.md) las trajo a esta PR, con su carpeta. Cada configuración tiene un solo examen y su regla de envío:

| Configuración | Base | En `ck_100` | BPB | Control | Regla | Pesos |
|---|---|---|---:|---:|---|---|
| ultragolfo-v9-fin-texto (E7V) | UltraGolfo-v9 (#348, 0,927032) | penalización | 0,926810 | 0,927033 | cumple | [`17a43bf5`](https://huggingface.co/neorichi/minigolfo-ultragolfo-v9-fin-texto/tree/17a43bf55094411cd04e40b3892d770612c12bf0) |
| ultragolfo-v9-fin-texto-m (E7V+M) | UltraGolfo-v9 (#348, 0,927032) | mezcla con `ck_075` + penalización | **0,926648** | 0,927033 | cumple | [`12250b05`](https://huggingface.co/neorichi/minigolfo-ultragolfo-v9-fin-texto/tree/12250b0588ee5759a672b3803dc64f0aa116c6e3) |

- **El control** es la base tal cual, examinada aquí en la misma máquina y con el mismo lote: x0v, la #348.
- **[results_ck_100.json](results_ck_100.json)** es el examen de la mejor, ultragolfo-v9-fin-texto-m. Los demás van como `examen_*.json`.
- Cada configuración que cumple su regla se envía por separado, como fija el prerregistro.
- La misma receta sobre GolfoUltra v8 está en la #351: golfo-ultra-fin-texto da 0,931135 (−0,239 mBPB frente a su control) y golfo-ultra-fin-texto-m, 0,930829 (−0,546 mBPB).

## Resultados

Examen común de `ck_100` con lm-eval 0.4.13, FP32, `prefix_token_id=1`, `max_length=1000` y lote 4, en una RTX A6000 de 48 GB. Δ en mBPB frente a x0v.

| ck_100 | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|
| UltraGolfo-v9 (#348) | 0,847595 | 0,918639 | 0,972581 | 1,048750 | 0,927032 |
| x0v: la #348 examinada aquí | 0,847591 | 0,918651 | 0,972584 | 1,048748 | 0,927033 |
| **ultragolfo-v9-fin-texto** | **0,847409** | **0,918441** | **0,972316** | **1,048474** | **0,926810** |
| Δ E7V (mBPB) | −0,183 | −0,209 | −0,268 | −0,274 | −0,223 |
| **ultragolfo-v9-fin-texto-m** | **0,847269** | **0,918341** | **0,972079** | **1,048280** | **0,926648** |
| Δ E7V+M (mBPB) | −0,322 | −0,310 | −0,505 | −0,468 | −0,385 |

- **E7V:** regla E7V < min(0,9270320588; x0v): 0,9268097926 < min(0,9270320588; 0,9270331862). Examen de 17 min.
- **E7V+M:** regla E7V+M < min(E7V; x0v): 0,9266479339 < min(0,9268097926; 0,9270331862). Examen de 20 min.
- **Control:** 0,9270331862 frente a 0,9270320588 en su envío (+1,1e−6). La tolerancia prerregistrada era 1e-5. Examen de 17 min.

La ganancia de la penalización viene de no gastar probabilidad en dos símbolos que el examen nunca puntúa. En los tokens sintéticos de la identidad, UltraGolfo-v9 les daba de media el 0,067 % (p99 0,36 %; máximo 4,3 %), y GolfoUltra v8, el 0,054 %.

La mezcla sí mueve objetivos en los dos sentidos. En los sintéticos, frente a E7V, el log-p de los objetivos cambia de media +0,0003 nats (de −0,047 a +0,683). Por eso se examina aparte y solo se envía si mejora a su eslabón sin mezcla.

## Por qué la penalización no empeora ningún token

Sea q la probabilidad conjunta de `<bos>` y `<eos>` en una posición. Tras la penalización, todo token y con id ≥ 2 pasa de p(y) a p(y) / (1 − q·255/256), que es ≥ p(y).

La tarea del examen es `loglikelihood_rolling` con `doc_to_target "{{text}}"`, así que nunca se puntúa un `<eos>` final. Además, un análisis previo sin modelo tokenizó los 600 textos como lo hace lm-eval:
- 0 objetivos con id ≤ 1 entre 1.291.570;
- ventanas 363/409/364/434 por lengua.

Lo recoge el [prerregistro](https://github.com/Neorichi/parametro-golfo/blob/5215de6f96fdff0cfc7df74f1197b722cd23b29f/experimentos/golfo-ultra-fin-texto/preregistro_e7.md) (líneas 38-41), y se reproduce con el tokenizador oficial y el ventaneo de lm-eval 0.4.13. Por eso, salvo el ruido de FP32, la penalización sola no sube el BPB de ninguna lengua.

## Qué cambia

Solo cambia `ck_100`. Sus pesos, tablas, tokenizador y los dos `.py` del autor son los de la #348, byte a byte, y esos `.py` son los de la #335. También lo son `ck_010` a `ck_075`. La config de v9, que enciende su rama de logits bigrama, solo cambia en las claves de abajo.

- **[`modeling_fin_texto.py`](modeling_fin_texto.py):** `GolfoUltraFinTexto` es una subclase de `GolfoUltraForCausalLM`.
  - Con `e7_pen_especiales` > 0, toma la salida publicada (log-probabilidades normalizadas), le resta la constante en los ids 0 y 1 y renormaliza con `logsumexp`.
  - Si no, llama al `forward` publicado. No añade parámetros ni lee datos.
- **[`modeling_fin_texto_mezcla.py`](modeling_fin_texto_mezcla.py)** (E7V+M): `GolfoUltraFinTextoMezcla` es una subclase de la anterior.
  - Carga el `ck_075` publicado desde `prev__model.safetensors`, con su config guardado en `e7_prev_config`.
  - Calcula log(0,95·p100 + 0,05·p075) y después aplica la penalización.
  - La carpeta es plana, como la de la #329, para que `leaderboard/verificar.py` la baje entera.
  - Con `e7_mezcla_prev` = 0 reproduce su eslabón sin mezcla, salvo el ruido de FP32.
- **`config.json`:** el de la #348, con `auto_map.AutoModelForCausalLM` y `architectures` apuntando al módulo nuevo, `e7_pen_especiales` = ln 256 = 5,545177444479562 y `e7_receta`. En E7V+M se añaden también `e7_mezcla_prev` = 0,05 y `e7_prev_config`.

En Hugging Face, la raíz de cada revisión lleva además nuestra ficha (`README.md`) y un NOTICE; no cambian la salida.

**SHA-256** de los ficheros de `ck_100`, tomados de cada variante examinada:

- [ultragolfo-v9-fin-texto](sha256_e7v_ck100.txt): `config.json` `54e3dec7…`; `modeling_fin_texto.py` `965e0790…`; `modeling_golfo_ultra.py` `ad9a287f…`; `configuration_golfo_ultra.py` `e784cec4…`.
- [ultragolfo-v9-fin-texto-m](sha256_e7vm_ck100.txt): `config.json` `6ea30214…`; `modeling_fin_texto_mezcla.py` `028e35af…`; `modeling_fin_texto.py` `965e0790…`; `modeling_golfo_ultra.py` `ad9a287f…`; `configuration_golfo_ultra.py` `e784cec4…`.

Los scripts y módulos de esta carpeta son copias byte a byte de los de la [#351](https://github.com/Neorichi/parametro-golfo/tree/5215de6f96fdff0cfc7df74f1197b722cd23b29f/experimentos/golfo-ultra-fin-texto) que usan `job_e7v.sh` y `job_e7vm.sh`.

## Comprobaciones

Todas sobre `ck_100`, con tokens sintéticos `randint(2, 16384)` y antes del examen de cada configuración:

**ultragolfo-v9-fin-texto** ([identidad](identidad_e7v.json), [PR #149](pr149_e7v.json), [sonda](sonda_e7v.json)):
- módulo apagado frente a la base: 1,9e−6 en log-p y 1,9e−9 en p, el mismo ruido que la base contra sí misma (1,9e−6 en log-p). No sale 0,0 exacto, así que pasa por la vía de respaldo del prerregistro: como mucho 4 veces ese ruido, ≤ 1e-5 en log-p y ≤ 1e-6 en p;
- dominancia: la ganancia mínima de un objetivo es 0,0 nats, así que ninguno baja;
- rama frente a la misma cuenta en float64: 1,9e−7 en p, 2,5e−6 en log-p y |logsumexp| 4,8e−7;
- PR #149: futuro 0,0 y lote 9,5e−6 (0,0 y 1,1e−5 en la base); logsumexp 4,8e−7;
- sonda de memoria: lote 4, pico 17,6 GiB.

**ultragolfo-v9-fin-texto-m** ([identidad](identidad_e7vm.json), [PR #149](pr149_e7vm.json), [sonda](sonda_e7vm.json)):
- α = 0 frente a su eslabón sin mezcla: 1,9e−6 en log-p y 1,4e−9 en p, el mismo ruido que la base contra sí misma (1,9e−6 en log-p). No sale 0,0 exacto, así que pasa por la vía de respaldo del prerregistro: como mucho 4 veces ese ruido, ≤ 1e-5 en log-p y ≤ 1e-6 en p;
- rama frente a la misma cuenta en float64: 2,9e−7 en p, 3,2e−6 en log-p y |logsumexp| 7,2e−7;
- PR #149: futuro 0,0 y lote 9,5e−6 (0,0 y 1,1e−5 en la base); logsumexp 4,8e−7;
- sonda de memoria: lote 4, pico 31,1 GiB.

**Huellas:** las de los pesos y del shard, contra el Hub. Además, cada `.py` que cargó cada proceso, en su `HF_MODULES_CACHE`, es igual al de su variante.

## Cómputo

Se parte de los FLOPs que declara la #348. Se suma cada pasada de las comprobaciones, cada una cobrada como una fila completa de 1.000 tokens a max(lo medido con `FlopCounterMode`; la tarifa). La tarifa cubre la fila de 6 rutas, que son 6 × 1,666e11 en la auditoría del autor, más la ruta única de `ck_075` en E7V+M. El examen es inferencia y no se cuenta. Las comprobaciones usan tokens sintéticos, así que los tokens y las filas repetidas son los de la base.

| Configuración | FLOPs de la base | Filas | Tarifa por fila | Añadido | Total | `ck_075` |
|---|---:|---:|---:|---:|---:|---:|
| ultragolfo-v9-fin-texto | 298.410.596.479.252.882 | 51 | 1.040.000.000.000 | 53.040.000.000.000 | 298.463.636.479.252.882 | 74,629 % |
| ultragolfo-v9-fin-texto-m | 298.410.596.479.252.882 | 34 (+ las 51 de E7V) | 1.240.000.000.000 | 95.200.000.000.000 | 298.505.796.479.252.882 | 74,619 % |

- Todos los totales quedan por debajo de 3e17, y `ck_010` a `ck_075` siguen redondeando a 10/25/50/75.
- En E7V+M, «Añadido» suma sus comprobaciones y las de su eslabón sin mezcla (51 filas a 1,04e12).
- **Parámetros:** los de la #348, 3.156.362.183 totales y 51.074.248 activos. En E7V+M se suman los totales de `ck_075`, como hizo la #329 con su mezcla (6.312.724.366), y los activos siguen siendo los de la base (activos por token durante el entrenamiento, que no cambia).

## Prerregistro

El prerregistro y sus seis enmiendas están en la carpeta de la #351, con su SHA-256 sellado en la rama [`sello/e7`](https://github.com/Neorichi/parametro-golfo/commits/sello/e7) del fork. Lo que toca a v9:

- [preregistro_e7.md](https://github.com/Neorichi/parametro-golfo/blob/5215de6f96fdff0cfc7df74f1197b722cd23b29f/experimentos/golfo-ultra-fin-texto/preregistro_e7.md) (16:42:46 UTC del 1-ene, antes de cualquier examen): la receta, las comprobaciones y sus tolerancias, el control y la contingencia E7-G. Esta aplica la receta sobre el mejor envío ajeno con base en la #335, o en uno de sus descendientes, que mejore nuestra mejor marca, no penalice ya los ids 0 y 1 y tenga cargador y código legibles, con su propio x0', las mismas puertas, un solo examen y la regla E7' < min(su BPB oficial; x0').
- [enmienda 5](https://github.com/Neorichi/parametro-golfo/blob/5215de6f96fdff0cfc7df74f1197b722cd23b29f/experimentos/golfo-ultra-fin-texto/enmienda5_e7.md) (18:39:51 UTC): E7-G sobre UltraGolfo-v9 (#347/#348), que apareció a las 18:10 UTC, y E7V+M. Se conocían E7 y E7+M; de v9, solo metadatos, config y código, sin ningún examen ni pasada de red.
- [enmienda 6](https://github.com/Neorichi/parametro-golfo/blob/5215de6f96fdff0cfc7df74f1197b722cd23b29f/experimentos/golfo-ultra-fin-texto/enmienda6_e7.md) (19:27:55 UTC): una hora de decisión más, justo después de sellarla, y esta segunda PR con su carpeta. De v9 se habían hecho la descarga, el empaquetado y el espejo, sin ningún examen ni pasada de red.

Las enmiendas 1 a 4 son de la #351 (E7 y E7+M sobre la #335 y la contingencia sobre Brétema v13a). La tabla completa está en el [README de la #351](https://github.com/Neorichi/parametro-golfo/blob/5215de6f96fdff0cfc7df74f1197b722cd23b29f/experimentos/golfo-ultra-fin-texto/README.md#prerregistro).

**Decisión de E7-G (1-ene a las 19:28 UTC, por la enmienda 6):** la mejor candidata era UltraGolfo-v9 (#348, ikergarcia1996), con 0,927032 frente a nuestra mejor marca, 0,933944 (#337). No penaliza los ids 0 y 1, y sus `.py` son los de la #335 byte a byte; su config enciende la rama de logits bigrama, que se leyó entera. Brétema v13a (#342, 0,931313) quedaba por detrás, así que E7' y E7G+M, preparados por las enmiendas 3 y 4, no se examinan. E7V y E7V+M están en marcha desde las 19:28 UTC, y sus resultados van en esta PR, con esta carpeta.

**Qué se mantiene para v9:** la receta sin cambios (una sola constante, sin piloto, y la mezcla 0,95·p100 + 0,05·p075 de la #329, con el `ck_075` publicado tal cual), las mismas comprobaciones y tolerancias, un control x0v con tolerancia 1e-5 y un único examen por configuración, con las reglas E7V < min(0,9270320588; x0v) y E7V+M < min(E7V; x0v). E7V+M solo se hace si E7+M (sobre la #335) y E7V cumplen la suya.

## Reproducir

En una GPU de 48 GB, con el código empaquetado en `/root/code_*.tgz` y el entorno en `/root/job_*.env` (`NAME`, `W`, `HF_HOME_E7` y `GPU`):

```bash
bash job_e7v.sh && bash job_e7vm.sh
```

Cada trabajo descarga lo que necesita y comprueba cada fichero contra el Hub. Después monta las variantes, mide la memoria, los FLOPs y las cuentas, y hace la identidad y la prueba de la #149. Después examina una sola vez el control (en `job_e7v.sh`) y la variante; `job_e7vm.sh` reutiliza el control y el eslabón sin mezcla de `job_e7v.sh`. Los registros están en `registro_*.log`.

Entorno: el de la enmienda 1, con torch 2.16.0+cu132, transformers 4.57.6, lm-eval 0.4.13 y datasets 4.4.2. La lista completa está en [pip_freeze.txt](pip_freeze.txt). El clon oficial está en `fdea74b`, con la tarea del examen igual que en `main`. Los trabajos solo instalan su entorno (el del prerregistro, torch 2.11.0+cu128) si no existe `/root/ENTORNO_OK`. En la A6000 ya existía, así que para repetir este mismo entorno hay que instalar antes `pip_freeze.txt` y crear ese fichero.

La prueba en CPU de los dos módulos ([test_fin_texto_cpu.py](test_fin_texto_cpu.py) y [test_fin_texto_mezcla_cpu.py](test_fin_texto_mezcla_cpu.py)) se hizo antes de usar cada módulo en GPU, con un GolfoUltra de juguete cargado por `AutoModelForCausalLM` y `trust_remote_code`.

## Créditos

- **ikergarcia1996:** UltraGolfo-v9 (#347/#348) y GolfoUltra v8 (#334/#335), con todo su código y sus pesos.
- **FranciscoAndreo:** la penalización finita de los símbolos especiales (#325, `lectura.py:113-116`).
- **Greg3001:** la mezcla con `ck_075` de llull-v6 (#329).
- **CalvoSeko:** la idea de mezclar en probabilidad con el corte anterior (#288/#289), que recoge la #329.

La base no trae NOTICE; el nuestro ([NOTICE](NOTICE)) la cita. Licencia: Apache-2.0.
