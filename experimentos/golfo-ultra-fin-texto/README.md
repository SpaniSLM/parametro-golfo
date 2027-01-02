# golfo-ultra-fin-texto

Un cambio de inferencia en `ck_100`, sin reentrenar nada. Después de la salida completa del modelo, en cada posición se restan ln 256 nats a `<bos>` (id 0) y a `<eos>` (id 1) y se renormaliza.

El examen modela la continuación dentro de un texto, así que esos dos símbolos casi nunca son el siguiente token. Es la penalización de la [#325](https://github.com/cervanteslabs/parametro-golfo/pull/325) (FranciscoAndreo, `lectura.py:116`, «We model continuation inside a text»), que heredan la #326 y la #329. GolfoUltra no la tenía.

Se prueba sobre GolfoUltra v8 (#334/#335), sola y con la mezcla con `ck_075` de llull-v6 (Greg3001, [#329](https://github.com/cervanteslabs/parametro-golfo/pull/329)). La misma receta sobre UltraGolfo-v9 (#347/#348), que añadió la [enmienda 5](enmienda5_e7.md), va en otra PR de código con su propia carpeta, `ultragolfo-v9-fin-texto` ([enmienda 6](enmienda6_e7.md)). Cada configuración tiene su prerregistro, un solo examen y su regla de envío:

| Configuración | Base | En `ck_100` | BPB | Control | Regla | Pesos |
|---|---|---|---:|---:|---|---|
| golfo-ultra-fin-texto (E7) | GolfoUltra v8 (#335, 0,931371) | penalización | 0,931135 | 0,931374 | cumple | [`4ba9f9d5`](https://huggingface.co/neorichi/minigolfo-golfo-ultra-fin-texto/tree/4ba9f9d5978b8a16c52c6215601195f947f04c8b) |
| golfo-ultra-fin-texto-m (E7+M) | GolfoUltra v8 (#335, 0,931371) | mezcla con `ck_075` + penalización | **0,930829** | 0,931374 | cumple | [`200f4ef4`](https://huggingface.co/neorichi/minigolfo-golfo-ultra-fin-texto/tree/200f4ef4ffad5fb6c7b2c2df42e54e2b33a7aa2f) |
| ultragolfo-v9-fin-texto (E7V) | UltraGolfo-v9 (#348) | penalización | — | — | en curso, va en otra PR | — |
| ultragolfo-v9-fin-texto-m (E7V+M) | UltraGolfo-v9 (#348) | mezcla con `ck_075` + penalización | — | — | en curso, va en otra PR | — |

- **El control** es la base tal cual, examinada aquí en la misma máquina y con el mismo lote: x0 para la #335.
- **[results_ck_100.json](results_ck_100.json)** es el examen de la mejor, golfo-ultra-fin-texto-m. Los demás van como `examen_*.json`.
- Cada configuración que cumple su regla se envía por separado, como fija el prerregistro.

## Resultados

Examen común de `ck_100` con lm-eval 0.4.13, FP32, `prefix_token_id=1`, `max_length=1000` y lote 4, en una RTX A6000 de 48 GB. Δ en mBPB frente al control de su base.

**Sobre GolfoUltra v8 (#334/#335):**

| ck_100 | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|
| GolfoUltra v8 (#335) | 0,850854 | 0,922285 | 0,977919 | 1,054942 | 0,931371 |
| x0: la #335 examinada aquí | 0,850857 | 0,922286 | 0,977920 | 1,054951 | 0,931374 |
| **golfo-ultra-fin-texto** | **0,850663** | **0,922057** | **0,977633** | **1,054658** | **0,931135** |
| Δ E7 (mBPB) | −0,193 | −0,229 | −0,287 | −0,293 | −0,239 |
| **golfo-ultra-fin-texto-m** | **0,850448** | **0,921842** | **0,977267** | **1,054137** | **0,930829** |
| Δ E7+M (mBPB) | −0,408 | −0,444 | −0,653 | −0,815 | −0,546 |

- **E7:** regla E7 < min(0,9313707877; x0): 0,9311350867 < min(0,9313707877; 0,9313742101). Examen de 17 min.
- **E7+M:** regla E7+M < min(E7; x0): 0,9308285665 < min(0,9311350867; 0,9313742101). Examen de 20 min.
- **Control:** 0,9313742101 frente a 0,9313707877 en su envío (+3,4e−6). La tolerancia prerregistrada era 1e-5. Examen de 17 min.

La ganancia de la penalización viene de no gastar probabilidad en dos símbolos que el examen nunca puntúa. En los tokens sintéticos de la identidad, GolfoUltra v8 les daba de media el 0,054 % (p99 0,27 %; máximo 1,2 %). La expectativa prerregistrada de E7 era −0,18 mBPB (P10 −0,30; P90 −0,04).

La mezcla sí mueve objetivos en los dos sentidos. En los sintéticos, frente a E7, el log-p de los objetivos cambia de media −0,0022 nats (de −0,047 a +0,538). Por eso se examina aparte y solo se envía si mejora a su eslabón sin mezcla.

## Por qué la penalización no empeora ningún token

Sea q la probabilidad conjunta de `<bos>` y `<eos>` en una posición. Tras la penalización, todo token y con id ≥ 2 pasa de p(y) a p(y) / (1 − q·255/256), que es ≥ p(y).

La tarea del examen es `loglikelihood_rolling` con `doc_to_target "{{text}}"`, así que nunca se puntúa un `<eos>` final. Además, un análisis previo sin modelo tokenizó los 600 textos como lo hace lm-eval:
- 0 objetivos con id ≤ 1 entre 1.291.570;
- ventanas 363/409/364/434 por lengua.

Lo recoge el prerregistro (líneas 38-41), y se reproduce con el tokenizador oficial y el ventaneo de lm-eval 0.4.13.

Por eso, salvo el ruido de FP32, la penalización sola no sube el BPB de ninguna lengua. Esa lectura del examen está declarada en el prerregistro y no decidió nada.

## Qué cambia

Solo cambia `ck_100`. Sus pesos, tablas, tokenizador y los dos `.py` del autor son los de la base, byte a byte. También lo son `ck_010` a `ck_075`. UltraGolfo-v9 usa los mismos `modeling_golfo_ultra.py` y `configuration_golfo_ultra.py` que la #335, byte a byte.

- **[`modeling_fin_texto.py`](modeling_fin_texto.py):** `GolfoUltraFinTexto` es una subclase de `GolfoUltraForCausalLM`.
  - Con `e7_pen_especiales` > 0, toma la salida publicada (log-probabilidades normalizadas), le resta la constante en los ids 0 y 1 y renormaliza con `logsumexp`.
  - Si no, llama al `forward` publicado. No añade parámetros ni lee datos.
- **[`modeling_fin_texto_mezcla.py`](modeling_fin_texto_mezcla.py)** (las configuraciones `-m`): `GolfoUltraFinTextoMezcla` es una subclase de la anterior.
  - Carga el `ck_075` publicado desde `prev__model.safetensors`, con su config guardado en `e7_prev_config`.
  - Calcula log(0,95·p100 + 0,05·p075) y después aplica la penalización.
  - La carpeta es plana, como la de la #329, para que `leaderboard/verificar.py` la baje entera.
  - Con `e7_mezcla_prev` = 0 reproduce su eslabón sin mezcla, salvo el ruido de FP32.
- **`config.json`:** el de la base, con `auto_map.AutoModelForCausalLM` y `architectures` apuntando al módulo nuevo, `e7_pen_especiales` = ln 256 = 5,545177444479562 y `e7_receta`. En las `-m` se añaden también `e7_mezcla_prev` = 0,05 y `e7_prev_config`.

En Hugging Face, la raíz de cada revisión lleva además nuestra ficha (`README.md`) y un NOTICE; no cambian la salida.

**SHA-256** de los ficheros de `ck_100`, tomados de cada variante examinada:

- [golfo-ultra-fin-texto](sha256_e7_ck100.txt): `config.json` `83831c69…`; `modeling_fin_texto.py` `965e0790…`; `modeling_golfo_ultra.py` `ad9a287f…`; `configuration_golfo_ultra.py` `e784cec4…`.
- [golfo-ultra-fin-texto-m](sha256_e7m_ck100.txt): `config.json` `1c8d1331…`; `modeling_fin_texto_mezcla.py` `028e35af…`; `modeling_fin_texto.py` `965e0790…`; `modeling_golfo_ultra.py` `ad9a287f…`; `configuration_golfo_ultra.py` `e784cec4…`.

## Comprobaciones

Todas sobre `ck_100`, con tokens sintéticos `randint(2, 16384)` y antes del examen de cada configuración:

**golfo-ultra-fin-texto** ([identidad](identidad_e7.json), [PR #149](pr149_e7.json), [sonda](sonda_e7.json)):
- módulo apagado frente a la base: 1,9e−6 en log-p y 4,2e−9 en p, el mismo ruido que la base contra sí misma (1,9e−6 en log-p). No sale 0,0 exacto, así que pasa por la vía de respaldo del prerregistro: como mucho 4 veces ese ruido, ≤ 1e-5 en log-p y ≤ 1e-6 en p;
- dominancia: la ganancia mínima de un objetivo es 0,0 nats, así que ninguno baja;
- rama frente a la misma cuenta en float64: 1,5e−7 en p, 2,3e−6 en log-p y |logsumexp| 4,8e−7;
- PR #149: futuro 0,0 y lote 9,5e−6 (0,0 y 9,5e−6 en la base); logsumexp 4,8e−7;
- sonda de memoria: lote 4, pico 16,7 GiB.

**golfo-ultra-fin-texto-m** ([identidad](identidad_e7m.json), [PR #149](pr149_e7m.json), [sonda](sonda_e7m.json)):
- α = 0 frente a su eslabón sin mezcla: 1,9e−6 en log-p y 5,6e−9 en p, el mismo ruido que la base contra sí misma (1,9e−6 en log-p). No sale 0,0 exacto, así que pasa por la vía de respaldo del prerregistro: como mucho 4 veces ese ruido, ≤ 1e-5 en log-p y ≤ 1e-6 en p;
- rama frente a la misma cuenta en float64: 2,4e−7 en p, 3,2e−6 en log-p y |logsumexp| 7,2e−7;
- PR #149: futuro 0,0 y lote 9,5e−6 (0,0 y 9,5e−6 en la base); logsumexp 4,8e−7;
- sonda de memoria: lote 4, pico 29,1 GiB.

**Huellas:** las de los pesos y del shard, contra el Hub. Además, cada `.py` que cargó cada proceso, en su `HF_MODULES_CACHE`, es igual al de su variante.

## Cómputo

Se parte de los FLOPs que declara la base. Se suma cada pasada de las comprobaciones, cada una cobrada como una fila completa de 1.000 tokens a max(lo medido con `FlopCounterMode`; la tarifa). La tarifa cubre la fila de 6 rutas, que son 6 × 1,666e11 en la auditoría de cada autor, más la ruta única de `ck_075` en las `-m`. El examen es inferencia y no se cuenta. Las comprobaciones usan tokens sintéticos, así que los tokens y las filas repetidas son los de la base.

| Configuración | FLOPs de la base | Filas | Tarifa por fila | Añadido | Total | `ck_075` |
|---|---:|---:|---:|---:|---:|---:|
| golfo-ultra-fin-texto | 298.396.133.621.036.076 | 51 | 1.040.000.000.000 | 53.040.000.000.000 | 298.449.173.621.036.076 | 74,632 % |
| golfo-ultra-fin-texto-m | 298.396.133.621.036.076 | 34 (+ las 51 de E7) | 1.240.000.000.000 | 95.200.000.000.000 | 298.491.333.621.036.076 | 74,621 % |

- Todos los totales quedan por debajo de 3e17, y `ck_010` a `ck_075` siguen redondeando a 10/25/50/75.
- En las `-m`, «Añadido» suma sus comprobaciones y las de su eslabón sin mezcla (51 filas a 1,04e12).
- **Parámetros:** los de la base. En las `-m` se suman los totales de `ck_075`, como hizo la #329 con su mezcla, y los activos siguen siendo los de la base (activos por token durante el entrenamiento, que no cambia):
  - #335: 2.887.926.150 totales y 51.073.672 activos; con la mezcla, 5.775.852.300 totales.

## Prerregistro

[preregistro_e7.md](preregistro_e7.md) se escribió antes de cualquier examen. Su SHA-256 (`77b594be…642c`) se publicó a las 16:42:46 UTC del 1-ene en la rama [`sello/e7`](https://github.com/Neorichi/parametro-golfo/commits/sello/e7) del fork. Así quedaba sellado sin enseñar la idea. Las enmiendas se sellaron del mismo modo, cada una en su commit:

| Enmienda | Sellada (UTC) | Qué fija | Qué se conocía |
|---|---|---|---|
| [1](enmienda1_e7.md) | 16:48:56 | Una sola RTX A6000 y x0 antes que E7: la máquina de 2× RTX 4090 bajaba de PyPI a 0,3 MB/s y se destruyó sin usarla | ningún examen |
| [2](enmienda2_e7.md) | 17:05:24 | E7+M en carpeta plana, tope de 1e14 por eslabón y huella de cada módulo cargado | ningún examen |
| [3](enmienda3_e7.md) | 17:42:10 | Cómo se aplicaría la contingencia E7-G sobre Brétema v13a (#341/#342) y qué es «BPB oficial» y «nuestra mejor marca» | ningún resultado; x0 en marcha desde las 17:39:37 |
| [4](enmienda4_e7.md) | 17:49:12 | E7G+M, la mezcla sobre v13a, condicionada a E7+M y a E7-G | ningún resultado; x0 en marcha |
| [5](enmienda5_e7.md) | 18:39:51 | E7-G sobre UltraGolfo-v9 (#347/#348), que apareció a las 18:10, y E7V+M | E7 y E7+M; de v9, solo metadatos, config y código (ningún examen ni pasada de red) |
| [6](enmienda6_e7.md) | 19:27:55 | Una hora de decisión más para E7-G, justo después de sellarla, y la publicación en dos PR | E7 y E7+M; de v9, descarga, empaquetado y espejo (ningún examen ni pasada de red) |

Las enmiendas 3, 4 y 5 dicen que se escribieron «hacia» las 17:45, 17:55 y 18:45 UTC; se sellaron antes, a las 17:42:10, 17:49:12 y 18:39:51. Al escribir la 5 ya se conocían E7 y E7+M, pero ningún examen ni ninguna pasada de red de v9. La receta, las puertas y la regla son las de E7 y E7+M, sin cambios.

La enmienda 6 se escribió cuando se decidió publicar ya E7 y E7+M. Con eso la receta quedaba a la vista, y esperar a la primera hora fija (2-ene, 00:00 UTC) dejaba más de cuatro horas para que otro la aplicara antes sobre v9. Añade una hora de decisión justo después de sellarla, con las mismas condiciones, y se selló antes de cualquier pasada de red sobre v9.

**Qué fija:**
- la receta: una sola constante, sin piloto, y la mezcla 0,95·p100 + 0,05·p075 de la #329, con el `ck_075` publicado tal cual (su ruta única);
- las comprobaciones y sus tolerancias;
- un control de la base con tolerancia 1e-5;
- un único examen por configuración, con su regla de envío;
- la contingencia E7-G: a horas fijas (2-ene a las 00, 06, 12 y 18 UTC; 3-ene a las 00, 06 y 12 UTC), aplicar la receta E7 sobre el mejor envío ajeno con base en la #335, o en uno de sus descendientes, que mejore nuestra mejor marca, no penalice ya los ids 0 y 1 y tenga cargador y código legibles. Lleva su propio x0', las mismas puertas, un solo examen y la regla E7' < min(su BPB oficial; x0'). La enmienda 6 añade una hora más, justo después de sellarla.

**Decisión de E7-G (1-ene a las 19:28 UTC, por la enmienda 6):** la mejor candidata era UltraGolfo-v9 (#348, ikergarcia1996), con 0,927032 frente a nuestra mejor marca, 0,933944 (#337). No penaliza los ids 0 y 1, y sus `.py` son los de la #335 byte a byte; su config enciende la rama de logits bigrama, que se leyó entera. Brétema v13a (#342, 0,931313) quedaba por detrás, así que E7' y E7G+M, preparados por las enmiendas 3 y 4, no se examinan. E7V y E7V+M están en marcha desde las 19:28 UTC, y sus resultados irán en otra PR con su carpeta.

## Reproducir

En una GPU de 48 GB, con el código empaquetado en `/root/code_*.tgz` y el entorno en `/root/job_*.env` (`NAME`, `W`, `HF_HOME_E7` y `GPU`):

```bash
bash job_e7.sh && bash job_e7m.sh      # sobre la #335
bash job_e7v.sh && bash job_e7vm.sh    # sobre la #348; sus resultados van en la otra PR
```

Cada trabajo descarga lo que necesita y comprueba cada fichero contra el Hub. Después monta las variantes, mide la memoria, los FLOPs y las cuentas, y hace la identidad y la prueba de la #149. Después examina una sola vez el control (en `job_e7.sh` y `job_e7v.sh`) y la variante. Los registros están en `registro_*.log`.

Entorno: el de la enmienda 1, con torch 2.16.0+cu132, transformers 4.57.6, lm-eval 0.4.13 y datasets 4.4.2. La lista completa está en [pip_freeze.txt](pip_freeze.txt). El clon oficial está en `fdea74b`, con la tarea del examen igual que en `main`. Los trabajos solo instalan su entorno (el del prerregistro, torch 2.11.0+cu128) si no existe `/root/ENTORNO_OK`. En la A6000 ya existía, así que para repetir este mismo entorno hay que instalar antes `pip_freeze.txt` y crear ese fichero.

La prueba en CPU de los dos módulos ([test_fin_texto_cpu.py](test_fin_texto_cpu.py) y [test_fin_texto_mezcla_cpu.py](test_fin_texto_mezcla_cpu.py)) se hizo antes de usar cada módulo en GPU, con un GolfoUltra de juguete cargado por `AutoModelForCausalLM` y `trust_remote_code`.

## Créditos

- **ikergarcia1996:** GolfoUltra v8 (#334/#335) y UltraGolfo-v9 (#347/#348), con todo su código y sus pesos.
- **FranciscoAndreo:** la penalización finita de los símbolos especiales (#325, `lectura.py:113-116`).
- **Greg3001:** la mezcla con `ck_075` de llull-v6 (#329).
- **CalvoSeko:** la idea de mezclar en probabilidad con el corte anterior (#288/#289), que recoge la #329.
- **rubenfb23:** Brétema v13a (#341/#342), para la que se preparó la contingencia E7-G.

Las bases no traen NOTICE; el nuestro ([NOTICE](NOTICE)) las cita. Licencia: Apache-2.0.
