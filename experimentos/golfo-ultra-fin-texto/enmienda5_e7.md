# Enmienda 5 al prerregistro de golfo-ultra-fin-texto: E7-G sobre UltraGolfo-v9 (E7V y E7V+M)

Escrita el 1-ene-2027 hacia las 18:45 UTC. En ese momento:
- se conocen los exámenes de E7 y de E7+M, y los dos cumplen su regla:
  - x0 = 0,9313742101;
  - E7 = 0,9311350867;
  - E7+M = 0,9308285665;
- de E7-G no se ha hecho ninguna pasada de red, ni sobre Brétema v13a ni sobre UltraGolfo-v9;
- de v9 solo se han hecho estas cosas:
  - leer los metadatos del Hub, sus config y su código;
  - empezar un espejo privado de sus pesos públicos en Hugging Face;
  - probar en seco los scripts de empaquetado sobre ficheros vacíos del mismo tamaño.

Se aplica sobre el prerregistro (`preregistro_e7.md`, SHA-256 `77b594be…642c`) y las enmiendas 1 (`588cc0c1…fe7b`), 2 (`a3ebadc7…b199`), 3 (`2f9543b4…5957`) y 4 (`281448a6…dad4`).

**Por qué hace falta.** La enmienda 3 (§1) dice: «si el mejor es otro, esta implementación no vale. Antes de hacer cualquier pasada se escribe y se sella otra enmienda». UltraGolfo-v9 apareció a las 18:10 UTC con un BPB mejor que el de v13a.

**Qué cambia:**
- se fija cómo se ejecuta E7-G si la mejor candidata en una hora fija es UltraGolfo-v9 (E7V);
- se explica por qué v9 cuenta como descendiente de la #335;
- se añade **E7V+M**, que es a v9 lo que E7G+M (enmienda 4) es a v13a, con sus dos condiciones.

**Qué no cambia:**
- E7 y E7+M;
- la receta: ln 256 restado a los ids 0 y 1 al final y renormalizado;
- los módulos `modeling_fin_texto.py` (`965e0790…1176`) y `modeling_fin_texto_mezcla.py` (`028e35af…28ea`);
- las puertas, las tolerancias, las reglas de envío y las horas de decisión;
- las enmiendas 3 y 4, que siguen valiendo si en una hora fija la mejor candidata es v13a.

## 1. La candidata

**UltraGolfo-v9** (ikergarcia1996, #347 de código y #348 de envío). Se abrió a las 18:10 UTC:
- **Pesos:** `Iker/UltraGolfo-v9@f003b871168cd37eb29661634ef011f84589d396`.
- **Código:** `ikergarcia1996/parametro-golfo@a06bb93d63ec33ae65574a2a6de17adb14f2cbd1` (cabeza de la #347), en `experimentos/ultragolfo-v9`.
- **BPB de su envío:** 0,927032058808406, con la fórmula de `pond()` sobre su `bpb/ck_100.json`.
  - La ficha del bot lo da como «Completo» y «Marca líder».
  - Es la 1.ª en `LEADERBOARD.md` (main 912a005, 18:23 UTC).

**Por qué cuenta como «con base en la #335, o en uno de sus descendientes»:**
- Declara base «baseline» porque reentrena la red desde cero. Aun así es la misma familia:
  - Su autor describe la red así en la #350, el envío hermano con los mismos pesos de red: «GolfoUltra v8 con una matriz aprendida de logits bigrama y algo más de regularización».
  - En sus cinco cortes, `modeling_golfo_ultra.py` y `configuration_golfo_ultra.py` son los de la #335 byte a byte: SHA-256 `ad9a287f…1772` y `e784cec4…1dbe`, con el mismo SHA-1 de blob en los cinco cortes. El tokenizador también es el mismo.
  - El config de `ck_100` solo se diferencia del de la #335 en `use_bigram_logits: true`.
- La receta envuelve `GolfoUltraForCausalLM`, así que se aplica sin cambiar nada.
- Esa es la razón de la condición del prerregistro.

**Las tres condiciones, hoy:**
- **Su BPB oficial es mejor que nuestra mejor marca** (0,933944, #337 en `LEADERBOARD.md`). Las definiciones de BPB oficial y de nuestra mejor marca son las de la enmienda 3.
- **No penaliza ya los ids 0 y 1.**
  - El código es el de la #335, que se revisó para E7.
  - La única rama nueva que enciende v9 es `use_bigram_logits`: suma `2·sigmoid(bigram_gate(h))·bigram_logits[ids[t]]` a los logits, antes de la normalización, y no trata aparte los ids 0 y 1.
- **El cargador y el código son legibles:** son los mismos `.py` de la #335, y se ha leído la rama bigrama.

**En cada hora fija** se comprueban las condiciones como dice la enmienda 3 (§1):
- si la mejor candidata es v9, se aplica esta enmienda;
- si es v13a, las enmiendas 3 y 4;
- si es otra, otra enmienda antes de cualquier pasada.

## 2. Montaje (`descarga_v9.py`)

- Es `descarga_gu.py` con el repo y la revisión de v9.
- Baja `ck_100`, y `ck_075` para E7V+M, y el shard de entreno que lee `restore_prefix`.
- Comprueba cada fichero contra el Hub: tamaño y SHA-256 de LFS, o SHA-1 de blob.
- Comprueba también el SHA-256 de los dos `.py`.
- Todo va en `/vol/e7v`, en la A6000.

## 3. Variantes (`empaqueta_e7v.py`)

- **e7:** el `ck_100` de v9, con `auto_map` apuntando a `modeling_fin_texto.GolfoUltraFinTexto`, `e7_pen_especiales` = ln 256 y `e7_receta`.
- **apagado:** igual, pero sin `e7_pen_especiales`. Es el forward publicado de v9.

El script comprueba, antes de escribir nada:
- `use_bigram_logits` = true y `posthoc_rutas_mode` = `"rutas6"`;
- bos 0 y eos 1;
- el SHA-256 de los dos `.py` de v9 y el de nuestro módulo.

## 4. Puertas, exámenes y regla de E7V (`job_e7v.sh`)

**Es el trabajo de E7 (`job_e7.sh`)** con estos cambios:
- la carpeta `/vol/e7v`;
- `OFICIAL` = 0,927032058808406;
- `descarga_v9.py`, `empaqueta_e7v.py` y `cuentas_e7v.py`.

Las puertas y sus tolerancias son las de E7: identidad con `compara_identidad_e7.py`, huella de cada módulo cargado, PR #149 y cuentas.

**x0v:**
- es el `ck_100` de v9 tal cual, con los mismos `model_args` y el mismo lote que E7V;
- debe cumplir |x0v − 0,927032058808406| ≤ 1e-5;
- si se sale, se corrige el entorno y se repite x0v una vez.

**E7V** tiene un solo examen. **Regla:** E7V < min(0,927032058808406; x0v).

**Entorno:** v9 se examinó en una H200 con lote 4, según la ficha de sus pesos. En la A6000 las tablas van a la GPU (≥ 40e9 B), igual que en la H200.

## 5. Cuentas de E7V (`cuentas_e7v.py`)

- **Base:** los FLOPs que declara la #348, 298.410.596.479.252.882.
- **C** = 51 filas × max(lo medido; 1,04e12). Son las mismas filas que en E7.
  - 1,04e12 está por encima de 6 × 166.650.375.322 = 999.902.251.932.
  - 166.650.375.322 es el coste que declara el autor para una pasada de fila con la red congelada: 1.365.199.874.637.824 entre 8.192 pasadas.
- **Previsto:** C = 5,304e13 y un total de 298.463.636.479.252.882, por debajo de 3e17.
- **Cortes:** se toman los pasos de la #348, es decir, 1.225, 3.062, 6.124 y 9.185 de 12.247.
  - Se calculan sobre el subtotal de la red, 296.997.263.998.575.571.
  - `ck_075` pasa de 74,64 % a ≈ 74,63 %. Los demás redondean a 10/25/50.
- **Tokens** 785.856.000 y `filas_repetidas` 285.856, como en la #348.
- **Parámetros:** los de la #348, 3.156.362.183 totales y 51.074.248 activos.

## 6. E7V+M (`job_e7vm.sh`, `empaqueta_e7vm.py`, `cuentas_e7vm.py`)

**Receta (fija):**
- p = 0,95·p100 + 0,05·p075 en probabilidad:
  - p100 es la salida publicada del `ck_100` de v9;
  - p075 es la del `ck_075` publicado de v9 tal cual;
- después, ln 256 a los ids 0 y 1 y renormalización;
- con el mismo módulo `modeling_fin_texto_mezcla.py`, en carpeta plana.

**Por qué el `ck_075` de v9:**
- la mezcla de la #329 y la de E7+M usan el `ck_075` del mismo entrenamiento;
- v9 publica el suyo, con el mismo código y un config que solo se diferencia del de `ck_100` en `posthoc_rutas_mode`.

**Nota:** el `ck_100` de v9 ya interpola en los pesos sus medias móviles de `ck_100` y `ck_075` (0,8/0,2). La mezcla de aquí es otra cosa: se hace en probabilidad, entre las dos salidas.

**Cuándo se hace.** Solo si se cumplen las dos condiciones:
1. E7+M cumple su regla. Ya se sabe que sí (`REGLA_M_CUMPLIDA`).
2. E7-G se aplica sobre v9 y E7V cumple su regla (`REGLA_CUMPLIDA` en el log de `job_e7v.sh`).

Si no, no se hace. Va después de E7V, en la misma GPU y con el mismo entorno.

**Puertas:** las de E7+M, con v9 en lugar de la #335:
- identidad: α = 0 frente a E7V, y la rama frente a la misma cuenta en float64;
- huella de cada módulo cargado;
- PR #149, frente a v9 publicado, en la misma prueba de E7V;
- cuentas.

**Examen:** uno solo, con los mismos `model_args`. El lote sigue la regla de la sonda, y si es distinto del de E7V se declara.

**Regla:** E7V+M < min(E7V; x0v).

**Cuentas:**
- C_VM = 34 filas × max(lo medido; 1,24e12) = 4,216e13. Son las mismas filas que en E7+M.
- Total previsto: 298.505.796.479.252.882.
- `ck_075` queda en ≈ 74,62 %.
- Parámetros: los de v9 más los de su `ck_075`, 6.312.724.366 totales y 102.148.496 activos, como hizo la #329 con su mezcla.

## 7. Máquina y orden

**La misma A6000 (Vast 69363371)**: primero E7V y después E7V+M, en serie.

Las descargas, el empaquetado y el espejo se pueden hacer antes de la hora fija, porque no hacen ninguna pasada de red. Cualquier pasada de red sobre v9 se hace solo después de la hora fija, y solo si se cumplen las condiciones.

## 8. Envío y créditos

**Envío:**
- E7V y E7V+M son envíos distintos, cada uno con su regla, y se envía cada uno que cumpla la suya. Base: la #348.
- Los pesos van en un repo propio (`neorichi/minigolfo-ultragolfo-v9-fin-texto`) que refleja el de v9 byte a byte. Solo cambian:
  - `ck_100/config.json`;
  - `ck_100/modeling_fin_texto.py`;
  - y en E7V+M, además, `ck_100/modeling_fin_texto_mezcla.py` y `ck_100/prev__model.safetensors`, que es el `ck_075` de v9 byte a byte.

**Créditos:**
- ikergarcia1996: UltraGolfo-v9 (#347/#348) y GolfoUltra v8 (#334/#335);
- FranciscoAndreo: la penalización de `<bos>`/`<eos>` (#325);
- Greg3001: la mezcla 0,95/0,05 con `ck_075` (#329), en E7V+M.
