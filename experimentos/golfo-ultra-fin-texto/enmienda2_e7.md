# Enmienda 2 al prerregistro de golfo-ultra-fin-texto

Escrita el 1-ene-2027 hacia las 17:05 UTC. En ese momento:
- no se ha hecho ningún examen: ni x0, ni E7, ni E7+M;
- no se ha hecho ninguna pasada de red de E7 ni de E7+M.

Se aplica sobre el prerregistro (`preregistro_e7.md`, SHA-256 `77b594be…642c`) y sobre la enmienda 1 (SHA-256 `588cc0c1…fe7b`).

**Qué cambia:** el empaquetado de E7+M, y se aclaran dos puntos de ejecución.

**Qué no cambia:**
- ninguna receta: ni la operación, ni α = 0,05, ni el orden (primero la mezcla, luego la penalización);
- ninguna puerta ni regla de envío;
- las cuentas por fila.

## 1. E7+M va en una carpeta plana, como la #329

**Motivo.** `leaderboard/verificar.py` solo descarga `{corte}/config.json`, `{corte}/*.safetensors*` y `{corte}/*.py`, y solo cuenta los parámetros de `{corte}/*.safetensors`. Con `ck_100/prev/` no bajaría el `config.json` del `ck_075`, y E7+M no se podría verificar.

**Cambio.** Donde el prerregistro decía «Los ficheros de `ck_075` viajan byte a byte dentro de `ck_100/prev/`», ahora queda así:
- el `model.safetensors` del `ck_075` publicado va byte a byte como `ck_100/prev__model.safetensors` (tamaño 12.447.279.188 B y SHA-256 `f5f23fd6…38a3`);
- su `config.json` va dentro del nuestro, en `e7_prev_config`:
  - es igual dict a dict;
  - el fichero publicado tiene SHA-256 `2aa7d11d…2819`;
  - solo se diferencia del de `ck_100` en `posthoc_rutas_mode` = `"none"`;
- sus dos `.py` son los mismos que los de `ck_100`, con el mismo SHA-256.

**El módulo** es `modeling_fin_texto_mezcla.py` (clase `GolfoUltraFinTextoMezcla`, SHA-256 `028e35af…28ea`):
- es una subclase de `GolfoUltraFinTexto`, que es E7 y no cambia;
- con `e7_mezcla_prev` = 0 es E7 exacto;
- carga el `ck_075` con el `GolfoUltraForCausalLM.from_pretrained` del autor, desde una carpeta temporal que tiene un enlace a `prev__model.safetensors` y su config.

**La prueba en CPU del juguete** (`test_fin_texto_mezcla_cpu.py`) da TODO_OK:
- α = 0 frente a E7: 0,0;
- frente a la cuenta en float64: 1,6e-8 en p y 1,1e-6 en log-p;
- futuro 0 y lote 0;
- lo que baja `verificar.py` da la misma salida que la carpeta local (0,0).

**Los parámetros totales de E7+M** suman los dos safetensors, como hizo la #329 con su mezcla.

## 2. El tope de 1e14 de la puerta 5 es por eslabón

Se aplica a las comprobaciones de cada eslabón por separado:

| Eslabón | Comprobaciones | FLOPs |
|---|---|---|
| E7 | 51 filas | 5,304e13 |
| E7+M | 34 filas a max(lo medido; 1,24e12) | ≈ 4,216e13 |

Aparte:
- el total se sigue comprobando frente a 3e17;
- `ck_075` ≥ 74,5 % se comprueba sobre la suma;
- los cortes siguen redondeando a 10/25/50/75.

## 3. Cómo se comprueba la puerta 1 en el módulo cargado

El módulo «que de verdad se carga» se comprueba así:
- cada `.py` que ha cargado un proceso es la copia que hay en su propio `HF_MODULES_CACHE`;
- esa copia debe tener el mismo SHA-256 que el de su variante;
- se comprueba en cada examen y en las pasadas de identidad.

## Nota: no cambia

El lote sigue la regla de la sonda. El autor examinó la #335 con `--batch_size 4` y los mismos `model_args`: `trust_remote_code=True,dtype=float32,max_length=1000,prefix_token_id=1`.
