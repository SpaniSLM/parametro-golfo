# Enmienda 4 al prerregistro de golfo-ultra-fin-texto: E7G+M

Escrita el 1-ene-2027 hacia las 17:55 UTC. En ese momento:
- el examen x0 de E7 está en curso desde las 17:39:37 UTC y no se conoce su resultado;
- no se conoce ningún examen de E7, E7+M ni E7-G;
- de E7G+M no se ha hecho ninguna pasada de red.

Se aplica sobre el prerregistro (`preregistro_e7.md`, SHA-256 `77b594be…642c`) y las enmiendas 1 (`588cc0c1…fe7b`), 2 (`a3ebadc7…b199`) y 3 (`2f9543b4…5957`).

**Qué añade:** una configuración nueva, **E7G+M**. Combina dos piezas que se validan por separado, cada una con su examen prerregistrado:
- la mezcla con `ck_075` de E7+M;
- la base Brétema v13a de E7-G.

Sigue la regla de trabajo del proyecto: «las validadas se combinan después».

**Qué no cambia:** nada de E7, E7+M ni E7-G.

## Receta (fija)

E7G+M es E7+M con Brétema v13a (#341/#342) en lugar de GolfoUltra v8 en `ck_100`:
- **Mezcla:** p = 0,95·p100 + 0,05·p075 en probabilidad.
  - p100 es la salida publicada del `ck_100` de v13a: las seis rutas al 70 % y la ruta gradual al 30 %.
  - p075 es la del `ck_075` publicado de la #335 tal cual. v13a no cambia `ck_075`.
- **Penalización:** después, ln 256 a los ids 0 y 1, y renormalización.
- **Módulo:** el mismo `modeling_fin_texto_mezcla.py` de E7+M, sin cambios (SHA-256 `028e35af…28ea`).
- **Empaquetado:** en carpeta plana, con `empaqueta_e7gm.py`. Es `empaqueta_e7m.py` con los `.py` de v13a en `ck_100`.
  - Comprueba el SHA-256 de los `.py` del `ck_075` de la #335.
  - Comprueba que el config de `ck_100` solo se diferencia del de `ck_075` en `posthoc_rutas_mode` y `bretema_v13a`.
- **Con `e7_mezcla_prev` = 0** es E7' exacto.

El `ck_075` corre dentro de E7G+M con el `modeling_golfo_ultra.py` de v13a:
- su parche solo actúa con `posthoc_rutas_mode` = `"rutas6"` y `bretema_v13a`, y `ck_075` no tiene ninguno de los dos;
- la puerta de la rama lo comprueba frente al `ck_075` publicado, cargado con su propio código (el de la #335).

## Cuándo se hace

Solo si se cumplen las dos condiciones:
1. E7+M cumple su regla (`REGLA_M_CUMPLIDA`);
2. E7-G se aplica sobre v13a, según la enmienda 3, y E7' cumple su regla (`REGLA_CUMPLIDA`).

Si no se cumplen, no se hace. Va después de E7', en la misma GPU y con el mismo entorno (`job_e7gm.sh`).

## Puertas y regla

**Son las de E7+M, con v13a en lugar de la #335:**
- **Identidad:**
  - α = 0 frente a E7': exacto, o como mucho 4 veces el ruido de v13a contra sí misma, con ≤ 1e-5 en log-p y ≤ 1e-6 en p;
  - la rama frente a la misma cuenta en float64, sobre las salidas publicadas del `ck_100` de v13a y del `ck_075` de la #335: ≤ 1e-6 en p, ≤ 1e-5 en log-p y |logsumexp| ≤ 1e-5.
- **Huella** de cada módulo cargado.
- **PR #149**, frente a v13a publicado en la misma prueba de E7-G.
- **Cuentas:** lo añadido ≤ 1e14, el total ≤ 3e17 y `ck_075` ≥ 74,5 %.

**Examen:**
- uno solo;
- con los mismos `model_args` que E7';
- el lote sigue la regla de la sonda, y si es distinto del de E7' se declara.

**Regla:** E7G+M < min(E7'; x0'). x0' es el de E7-G, hecho en la misma máquina y el mismo entorno.

## Cuentas (`cuentas_e7gm.py`)

- **Base:** las de E7', es decir, el `cuentas.json` de E7-G.
- **C_GM** = 34 filas × max(lo medido; 1,37e12) ≈ 4,658e13.
  - Las filas son 18 de identidad, 9 de la PR #149, 2 de medida y 5 de sonda.
  - 1,37e12 cubre las siete lecturas de v13a (1,17e12) más la ruta única de `ck_075` (≤ 2e11).
- **Total previsto:** 298.502.383.621.036.076, por debajo de 3e17. `ck_075` queda en ≈ 74,62 %.
- **Tokens y `filas_repetidas`:** los de la #342.
- **Parámetros:** los de v13a más los de `ck_075`, como hizo la #329 con su mezcla.

## Envío y créditos

**Envío:**
- Base: la #342.
- El repo de pesos refleja el de v13a byte a byte. Solo cambian `ck_100/config.json`, `ck_100/modeling_fin_texto.py` y `ck_100/modeling_fin_texto_mezcla.py`.
- Se añade `ck_100/prev__model.safetensors`, que es el `ck_075` byte a byte.

**Créditos:**
- rubenfb23: Brétema v13a (#341/#342);
- ikergarcia1996: GolfoUltra v8 (#334/#335);
- Greg3001: la mezcla 0,95/0,05 con `ck_075` (#329);
- FranciscoAndreo: la penalización de `<bos>`/`<eos>` (#325).
