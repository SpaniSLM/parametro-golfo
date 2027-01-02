# Enmienda 3 al prerregistro de golfo-ultra-fin-texto

Escrita el 1-ene-2027 hacia las 17:45 UTC. En ese momento:
- E7 ha pasado las comprobaciones previas: sonda (lote 4), cuentas, identidad y PR #149;
- el examen x0 lleva corriendo desde las 17:39:37 UTC y no se conoce su resultado;
- no se conoce ningún resultado de examen de E7 ni de E7+M;
- de E7-G solo se han hecho descargas y empaquetado, sin ninguna pasada de red.

Se aplica sobre el prerregistro (`preregistro_e7.md`, SHA-256 `77b594be…642c`) y las enmiendas 1 (`588cc0c1…fe7b`) y 2 (`a3ebadc7…b199`).

**Qué cambia:**
- se fija cómo se ejecutaría la contingencia E7-G si la candidata es Brétema v13a;
- se aclara qué se entiende por «BPB oficial» y por «nuestra mejor marca».

**Qué no cambia:**
- E7 y E7+M;
- la receta: ln 256 restado a los ids 0 y 1 al final, renormalizado, con el mismo módulo `modeling_fin_texto.py` (SHA-256 `965e0790…1176`);
- las puertas, las reglas de envío y las horas de decisión.

## 1. La candidata y cuándo se aplica

**Brétema v13a** (rubenfb23, #341 de código y #342 de envío), con base #335. Se abrió a las 17:13 UTC:
- **Pesos:** `rubenfb23/bretema-v13a-minigolfo-s101@c4f0a5b067b5102bad52c47cfda95ad5b4355e80`.
- **Código:** `cervanteslabs/parametro-golfo@6d1d24c57200f23e1b0cc07cfa5d3d78f942f53d`, en `experimentos/bretema-v13a`.
- **BPB de su envío:** 0,9313125058963346. La ficha del bot de las 17:16 UTC lo da como «Completo» y «Marca líder».

**Se ha leído su código.** Solo cambia dos ficheros de `ck_100`:
- `config.json`: añade `bretema_v13a: true`;
- `modeling_golfo_ultra.py`: añade la ruta `grad4` en `route_pick` y una 7.ª lectura, mezclada al 30 % con las seis rutas, cuando `posthoc_rutas_mode` = `"rutas6"`.

La salida final es `out − logsumexp(out)`, así que **no penaliza ya los ids 0 y 1**. El cargador y el código son legibles.

**Definiciones:**
- **BPB oficial:** el de `ck_100` en su envío, cuando el envío está en `LEADERBOARD.md` o la ficha del bot lo da como «Completo».
- **Nuestra mejor marca:** nuestro mejor BPB en `LEADERBOARD.md` en esa hora.

**En cada hora fija** se comprueban las tres condiciones sobre todos los envíos con base en la #335 o en uno de sus descendientes.
- Si el mejor es v13a, se aplica lo que fija esta enmienda.
- Si el mejor es otro, esta implementación no vale. Antes de hacer cualquier pasada se escribe y se sella otra enmienda.
- Si en una hora no se cumplen las condiciones, se vuelve a mirar en la siguiente hora fija.

## 2. Cómo se monta su `ck_100` (`descarga_v13a.py`)

**Sus dos ficheros propios** se bajan de su revisión fija. Se comprueban contra el Hub (tamaño y SHA-1 de blob) y contra el SHA-256 que se leyó al revisarlos:
- `config.json`: `d6f38b3a…7795`;
- `modeling_golfo_ultra.py`: `1306815b…8c8c`.

**Los otros cinco ficheros de `ck_100`** son los de la #335 byte a byte, según los metadatos del Hub de las dos revisiones: tamaño, SHA-256 de LFS y SHA-1 de blob.
- Se enlazan a nuestra copia comprobada de la #335 (`/vol/e7/base/ck_100`), cuyo SHA-256 ya comprobó `descarga_gu.py`.
- v13a no cambia `ck_010` a `ck_075`. Si se publica, se reflejan byte a byte.

## 3. Variantes (`empaqueta_e7g.py`)

- **e7:** el `ck_100` de v13a, con `auto_map` apuntando a `modeling_fin_texto.GolfoUltraFinTexto`, `e7_pen_especiales` = ln 256 y `e7_receta`.
- **apagado:** igual, pero sin `e7_pen_especiales`. Es el forward publicado de v13a.

El script comprueba, antes de escribir nada:
- `bretema_v13a` = true y `posthoc_rutas_mode` = `"rutas6"`;
- bos 0 y eos 1;
- el SHA-256 de los dos `.py` de v13a y el de nuestro módulo.

Se preparó en la A6000 a las 17:18 UTC: VARIANTES_OK, con el `config.json` de e7 en SHA-256 `4de31006…d811`.

## 4. Puertas, exámenes y regla (`job_e7g.sh`)

**Es el trabajo de E7 (`job_e7.sh`)** con estos cambios:
- la carpeta `/vol/e7g`;
- `OFICIAL` = 0,9313125058963346;
- `descarga_v13a.py`, `empaqueta_e7g.py` y `cuentas_e7g.py`.

Las puertas y sus tolerancias son las mismas: identidad con `compara_identidad_e7.py`, huella de cada módulo cargado, PR #149 y cuentas.

**x0':**
- es el `ck_100` de v13a tal cual, con los mismos `model_args` y el mismo lote que E7';
- debe cumplir |x0' − 0,9313125058963346| ≤ 1e-5;
- si se sale, se corrige el entorno y se repite x0' una vez.

**E7'** tiene un solo examen. **Regla:** E7' < min(0,9313125058963346; x0').

**Nota sobre el entorno:**
- v13a se examinó en una RTX 3090 de 24 GB, con lote 1. En ella las tablas van a la CPU y se trocea de 1 en 1.
- En la A6000 van a la GPU y se trocea de 8 en 8, como en la H200 de la #335.
- El control de la #335 que hizo rubenfb23 en su 3090 dio 0,9313746839, frente al oficial de 0,9313707877. La diferencia es de 3,9e-6 y la tolerancia de 1e-5 la cubre.

## 5. Cuentas (`cuentas_e7g.py`)

- **Base:** los FLOPs que declara la #342, que son los de la #335: 298.396.133.621.036.076.
- **C** = 51 filas × max(lo medido; 1,17e12).
  - 1,17e12 está por encima de 7 × 166.648.992.922 = 1,1665e12, porque son siete lecturas.
  - Previsto: C = 5,967e13 y un total de 298.455.803.621.036.076, por debajo de 3e17. `ck_075` queda en ≈ 74,63 %.
- **Tokens** 786.176.000 y `filas_repetidas` 286.176, como en la #342.
- **Parámetros:** los de la #342.

## 6. Máquina y orden

**La misma A6000 (Vast 69363371)**, después de E7 y de E7+M (si E7+M se examina), en serie.

Si en la hora de decisión la cola de la A6000 no va a terminar en 6 h, se puede alquilar otra GPU con al menos 40e9 B:
- las tablas van a la GPU, así que es el mismo camino;
- x0' se hace en esa misma máquina, así que la comparación sigue siendo pareada;
- el entorno debe tener las mismas versiones de torch, transformers, lm-eval y datasets que la enmienda 1, y el mismo clon.

## 7. Envío y créditos

**Envío:**
- E7, E7+M y E7' son envíos distintos, cada uno con su base y su regla. Se envía cada uno que cumpla la suya.
- Base de E7': la #342.
- Si se publica, el repo de pesos refleja el de v13a byte a byte y cambia solo `ck_100/config.json` y `ck_100/modeling_fin_texto.py`, como en E7.

**Créditos:**
- rubenfb23: Brétema v13a (#341/#342);
- ikergarcia1996: GolfoUltra v8 (#334/#335);
- FranciscoAndreo: la penalización de `<bos>`/`<eos>` (#325).
