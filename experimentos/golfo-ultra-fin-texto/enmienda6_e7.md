# Enmienda 6 al prerregistro de golfo-ultra-fin-texto: una hora de decisión más para E7-G y publicación en dos PR

Escrita el 1-ene-2027 hacia las 19:30 UTC. Se sella como las anteriores, antes de cualquier pasada de red sobre UltraGolfo-v9.

**Qué se conocía al escribirla:**
- sobre la #335, x0, E7 y E7+M; las dos configuraciones cumplen su regla de envío;
- de UltraGolfo-v9, solo lo que permite la enmienda 5 (§7): la descarga, la comprobación contra el Hub, el empaquetado y el espejo privado. Ni un examen ni ninguna otra pasada de red;
- `main` estaba en `912a005` (18:23 UTC), con UltraGolfo-v9 en cabeza, y no había ninguna PR nueva desde la #350.

Se aplica sobre:
- el prerregistro (`preregistro_e7.md`, SHA-256 `77b594be…642c`);
- las enmiendas 1 (`588cc0c1…fe7b`), 2 (`a3ebadc7…b199`), 3 (`2f9543b4…5957`), 4 (`281448a6…dad4`) y 5 (`a1419790…3d9f`).

## Por qué hace falta

El usuario pidió publicar ya E7 y E7+M. Al publicarlos, la receta queda a la vista.

La primera hora fija de E7-G es el 2-ene a las 00:00 UTC. Hasta entonces quedaban unas cuatro horas y media, y en ese tiempo cualquiera podría aplicar la receta a v9 antes que nosotros.

Las horas fijas sirven para no elegir el momento de la decisión según lo que vaya apareciendo. Esta hora se añade antes de cualquier pasada sobre v9, y por una razón que no depende de ningún resultado de v9. Por eso no cambia qué se decide ni cómo.

## 1. Una hora de decisión más

- **Cuándo:** justo después de sellar esta enmienda se hace la comprobación de E7-G.
- **Condiciones:** las mismas del prerregistro y de la enmienda 3 (§1), con las definiciones de esa enmienda. «Nuestra mejor marca» es nuestro mejor BPB en `LEADERBOARD.md` en ese momento.
- **Qué se hace:**
  - si la mejor candidata es UltraGolfo-v9 (#348), se ejecutan E7V y E7V+M tal como fija la enmienda 5;
  - si es otra, se escribe otra enmienda antes de cualquier pasada.
- **Las demás horas fijas no cambian:** 2-ene a las 00:00, 06:00, 12:00 y 18:00 UTC, y 3-ene a las 00:00, 06:00 y 12:00 UTC. En cada una se vuelve a comprobar si hay una candidata nueva.

## 2. Publicación en dos PR de código

- **E7 y E7+M** se publican ya, en `experimentos/golfo-ultra-fin-texto/`. Van con el prerregistro, las seis enmiendas y todos los scripts.
- **E7V y E7V+M**, si se ejecutan, irán en otra PR de código, con su propia carpeta: `experimentos/ultragolfo-v9-fin-texto/`.
  - No pueden ir en la primera PR, porque esta no se puede tocar una vez que sus envíos la enlazan.
  - La carpeta nueva llevará sus resultados y sus comprobaciones. También llevará copias, iguales byte a byte, de los scripts y módulos que usan `job_e7v.sh` y `job_e7vm.sh`.
  - Cada una se envía si cumple su regla, como fija la enmienda 5 (§8).

## 3. Qué no cambia

No cambia nada más:
- la receta;
- las puertas y sus tolerancias;
- el control de cada base;
- el único examen por configuración;
- las reglas de envío;
- la máquina (la A6000, Vast 69363371) y el orden: primero E7V y después E7V+M.
