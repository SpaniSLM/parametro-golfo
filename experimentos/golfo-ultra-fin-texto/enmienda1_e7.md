# Enmienda 1 al prerregistro de golfo-ultra-fin-texto

Escrita el 1-ene-2027 después de las 16:47:36 UTC, antes de cualquier examen (ni x0, ni E7, ni E7+M) y antes de cualquier pasada de red de E7.

- **Sobre qué va:** el prerregistro (`preregistro_e7.md`, SHA-256 `77b594be2a2679812c071994c01c5b515e3a867ec2bab45204512fafc7e5642c`, sellado a las 16:42:46 UTC en la rama `sello/e7`).
- **Qué cambia:** solo la máquina, el entorno y el orden de los exámenes.
- **Qué no cambia:** la receta, las puertas, las reglas de envío, las cuentas y la contingencia.

## Motivo, técnico

La máquina de 2× RTX 4090 de 48 GB (Vast 69415803) bajaba de PyPI a 0,33 MB/s y de download.pytorch.org a 0,6 MB/s, así que el entorno no se podía instalar en un tiempo razonable. Se destruyó a las 16:47:36 UTC sin ejecutar ninguna pasada de red.

## Cambios

- **Máquina:** la RTX A6000 de 48 GB (Vast 69363371), en la que corrieron E3 y E5F.
  - Tiene 51,5e9 B, así que las tablas van a la GPU y se trocea de 8 en 8: es el mismo camino.
  - Empieza cuando termine allí el examen de E5F.
- **Entorno, el de esa máquina:**
  - torch 2.16.0+cu132, transformers 4.57.6, lm-eval 0.4.13, datasets 4.4.2 y huggingface_hub 0.36.2;
  - el clon oficial está en `fdea74b`, con la tarea del examen igual que en `main` (`f44b1cd`).
  - Lo demás sigue igual: FP32, `prefix_token_id=1`, `max_length=1000`, `HF_HUB_OFFLINE=1` y un `HF_MODULES_CACHE` por proceso.
- **Orden, en la única GPU:**
  1. la sonda y las puertas de E7;
  2. x0;
  3. E7;
  4. si E7 cumple su regla, las puertas de E7+M;
  5. E7+M.

  x0 va antes que E7 para que, si saliera fuera de tolerancia, el entorno se corrija antes del único examen de E7.
- **Lote:** sigue la regla de la sonda, y x0 y E7 usan el mismo.
