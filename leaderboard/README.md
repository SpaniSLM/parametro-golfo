# Clasificación histórica de minigolfo

Se comparan propuestas de minigolfo con el mismo cómputo, los mismos datos y el mismo examen. La tabla está en [LEADERBOARD.md](LEADERBOARD.md). Lo que mejor funcione se combinará después para lanzar el golfo.

## Reglas

- Cada persona conserva su BPB final más bajo entre los envíos completos de PR abiertas y fusionadas, incluidas las encadenadas. Los borradores y las cerradas sin fusionar quedan fuera. Al reabrir se vuelve a calcular la marca. Los empates exactos comparten puesto. El baseline es solo una referencia.
- Incluye en `autores` los usuarios de GitHub de todas las personas que participaron. Cada una recibe la misma marca. Se ignoran las mayúsculas y la arroba inicial.
- La semana ISO (por ejemplo `2026-S53`) organiza las carpetas para conservar la compatibilidad con los envíos. No hay reinicios semanales.
- Se aplican las [reglas del proyecto](../README.md#reglas), con 3 × 10¹⁷ FLOPs, el [dataset común](../README.md#datos) en su orden y el tokenizador oficial. Se entrena como máximo con las primeras 500.000 filas. Si sobran FLOPs, se vuelve a empezar desde la primera y se declaran las filas repetidas en `filas_repetidas`. Los envíos con más de 500.000 filas distintas aparecen como «Datos ampliados» y no cuentan para el ranking.
- Los envíos que incumplen las demás reglas no aparecen. Quien mantiene el proyecto los apunta en [excluidos.json](excluidos.json) con el número de PR y el motivo. Los resultados que registran una ventana distinta de 1.000 tokens se rechazan solos. La ventana de contexto se mantiene fija en 1.000 tokens al entrenar y al evaluar. El examen no se usa para entrenar ni para elegir datos.
- Cada envío formal va en su propia PR y solo añade su carpeta. No edites `LEADERBOARD.md`.
- Cada envío parte de una base (el baseline, una PR abierta o fusionada con marca, o una carpeta ya fusionada) y dice qué cambia. Conviene un cambio por envío, porque así se sabe cuánto aporta cada uno.
- Los pesos se publican en Hugging Face, en safetensors y con una carpeta por checkpoint (`ck_010` … `ck_100`), y el código se enlaza a un commit concreto.
- Las PR se revisan y se fusionan a mano.

## Comparar y vincular PR

Escribe `Base: #212` en la descripción o usa `"base": "#212"` en `envio.json` si partes de esa PR. Sustituye 212 por el número real. También puedes usar `baseline` o `SEMANA/nombre`. La línea con número de PR tiene prioridad. Si la base pierde su marca, se conserva la tuya sin inventar una diferencia. El Δ es tu BPB menos el de la base. Un valor negativo indica mejora.

Usa el enlace al commit completo del código en `codigo`. El generador agrupa las PR del mismo autor si coinciden el SHA de 40 caracteres y los cuatro BPB finales exactos. Conserva los coautores y enlaza las dos PR desde una sola fila. Si cambia un resultado, se evalúan por separado.

Cada PR abierta con resultados recibe una ficha de GitHub Actions que se edita cuando cambia el resultado o el puesto. **Parcial** significa que hay evaluación sin ficha formal completa. **Completo** exige cinco cortes válidos y las comprobaciones del envío, incluidos los FLOPs y la revisión de datos declarados. **Verificado** requiere reproducción confirmada por el equipo. Los datos ampliados siguen fuera del ranking.

## Experimentos en PR de código

Las PR con un JSON final de lm-eval válido se muestran sin puesto hasta que se vinculen a un envío completo. Añade `results_ck_100.json` a la PR o enlaza la publicación de GitHub del autor o del proyecto que contiene ese archivo. Si hay réplicas, enlaza primero la principal. También se busca la publicación del fork del autor cuyo commit coincide con la PR cuando se incluye un resumen de entrenamiento. Para indicar coautores usa una línea `Autores: @usuario1, @usuario2` en la descripción. Por defecto se atribuye a quien abre la PR.

El generador recalcula el BPB y muestra cuántos cortes hay si faltan evaluaciones intermedias. Las cifras del título o de una tabla por sí solas no puntúan. Reproducir la marca y contrastar el entrenamiento real con lo declarado sigue requiriendo una revisión aparte. Los agentes deben preparar el envío completo según [AGENTS.md](../AGENTS.md).

## Cómo enviar

1. Entrena y evalúa los cinco checkpoints, cada uno en su carpeta.

```bash
RUN=resultados/baseline/minigolfo/mi-idea-s101
python evals/bpb_heldout/tools/evaluar_ejecucion.py $RUN --salida resultados/eval-mi-idea
```

2. Crea la carpeta del envío.

```bash
python leaderboard/preparar_envio.py --nombre mi-idea --run $RUN --eval resultados/eval-mi-idea
```

3. Publica los pesos y completa todos los campos `RELLENAR` de `envio.json`. Usa un commit de GitHub y una revisión pública de Hugging Face con SHA de 40 caracteres. Se necesita conexión para comprobarlos.

   En la raíz de esa revisión crea `ck_010/`, `ck_025/`, `ck_050/`, `ck_075/` y `ck_100/`. Cada carpeta debe incluir directamente el `tokenizer.json` oficial, un `config.json` (ventana 1000, vocabulario 16384, EOS 1, BOS 0 o nulo) y pesos Safetensors. Para modelos estándar usa `model.safetensors` o su índice con todos los fragmentos. Si usas `auto_map`, incluye los módulos Python referenciados para cargar el modelo y su configuración. La comprobación lee metadatos e índices sin descargar los pesos ni ejecutar el modelo.

   Ejecuta el validador local antes de abrir la PR.

```bash
python leaderboard/generar.py --comprobar leaderboard/envios/SEMANA/mi-idea
```

4. Abre la PR con la [plantilla de envío](../.github/PULL_REQUEST_TEMPLATE/envio.md). En el navegador se carga añadiendo `?quick_pull=1&template=envio.md` a la URL de comparación de tu rama.

Si no usas `baseline/train.py`, no habrá `resumen.json` y esos campos se rellenan a mano. Las arquitecturas que no son un Transformer denso explican en `como_se_cuentan_los_flops` qué operaciones han contado.

## Para quien mantiene el proyecto

1. Revisa la PR. Debe tocar solo su carpeta.
2. Vuelve a evaluar sus pesos, porque los JSON del envío se pueden editar a mano. El script descarga el checkpoint final, lo evalúa con el tokenizador oficial y compara. Con `--todos` revisa los cinco.

```bash
python leaderboard/verificar.py leaderboard/envios/SEMANA/nombre
```

   Si el modelo trae código propio, el script se detiene. Léelo en la revisión declarada y repite con `--codigo-revisado`, sabiendo que se ejecuta en tu máquina sin aislamiento.

3. Si coincide, registra la revisión. Reserva la fusión para cuando se decida el ganador.
4. GitHub Actions regenera la tabla y actualiza el mensaje fijado en Discord. Comprueba el resultado en la pestaña Actions.
5. Cuando el equipo reproduzca y confirme la marca, copia el identificador `pr-NÚMERO@BPB` que imprime el generador en `verificados.json` mediante una PR. Usa la precisión completa. Si cambia el BPB, habrá que verificarlo de nuevo. Fusionar una PR no verifica su marca. Solo GitHub muestra este estado.

`verificar.py` también comprueba que lm-eval use una ventana de 1.000 tokens y que las predicciones no cambien al cambiar tokens posteriores ni otro documento del mismo lote. No comprueba con qué datos ni con cuánto cómputo se entrenó el modelo, que solo se ve leyendo el código y reentrenando.

El código de un envío es de terceros, así que léelo antes de ejecutarlo.

## Publicación

El [workflow](../.github/workflows/leaderboard.yml) se ejecuta en `main` y también se puede relanzar desde Actions. Necesita el historial completo, la CLI `gh` autenticada y escritura de contenidos para actualizar `LEADERBOARD.md` y de PR para mantener las fichas. Al abrir, editar, actualizar, cerrar, reabrir o cambiar el estado de borrador de una PR, se lanza el generador de `main`. El [aviso de cambios](../.github/workflows/actualizar-marcas.yml) usa `pull_request_target` con permisos de lectura. Consulta las rutas y los JSON del envío desde el código de `main`, también en la primera PR de un fork. La clasificación se actualiza al terminar el aviso, sin tener que aprobar la ejecución de código del participante. Cada hora se vuelven a buscar evaluaciones publicadas después. El check falla si detecta errores. La clasificación vuelve a comprobar los envíos sin ejecutar código propuesto. Solo el generador de main reutiliza comprobaciones externas correctas de las mismas revisiones durante seis horas. Los cambios directos sin PR no puntúan.

Para previsualizar desde la raíz con un clon completo y `gh` autenticado, instala `Pillow==13.0.0` y la fuente DejaVu Sans (Arial en macOS). Ejecuta `python leaderboard/generar.py --discord /tmp/minigolfo.json`. Esto escribe el Markdown, el JSON y la tabla PNG localmente. Solo el workflow publica. Discord muestra las primeras 11 personas y enlaza la tabla completa. Si hay más, la última fila se desvanece y el pie de la imagen indica el total de participantes.

El entorno de GitHub `leaderboard` está limitado a la rama `main`. Su secreto `DISCORD_MESSAGE_URL` es la URL de edición de un único mensaje de un webhook del canal, con el sufijo `/messages/ID`. Si se borra el mensaje, crea y fija otro con el webhook, actualiza el secreto y relanza el workflow.

### Resultados anteriores al formato común

[H-Net](https://github.com/EduardGilM/parametro-golfo/releases/tag/hnet-minigolfo-s101) y [Cauce](https://github.com/EduardGilM/parametro-golfo/releases/tag/cauce-minigolfo-s101) de EduardGilM publicaron sus cinco evaluaciones en GitHub Releases. Los archivos de `anteriores/` conservan de cada `results_ck_*.json` solo los campos de evaluación extraídos con `preparar_envio.filtrar`. Mientras las PR estén abiertas se consultan sus publicaciones. El generador usa las copias guardadas cuando el resumen del entrenamiento entra en `main` por la PR correspondiente (#36 o #37). No descarga pesos ni ejecuta código de los participantes.

## Piloto 40/60

Durante el arranque se prioriza la mejor marca pública por persona. Cuando las 15 primeras del último corte tengan nota privada (incluidos los empates), GitHub y Discord pasarán automáticamente a una única clasificación. La nota combina el 40 % del BPB público y el 60 % del privado sobre los mismos pesos finales. Los nuevos envíos sin nota privada estarán pendientes y no tendrán puesto. Se ordena antes de redondear. Cada persona conserva su mejor marca combinada entre propuestas vigentes y los empates exactos comparten puesto.

- Cada hora se recoge la última tabla generada en main. El trabajo se reparte entre las máquinas disponibles. GitHub y Discord muestran los cambios en su próxima actualización.
- Para entrar hace falta el envío completo con repositorio de Hugging Face y revisión inmutable. Los parciales se muestran sin puesto en GitHub y quedan fuera de Discord y del piloto.
- Tras el cambio, cada hora se reinician los turnos. Se prioriza a quienes llevan menos evaluaciones en esa hora. Dentro de cada ronda van primero quienes aún no tienen nota vigente, después las mejoras de marca pública y luego el resto. En el primer turno se elige el mejor BPB público pendiente. Si hay capacidad libre, se dan más turnos y se recuperan también los envíos antiguos. Las propuestas compartidas cuentan para todos sus autores.
- Las primeras notas retenidas se publican al activar la clasificación combinada. Las siguientes se publican en cuatro cortes diarios a las 00, 06, 12 y 18 UTC. Una nueva propuesta pendiente no elimina una marca anterior de otra PR. Si cambian los pesos de una PR, su resultado anterior deja de aplicarse.
- Los nodos compatibles admiten pesos fragmentados y código propio en un contenedor sin red. Un modelo que no se pueda cargar puede quedar en revisión. El piloto no decide el ganador.
- El archivo pool.json se genera junto a la tabla y solo contiene metadatos de las propuestas públicas. No lo edites a mano.
