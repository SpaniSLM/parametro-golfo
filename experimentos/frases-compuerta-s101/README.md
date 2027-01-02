# Minigolfo con recuperación de frases y una compuerta de 483 parámetros

El corte final obtuvo **0,940892941492 BPB** en la prueba pública v1.2. La [base de pablosanchezcontento-afk, PR 267](https://github.com/cervanteslabs/parametro-golfo/pull/267), obtuvo 0,942923329273. La diferencia es de −0,00203039 BPB con una semilla. Cada predicción usa una sola red. El equipo de la competición aún debe reproducir el resultado y revisar el orden de las dos lecturas adicionales.

| Corte | Base | Con frases, pares y compuerta según el corte | Filas del índice | Ajuste adicional |
|---|---:|---:|---:|---|
| [10 %](results_ck_010.json) | 1,176361 | 1,172450 | 76.480 | Regla fija |
| [25 %](results_ck_025.json) | 1,048864 | 1,046559 | 191.232 | Regla fija |
| [50 %](results_ck_050.json) | 0,990330 | 0,987607 | 382.464 | Primer tramo |
| [75 %](results_ck_075.json) | 0,959456 | 0,957218 | 500.000 | Ambos tramos |
| [100 %](results_ck_100.json) | 0,942923 | 0,940893 | 500.000 | Ambos tramos |

| Lengua | Documentos | Peso | BPB final |
|---|---:|---:|---:|
| Castellano | 159 | 40 % | 0,859738 |
| Catalán | 117 | 20 % | 0,933126 |
| Gallego | 138 | 20 % | 0,988860 |
| Euskera | 186 | 20 % | 1,063003 |

## Qué cambia

La [base](https://huggingface.co/Pablosc528/minigolfo-moe128-memoria-conjunta-s101/tree/b5e20944bd8478e69000e213cde74d63394693f4) conserva sus pesos y su memoria de n-gramas. A partir de cuatro tokens consecutivos se buscan hasta 96 posiciones de entrenamiento. Se comparan los tokens, hasta una longitud de 32, y se cuentan las continuaciones de las coincidencias más largas. La confianza aumenta cuando la red asignó poca probabilidad al prefijo observado. El historial de aciertos solo incluye predicciones cuyo desenlace ya es visible.

La compuerta usa 16 rasgos, una capa de 24 unidades con SiLU y tres salidas. Ajusta la temperatura, la probabilidad de repetir tokens del documento y el peso de las coincidencias. Después se restan 7 unidades de logaritmo a los pares incompatibles con las fusiones BPE que nunca se observaron en el prefijo de entrenamiento. Se vuelve a normalizar. Los ficheros `pair-check-ck_*.json` recogen las comprobaciones de causalidad y normalización de cada exportación.

Con la regla de frases sola, el último corte dio 0,942019. La diferencia adicional de aproximadamente −0,001126 combina la compuerta y el ajuste por pares. Esta comparación no permite atribuirla a uno de los dos cambios. Se evaluaron varias propuestas en la misma prueba pública. Eso limita la independencia de la comparación.

## Datos y coste

La [receta de origen](https://github.com/pablosanchezcontento-afk/parametro-golfo/tree/c3fd58b42604005d4b19198d71dbe009dbf0238c/experimentos/moe128-memoria-conjunta) usó 764.992 filas en orden, incluidas 264.992 repetidas desde la primera. El dataset es `rubenfb23/parametro-golfo-train` en la revisión `afaac338583a34e7437504a26f2bfb12f7424285`. La ventana de entrenamiento y evaluación es de 1.000 tokens. El examen no interviene en el ajuste ni en la selección de filas.

**Punto que debe revisar la organización.** Con los cortes del 25 % y del 50 % congelados se leyeron las 1.024 filas siguientes a cada uno, de la 191.232 a la 192.255 y de la 382.464 a la 383.487, numeradas desde cero. Se hicieron dos lecturas independientes en orden, sin reiniciar en la fila cero. Contamos las 2.048 filas como repeticiones adicionales. El total asciende a 767.040.000 objetivos, 500.000 filas distintas y 267.040 repetidas. La admisión depende de cómo se aplique a esta calibración la regla sobre repeticiones.

El ajuste conserva el optimizador y la media móvil entre tramos. Usó la semilla 101, AdamW con tasa 0,004 y decaimiento 0,01, lote de dos filas, recorte de gradiente a 0,1 y peso de actualización de la media móvil de 0,02. En una RTX 4090 tardó 408,87 s con un pico de 15,06 GiB. La [ficha de la base](https://github.com/cervanteslabs/parametro-golfo/pull/268) declara 1,0583 h de B200 y 77,9 GB. La ficha de este envío suma las horas de ambos entrenamientos y calcula el rendimiento medio sobre ese tiempo.

La estimación es **299.739.396.202.752.000 FLOPs**. A los 299.122.242.231.552.000 de la base se suman 300 millones por cada uno de los 2.048.000 objetivos adicionales para la pasada de la red congelada y el ajuste, más una reserva de 6 × 600 × 764.992.000. Es una estimación con margen, sin medición directa de las pasadas adicionales. Se excluyen la indexación entera, las comparaciones de desarrollo sin entrenamiento y la evaluación. Esta cuenta sustituye a `estimated_bound` en los dos registros de ajuste, que redondeaban el coste de la base.

Los 714.229.406 parámetros de la red más 483 de la compuerta suman 714.229.889, con 65.169.409 activos. Los 483 valores están en `config.json`. El contador de tensores del verificador también suma las tablas enteras fijas de la base y puede mostrar un aviso.

## Reproducir la medición

Los [cinco cortes de Hugging Face](https://huggingface.co/calvoseko/minigolfo-frases-compuerta-s101/tree/0e4ca9cbc8262019cdfe802761550058a1fb56ed) conservan los pesos, configuraciones y tokenizador usados al evaluar. Para evitar redistribuir el corpus, `prepare_hub.py` adapta la carga. En la primera inferencia reconstruye cuatro tablas en CPU y comprueba su SHA-256 contra el segundo fichero safetensors original. Solo usa la primera partición del dataset oficial. Si falta en caché, la descarga sin credenciales. Se recomienda un proceso, al menos 32 GB de RAM y una GPU de 24 GB. El [entorno de medición](environment.json) usó Python 3.12 y FP32.

Desde la raíz, tras revisar el código personalizado en la revisión fijada, ejecuta el verificador en la rama del envío formal. Para comprobar solo el último corte, omite `--todos`.

```bash
python -m pip install 'lm_eval[hf]==0.4.13' 'transformers==4.57.6' 'datasets<4.5' 'huggingface_hub==0.36.2' 'numpy==2.3.5' 'pyarrow==27.0.0' safetensors
python leaderboard/verificar.py leaderboard/envios/2026-S53/frases-compuerta-s101 --codigo-revisado --todos --lote 2
```

El verificador sustituye el tokenizador por el oficial y usa `prefix_token_id=1`. Para repetir la prueba con la exportación original de dos ficheros, vuelve a la rama del código. El primer bloque reconstruye la receta con el tokenizador del proyecto, el código y las cinco configuraciones públicas. Verifica los resultados y las huellas de ambas medias móviles sin ejecutar el modelo. Los dos archivos `historial-ck_*.json` contienen las pérdidas y la norma del gradiente de cada paso. No incluyen pesos ni ejemplos de entrenamiento.

```bash
EXP=experimentos/frases-compuerta-s101
D=resultados/frases-s101
python "$EXP/assemble.py" --out "$D/kit"
python "$EXP/verify_release.py" --kit "$D/kit" --results "$EXP"
python "$EXP/prepare_hub.py" --kit "$D/kit" --out "$D/hub"
python "$EXP/test_hub.py" --kit "$D/kit" --hub "$D/hub"
```

El segundo bloque reconstruye y evalúa el último corte con el código original. Deja unos 20 GB libres para el modelo y las descargas. Tras descargar y comprobar los archivos puedes usar `HF_HUB_OFFLINE=1`.

```bash
python "$D/kit/rebuild.py" --cut ck_100 --out "$D/modelos"
python "$EXP/verify_release.py" --kit "$D/kit" --results "$EXP" --models "$D/modelos" --cut ck_100
lm_eval --model hf --model_args pretrained="$D/modelos/ck_100",trust_remote_code=True,prefix_token_id=1,dtype=float32 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size 2 --output_path "$D/examen-100"
python evals/bpb_heldout/tools/bpb_ponderado.py "$D/examen-100"
```

Para repetir el entrenamiento adicional usa los cortes originales del 25 % y del 50 %. [La guía de auditoría](AUDIT.md) explica cómo comparar las dos medias móviles.

```bash
python "$D/kit/rebuild.py" --cut ck_025 --out "$D/modelos"
python "$D/kit/rebuild.py" --cut ck_050 --out "$D/modelos"
python "$EXP/fit_gate.py" --kit "$D/kit" --models "$D/modelos" --out "$D/reajuste"
```

## Atribuciones

La red procede de pablosanchezcontento-afk (PR 267), sobre el trabajo de Neorichi (PR 212) e Iznardo (PR 193). La búsqueda de frases parte de la idea de [Baciyelmo v2 de fj-blanco](https://github.com/cervanteslabs/parametro-golfo/pull/265). El [aviso de atribución](NOTICE) conserva los créditos de la base bajo Apache 2.0.
