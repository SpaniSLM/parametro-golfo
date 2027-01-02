# Cómo comprobar los cinco cortes del minigolfo

Ejecuta estos comandos desde el directorio de los scripts. `KIT` contiene la receta preparada con `assemble.py`, `RAW` contiene los JSON originales de lm-eval y `LOGS` contiene `gate-ck_025.json` y `gate-ck_050.json`.

## Comprobar la evidencia sin GPU ni red

Con Python 3.12 basta para verificar las huellas SHA-256, los 600 documentos por corte, la versión del examen, el prefijo EOS 1, los pesos de cada idioma y las medias móviles de la compuerta.

```bash
python verify_release.py --kit KIT --results RAW
```

`--archive` y `--fits` son opcionales y se aplican si conservas el ZIP original o los registros completos de un ajuste propio. Para comprobar también los archivos de un modelo reconstruido, añade `--models MODELOS --cut ck_100`. El valor esperado del último corte es **0,940892941492 BPB**. Este paso recalcula la puntuación a partir de los JSON originales. La verificación independiente del modelo requiere volver a ejecutar lm-eval.

## Repetir el ajuste de la compuerta

Usa el entorno del modelo con CUDA y Transformers 4.57.6. Revisa antes el código del kit y el modelo público. El ajuste carga el código original de la base con `trust_remote_code=True` después de comprobar su SHA-256.

```bash
python KIT/rebuild.py --cut ck_025 --out MODELOS
python KIT/rebuild.py --cut ck_050 --out MODELOS
python fit_gate.py --kit KIT --models MODELOS --out NUEVO
```

El programa descarga la primera partición oficial y el código de la base de revisiones fijas. Si ya están en caché, añade `--offline`. También admite `--source modeling_w7ngj.py --shard train-00000-of-00004.parquet` para usar copias locales. `NUEVO` debe ser un directorio que aún no exista.

Con la base congelada, el programa vuelve a leer las filas 191 232 a 192 255 y 382 464 a 383 487 del entrenamiento, en orden y numeradas desde cero. El optimizador AdamW y la media móvil se conservan entre los dos tramos. La semilla es 101. Solo se ajustan 483 parámetros. El programa guarda los dos historiales y muestra la máxima diferencia absoluta respecto a las medias móviles de los cortes publicados. Usa `--require-exact` para exigir una coincidencia exacta. La aritmética de CUDA puede variar entre entornos.

La estimación revisada suma 299 122 242 231 552 000 FLOPs de la base, 2 048 × 1 000 × 300 000 000 de las pasadas adicionales y 6 × 600 × 764 992 000 de la reserva para la compuerta. El total estimado es **299 739 396 202 752 000 FLOPs**. El campo histórico `estimated_bound` de los registros originales usaba la cifra redondeada de la base.

Para comprobar la implementación con datos sintéticos en CPU, ejecuta `GATE_KIT=KIT python test_audit.py -v` con PyTorch, NumPy y PyArrow instalados.
