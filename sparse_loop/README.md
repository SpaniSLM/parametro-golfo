# Sparse Subloops 16 · Minigolfo

Derivado de [Cauce Léxico de EduardGilM](https://github.com/EduardGilM/parametro-golfo/tree/ab20aa9bd5613e848d2ba54f68bcc8bc413c8627/cauce) y [Cauce Subloops](https://github.com/cervanteslabs/parametro-golfo/pull/127), Apache-2.0.

Dos capas de entrada, ABABCDCD y dos de salida. Ancho 640, diez cabezas, FFN ReLU² de 2816. Cada letra central añade un banco de 16 expertos de ancho 512. La ruta top-1 selecciona un experto por token sin descartar tokens y escala su contribución por su probabilidad softmax. La pérdida añade 0,01 veces el balance de carga medio sobre las ocho llamadas. Los recuentos del microlote no intervienen en los logits. Los expertos se reutilizan entre pasadas. sub usa dos routers por bloque central, shared reutiliza uno y block cambia el orden a ABCDABCD con dos routers. Variante de NorMuon con segundo momento por fila, beta 0,95 y reescalado de Frobenius, más AdamW para routers y parámetros auxiliares.

Las primeras 500.000 filas de la revisión oficial se leen en orden, sin repeticiones. Contexto 1000 también en evaluación. Cada uso de un bloque cuenta las proyecciones compartidas, un router y un experto. La estimación extendida usa la convención del PR 48 más enrutamiento y normalización de las actualizaciones. Incluye actualización de todos los expertos. 109.305.584 parámetros físicos y 93.579.944 ejecutados en sub. Presupuesto estimado 2,84433 × 10¹⁷ FLOPs. Los costes de operaciones auxiliares son aproximaciones.

## Ejecución desde la raíz

Python 3.11+ y entorno PyTorch reciente con CUDA BF16, lm_eval[hf]==0.4.13, transformers==4.57.6, datasets==4.4.2, pyarrow y accelerate. Ejecución con PyTorch 2.14.1+cu130 y CUDA 13.0. Revisión oficial a8982e6d96218acf272b3c1b2ac846466022bcd3.

```bash
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python sparse_loop/test_loop.py
RUN=resultados/sparse16-sub-s101
python sparse_loop/train.py --variante sub --semilla 101 --micro 5 --cada 500 --hasta 20000 --salida "$RUN"
python sparse_loop/report.py "$RUN"
```

Con --hasta 200 se entrenan los primeros 5 M de tokens del calendario completo. Repite con --cada 500 --hasta 20000 para continuar. Usa --compilar solo si se activó desde el inicio. Mantén una sola sesión por carpeta. La recuperación exige la misma GPU, versiones de Torch y CUDA, código y configuración. No presupone determinismo bit a bit en CUDA. El log informa de pérdida de entrenamiento en nats, gradiente antes de recorte, LR Muon, tokens/s de intervalo, GB decimales asignados y tiempo restante. El cronómetro de entrenamiento incluye escrituras intermedias dentro del bucle y excluye preparación, evaluación y tiempos perdidos tras desconexiones.

La evaluación carga código local de confianza, con prefix_token_id=1 y contexto 1.000. Solo evalúa cortes finalizados. El examen nunca interviene en la función de pérdida. Para la entrega se necesitan el commit público, autores completos y los cinco directorios ck_* en una misma revisión pública de Hugging Face. Conserva la atribución y licencia en el repositorio de pesos. Ejecuta con los valores reales:

```bash
python sparse_loop/report.py "$RUN" --envio --code "$URL_COMMIT" --hf "$REPO_HF" --rev "$SHA_HF" --authors "$AUTORES"
```

Sigue las dos plantillas oficiales y comprueba la guía vigente en main. La PR de código incluye esta carpeta. La PR de envío contiene solo la nueva carpeta en leaderboard/envios. No añadas logs, datos, estados de reanudación ni pesos a Git.

## Comparación con Cauce Subloops

BPB ponderado v1.2 con semilla 101, prefijo EOS 1 y ventana de 1.000 tokens. Se evalúan los pesos EMA.

| Tokens | Cauce Subloops (#128) | Sparse Subloops 16 |
|---|---:|---:|
| 50 M | 1,269871 | 1,261115 |
| 125 M | 1,181401 | 1,170582 |
| 250 M | 1,137121 | 1,124019 |
| 375 M | 1,098484 | 1,083861 |
| 500 M | 1,052098 | 1,036643 |

En una NVIDIA L4 el entrenamiento consumió 6,425 horas de GPU a 21.618 tokens/s y alcanzó 6,634 GB de memoria asignada. La mejora final de 0,015455 BPB corresponde al conjunto de cambios en anchura, FFN, expertos y optimización. Para medir el efecto de los routers independientes queda pendiente comparar con `shared`.
