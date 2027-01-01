# Cauce Loop · Minigolfo

Adaptación de [Cauce Léxico de EduardGilM, PR 48](https://github.com/EduardGilM/parametro-golfo/tree/ab20aa9bd5613e848d2ba54f68bcc8bc413c8627/cauce), Apache-2.0. Se conservan sus bloques, la cabeza léxica, el cálculo de pérdida, el optimizador y la receta. Los cambios afectan a la reutilización de capas, el cálculo del presupuesto, el seguimiento, la recuperación y la exportación.

## Hipótesis

Medir BPB(sub) − BPB(block) en el corte final con los mismos datos, semilla y lote. Una diferencia negativa favorece los subbucles. Repetir con semillas emparejadas antes de generalizar. Las letras iguales comparten todos sus pesos y acumulan gradientes de ambas pasadas. Dos capas de entrada y dos de salida independientes rodean el núcleo.

| Variante | Núcleo | Parámetros únicos | Ejecutados |
|---|---|---:|---:|
| sub | ABABCDCD | 75.179.488 | 97.989.712 |
| block | ABCDABCD | 75.179.488 | 97.989.712 |
| layer | AABBCCDD | 75.179.488 | 97.989.712 |
| dense | ABCDEFGH | 97.989.712 | 97.989.712 |

## Ejecución desde la raíz

Python 3.11+ y entorno PyTorch reciente con CUDA BF16, lm_eval[hf]==0.4.13, transformers==4.57.6, datasets==4.4.2, pyarrow y accelerate. El notebook registra el entorno exacto. Revisión oficial a8982e6d96218acf272b3c1b2ac846466022bcd3.

```bash
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python cauce_loop/test_loop.py
RUN=resultados/cauce-loop-sub-s101
python cauce_loop/train.py --variante sub --semilla 101 --micro 5 --hasta 20000 --salida "$RUN"
python cauce_loop/report.py "$RUN"
```

Con --hasta 200 se entrenan los primeros 5 M de tokens del calendario completo. Repite con --hasta 20000 para continuar. Usa --compilar solo si se activó desde el inicio. Mantén una sola sesión por carpeta. La recuperación exige la misma GPU, versiones de Torch y CUDA, código y configuración. No presupone determinismo bit a bit en CUDA. El log informa de pérdida de entrenamiento en nats, gradiente antes de recorte, LR Muon, tokens/s de intervalo, GB decimales asignados y tiempo restante. El cronómetro de entrenamiento incluye escrituras intermedias dentro del bucle y excluye preparación, evaluación y tiempos perdidos tras desconexiones.

La receta usa 20.000 actualizaciones de 25 × 1.000 tokens, sin barajar. Se exporta la EMA en los pasos 2.000, 5.000, 10.000, 15.000 y 20.000. El cómputo estimado sigue la convención del PR 48. Se cuenta cada uso de proyecciones y atención, se excluyen tablas indexadas de las multiplicaciones y se cuentan actualizaciones de Muon y EMA sobre pesos únicos. Los bucles cuestan 288.421.088.497.280.000 FLOPs por esta estimación y 293.969.136.000.000.000 por 6ND desplegado. No es un perfilador de instrucciones GPU.

La evaluación carga código local de confianza, con prefix_token_id=1 y contexto 1.000. Solo evalúa cortes finalizados. El examen nunca interviene en la función de pérdida. Para la entrega se necesitan el commit público, autores completos y los cinco directorios ck_* en una misma revisión pública de Hugging Face. Conserva la atribución y licencia en el repositorio de pesos. Ejecuta con los valores reales:

```bash
python cauce_loop/report.py "$RUN" --envio --code "$URL_COMMIT" --hf "$REPO_HF" --rev "$SHA_HF" --authors "$AUTORES"
```

Sigue las dos plantillas oficiales y comprueba la guía vigente en main. La PR de código incluye esta carpeta. La PR de envío contiene solo la nueva carpeta en leaderboard/envios. No añadas logs, datos, estados de reanudación ni pesos a Git.

## Resultado de la variante sub

[Cinco cortes EMA en Hugging Face](https://huggingface.co/alberto-jant/Cauce-Subloops-75M/tree/3492f4feedb2baa1a7ddebed6c2afae61b6e1b6e). Semilla 101, microlote 5, sin compilar, guardado cada 500 pasos. Una NVIDIA L4, 5,5076 horas de entrenamiento, 25.218 tokens/s y 5,723 GB de VRAM máxima asignada.

| Millones de tokens | BPB ponderado v1.2 |
|---:|---:|
| 50 | 1,269871 |
| 125 | 1,181401 |
| 250 | 1,137121 |
| 375 | 1,098484 |
| 500 | 1,052098 |

Frente a Cauce Léxico (1,0387 BPB), el modelo usa un 23,28 % menos de parámetros únicos y obtiene un BPB un 1,29 % mayor. Queda pendiente el control block con la misma receta para aislar el efecto del orden. La reducción de parámetros no implica una reducción equivalente del coste de inferencia.
