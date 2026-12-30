# Sparse Subloops 16 · routing condicionado

Derivado de [Sparse Subloops 16](https://github.com/cervanteslabs/parametro-golfo/pull/162) y [Cauce Léxico](https://github.com/EduardGilM/parametro-golfo/tree/ab20aa9bd5613e848d2ba54f68bcc8bc413c8627/cauce). Código Apache-2.0.

En ABABCDCD cada segundo router calcula softmax(W2 h2 − λ stopgrad(p1)), con p1 del mismo bloque y posición. El primer router sigue recibiendo el gradiente de su ruta original. La selección top-1 conserva la probabilidad elegida como factor multiplicativo. Los cuatro escalares se inicializan en cero y siguen el grupo de escalas AdamW (pico 0,008, sin decay). El control sub conserva la implementación anterior. Se entrenan desde cero con el mismo orden y semilla.

## Reproducción desde la raíz

Instala PyTorch con BF16 y CUDA, transformers==4.57.6, datasets==4.4.2, lm_eval[hf]==0.4.13, pyarrow, accelerate y safetensors. Usa una carpeta nueva por variante. El diagnóstico descarga solo pesos safetensors de la revisión fija del control. Nunca se inicializa el entrenamiento con esos pesos.

```bash
RUN=resultados/routing16-conditioned-s101
mkdir -p "$RUN"
python sparse_loop/test_loop.py
python sparse_loop/probe.py "$RUN" control
python sparse_loop/train.py --variante conditioned --semilla 101 --micro 5 --hasta 20000 --cada 500 --salida "$RUN"
python sparse_loop/report.py "$RUN"
python sparse_loop/probe.py "$RUN" local
```

500.000 filas en orden, contexto 1000, sin repeticiones. La EMA se exporta al 10, 25, 50, 75 y 100 %. Se conserva el presupuesto del control con una reserva adicional para el ajuste de logits y los cuatro parámetros. Diagnóstico y evaluación fuera del entrenamiento.

Las métricas comparan 128 filas equiespaciadas del primer corte de entrenamiento, sin usar el examen. La coincidencia top-1 se compara con el producto escalar de las frecuencias marginales por bloque. JS en nats. El efecto total se mide por BPB final frente al control. Cambiar las rutas puede modificar también la confianza de los expertos y la pérdida auxiliar. No se presupone que una menor coincidencia mejore el BPB.

## Resultado de la semilla 101

| Tokens | Control sub (#163) | Condicionado |
|---|---:|---:|
| 50 M | 1,261115 | 1,261127 |
| 125 M | 1,170582 | 1,172085 |
| 250 M | 1,124019 | 1,123590 |
| 375 M | 1,083861 | 1,083294 |
| 500 M | 1,036643 | 1,035991 |

En el último corte EMA, sobre 128.000 posiciones de entrenamiento por bloque, la coincidencia mide la frecuencia con que las dos visitas seleccionan el mismo experto.

| Bloque | λ | Coincidencia control | Coincidencia condicionada | JS condicionada (nats) |
|---|---:|---:|---:|---:|
| A | 0,2535 | 14,77 % | 25,50 % | 0,13790 |
| B | 0,9174 | 26,85 % | 22,94 % | 0,21341 |
| C | 1,3549 | 14,10 % | 13,21 % | 0,31807 |
| D | 1,7746 | 11,52 % | 13,93 % | 0,38785 |

La penalización crece con la profundidad, pero la coincidencia aumenta en A y D frente al control. Los logits aprendidos también pueden cambiar. La reducción final de 0,000652 BPB requiere replicación con otras semillas.

109.305.588 parámetros únicos y 93.579.948 ejecutados por token. El cálculo de train.py estima 2,844333 × 10¹⁷ FLOPs, incluidos los bloques repetidos, un experto activo por visita, el ajuste de los routers y las actualizaciones de todos los expertos. NVIDIA L4, 6,375 h, 21.787 tokens/s, 6,636 GB de VRAM máxima.
