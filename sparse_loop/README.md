# Sparse Subloops 16 · bancos por pasada

Derivado de [Sparse Subloops 16](https://github.com/cervanteslabs/parametro-golfo/pull/162) y [Cauce Léxico](https://github.com/EduardGilM/parametro-golfo/tree/ab20aa9bd5613e848d2ba54f68bcc8bc413c8627/cauce). Código Apache-2.0.

En ABABCDCD la variante deep comparte A y B y separa los bancos de C y D entre visitas. La variante early invierte la asignación. Cada copia arranca idéntica y aprende por separado. Se mantienen los routers por visita, la atención y la FFN densa compartidas entre visitas del mismo bloque y top-1 sobre 16 expertos. Sin penalización λ. Control sub de la PR 162.

## Reproducción desde la raíz

Instala PyTorch con BF16 y CUDA, transformers==4.57.6, datasets==4.4.2, lm_eval[hf]==0.4.13, pyarrow, accelerate y safetensors. Usa una carpeta nueva por variante. El diagnóstico descarga solo pesos safetensors de la revisión fija del control. Nunca se inicializa el entrenamiento con esos pesos.

```bash
RUN=resultados/split16-deep-s101
mkdir -p "$RUN"
python sparse_loop/test_loop.py
python sparse_loop/probe.py "$RUN" control
python sparse_loop/train.py --variante deep --semilla 101 --micro 5 --hasta 20000 --cada 500 --salida "$RUN"
python sparse_loop/report.py "$RUN"
python sparse_loop/probe.py "$RUN" local
```

500.000 filas en orden, contexto 1000, sin repeticiones. La EMA se exporta al 10, 25, 50, 75 y 100 %. El coste incluye NorMuon y EMA de las copias. Diagnóstico y evaluación fuera del entrenamiento.

Las métricas comparan 128 filas equiespaciadas del primer corte de entrenamiento, sin usar el examen. En bancos separados los índices solo indican el origen común de los pesos. La coincidencia top-1 se compara con el producto escalar de las frecuencias marginales por bloque. JS en nats. El efecto total se mide por BPB final frente al control. Cambiar las rutas puede modificar también la confianza de los expertos y la pérdida auxiliar. No se presupone que una menor coincidencia mejore el BPB.
