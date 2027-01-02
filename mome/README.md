# MoME para Minigolfo

Cada experimento usa el prefijo del primer fragmento oficial, en orden, sin repeticiones y con ventana fija de 1.000 tokens. Se comprueban los SHA-256 del fragmento y del tokenizador. El entrenamiento no abre el examen ni reserva filas para validación. Los lotes incompletos se descartan.

## Recetas

- `baseline_ref` reproduce la inicialización, los pesos y las operaciones del GPT original. `baseline_mome` añade un banco por capa impar, con 12 ranuras de dimensión 64 por token y dos lecturas por cabeza. El enrutador recibe el estado normalizado y la puerta recibe sus primeros 32 canales. Ambos se inicializan a cero. La puerta vale uno al inicio.
- `baseline_mome_adamw_uniform` aplica el LR del baseline también a los bancos. En las demás recetas con memoria, los bancos usan AdamW con LR máximo 0,02, betas (0,8, 0,995), epsilon 1e-10 y decaimiento 0,001.
- `mome_super` usa 16 capas de ancho 640, GQA 10/5, SwiGLU de ancho 1.536, RMSNorm, QK-Norm, RoPE, atención con puerta, conexiones U-Net, residuos de embedding y valor inicial, y convolución causal de cuatro posiciones. Las capas impares usan bancos por token con 24 ranuras. Las pares a partir de la segunda comparten un banco de 98.304 bigramas con 12 ranuras. Cada cabeza KV selecciona dos ranuras por consulta. Un puntero causal mezcla la distribución del vocabulario con la probabilidad de copiar tokens visibles. EOS inicia el documento siguiente y reinicia posiciones, atención, convolución, bigramas y copia.
- `mome_super_noptr` elimina el puntero. `mome_super_dense_ablation` conserva el puntero y elimina los dos tipos de memoria. Las tres usan Muon con cinco iteraciones de Newton-Schulz y Q, K, V separados, AdamW para los demás pesos y calendario WSD. La EMA opcional excluye los bancos.

La combinación de memorias por token y por bigrama es una variante experimental inspirada en la tabla 4 de [Li, Sigal y Liao, MoME](https://arxiv.org/abs/2609.15126). La implementación de referencia [nanochat](https://github.com/jojo23333/Mixutre-Of-Memory-Embedding) usa una función de dos multiplicadores para el índice de bigramas. Se conserva su aviso MIT en `NOTICE`. El GPT deriva de `baseline/model.py` de CervantesLabs. La auditoría sigue la convención causal de Iznardo, PR 159, y añade reservas para el optimizador.

## Presupuesto

`python -m mome.flops_audit` mide las seis recetas con 3.906 lotes de 128 filas. El entrenador aplica el mayor de ambos cómputos. Si supera el límite conserva el cálculo original en `requested_comparison` y reduce los pasos. A lote 128, los tres controles del baseline comparten 3.636 pasos (465.408 filas). Las tres recetas modernas usan 3.906 pasos (499.968 filas). Los porcentajes de guardado se aplican al número real de pasos.

| Receta | Parámetros | Activos/token | 6ND activo a 3.906 pasos | Extendido causal a 3.906 pasos |
|---|---:|---:|---:|---:|
| baseline_ref | 97638912 | 97638912 | 292897989328896000 | 320213959426916352 |
| baseline_mome | 173803104 | 98314848 | 294925667549184000 | 322216159539907584 |
| baseline_mome_adamw_uniform | 173803104 | 98314848 | 294925667549184000 | 322216159539907584 |
| mome_super | 361741803 | 84927339 | 254765710950912000 | 289678885827393888 |
| mome_super_noptr | 361659242 | 84844778 | 254518043802624000 | 289239228807181632 |
| mome_super_dense_ablation | 84030759 | 84030759 | 252076143094272000 | 287004892033700064 |

A 3.636 pasos, el control denso consume 272651584536576000 y 298079353936576512 FLOPs respectivamente. Los dos controles con memoria consumen 274539100667904000 y 299943153120098304.

El conteo activo incluye todas las matrices densas y cada lectura K por cabeza KV y por capa, incluso si varias lecturas coinciden. El extendido cuenta los productos matriciales de ida y vuelta con SDPA matemática y resta solo el triángulo superior de la atención del Transformer. Cuenta la matriz completa del puntero, sin descuentos por documentos. Añade 6 FLOPs por peso de convolución y token, 16 por índice de bigrama, los productos de Newton-Schulz, 16 por parámetro AdamW y paso, 16 + 6 por iteración por parámetro Muon y paso, y 3 por peso con EMA y paso. Son estimaciones bajo esta convención. Se excluyen operaciones elemento a elemento del modelo, softmax, pérdida, accesos a memoria y sobrecostes del hardware.

## Ejecución desde la raíz

Usa el entorno de `AGENTS.md` con Transformers 4.57.6 y lm-eval 0.4.13. La imagen de Modal fija PyTorch 2.9.1. El test completo usa CPU y no descarga datos.

```bash
python -m unittest -v mome.test_mome
python -m mome.train --preset mome_super --data-dir datos --max-rows 50000 --cuts 100
python -m mome.train --preset baseline_mome --mome-lr 0.02
python -m mome.train --help
```

Sin `--data-dir` se descarga el fragmento fijado. Para reanudar, repite el comando con la misma salida y receta. Cada variante debe usar su propia `--salida`. Entre las opciones de ablación están `--no-use-pointer`, `--no-use-bigram-mome`, `--mome-slots`, `--mome-topk`, `--bigram-slots`, `--ema-decay` y `--lr-schedule`. Para evaluar un checkpoint, sigue AGENTS.md con `--model_args pretrained=RUTA,prefix_token_id=1,trust_remote_code=True,dtype=float32`.

```bash
modal run mome/modal_app.py::run_experiment --preset mome_super --gpu-name H100 --run-name super-s101
modal run mome/modal_app.py::run_ablation_suite --max-rows 50000
modal run mome/modal_app.py::run_full_suite --gpu-name H200
modal run mome/modal_app.py::download_results --run-name super-s101
```

La primera orden prepara los datos, entrena, evalúa los cinco cortes y descarga los informes. Para reanudar en Modal, conserva `--run-name` y los argumentos. La suite corta lanza seis trabajos en paralelo con evaluación final y la larga lanza tres (referencia, baseline con memoria y super) con cinco cortes. Los pesos y `resume.pt` quedan en `minigolfo-mome-vol`. Los JSON originales, el resumen de BPB, la auditoría y el registro se descargan a `resultados/mome/NOMBRE/`.
