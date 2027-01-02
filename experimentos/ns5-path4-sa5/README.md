# NS5 con routers compartidos y NorMuon espectral

Prueba sobre [moe128g-ns5 de Neorichi, #251](https://github.com/cervanteslabs/parametro-golfo/pull/251), derivado de [Alberti v4 de Iznardo](https://github.com/cervanteslabs/parametro-golfo/pull/193). La pregunta es si compartir la selección entre capas y cambiar la dirección de las actualizaciones ayuda con el mismo presupuesto.

- Inspirado en [PathMoE](https://arxiv.org/abs/2603.18297), el router comparte su proyección en grupos de 4, 4, 4, 4 y 2 capas. Cada capa vuelve a elegir seis de sus 128 expertos a partir de su propio estado tras la atención. Conserva su sesgo de carga y su rama compartida.
- Inspirado en [SAMuon](https://arxiv.org/abs/2608.25990), se estima la dirección dominante con diez iteraciones de potencia. Se aplica γ NS − (γ − 1) uvᵀ y se recupera la norma de Frobenius antes de la normalización de NorMuon. γ sube de 1 a 5 durante el primer 30 % de los pasos. Se mantienen las cinco iteraciones de Newton-Schulz en los expertos.

| Corte | Base #251 | Esta ejecución |
|---|---:|---:|
| 10 % | 1,1797 | 1,1778 |
| 25 % | 1,0521 | 1,0525 |
| 50 % | 0,9944 | 0,9966 |
| 75 % | 0,9641 | 0,9673 |
| 100 % | 0,9462 | 0,9492 |

La ventaja inicial se perdió al 25 %. Los dos cambios juntos terminaron 0,0030 BPB por encima de la base con semilla 101. Esta ejecución no separa sus efectos ni mide la variabilidad entre semillas.

## Reproducción

Dentro de un contenedor Linux con CUDA, PyTorch con grouped_mm y Triton, Transformers 4.57.6, NumPy, PyArrow y los paquetes de evaluación del proyecto. Desde la raíz del repositorio, con la primera partición del [dataset oficial](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285) en `datos/data/` y una caché nueva.

```bash
hf download rubenfb23/parametro-golfo-train --repo-type dataset \
  --revision afaac338583a34e7437504a26f2bfb12f7424285 \
  --include 'data/train-00000-*' --local-dir datos
mkdir -p resultados/ns5-path4-cache
cp tokenizer/spanislm-16k-baseline/tokenizer.json resultados/ns5-path4-cache/
python experimentos/ns5-path4-sa5/check.py
bash experimentos/ns5-path4-sa5/entrenar.sh --audit-only
bash experimentos/ns5-path4-sa5/entrenar.sh
```

El lanzador reproduce los tres tramos en una GPU con memoria suficiente. La ejecución original usó una GB10 hasta el paso 1.320 y una RTX A6000 para el resto, con restauración de pesos, EMA, optimizador y generadores. El lote global fue de 64 secuencias de 1.000 tokens. Los microlotes fueron de 1 hasta el paso 1.110, 16 del 1.111 al 1.320 y 8 del 1.321 al 11.953. A partir del paso 1.111 se usaron kernels Triton y balance por fila. El tramo final usó PyTorch 2.14.0 y Triton 3.8.0. El cambio de GPU, kernels y precisión de las reducciones puede afectar a la reproducción numérica. El pico registrado durante los tres tramos fue de 38,31 GiB. La ejecución sumó 25,16 horas GPU.

Se leen las primeras 500.000 filas en orden y se repiten 264.992 desde el principio. Se evalúan los cinco cortes EMA de [Hugging Face](https://huggingface.co/ramonparada/minigolfo-ns5-path4-sa5) sin interpolación. Tras revisar el código de modelado, para cada directorio local `ck_NNN` se usa el siguiente protocolo.

```bash
for pct in 010 025 050 075 100; do
  d=resultados/ns5-path4-sa5
  lm_eval --model hf --model_args "pretrained=$d/ck_$pct,prefix_token_id=1,max_length=1000,trust_remote_code=True,dtype=float32" \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks --batch_size 1 --output_path "$d/eval_$pct"
  python evals/bpb_heldout/tools/bpb_ponderado.py "$d/eval_$pct"
done
```

## Cómputo

Se toma el mayor de los dos recuentos de la [auditoría](flops_audit_w7.py). Hay 713.372.822 parámetros y 64.312.342 activos únicos. Se vuelven a cobrar las 13 ejecuciones de proyección compartida, 13 × 512 × 128. Así, 6 × 65.164.310 × 764.992.000 = 299.101.055.013.120.000 FLOPs. El recuento causal ampliado da 290.854.789.859.107.714 e incluye la corrección por microlote, optimizador, reserva espectral, EMA y recomputación de splines.

El código conserva la licencia y los créditos en [LICENSE](LICENSE) y [NOTICE](NOTICE).
