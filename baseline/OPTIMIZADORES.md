# Comparar optimizadores en Parámetro golfo

Empezaría por **NorMuon con AdamW auxiliar en el modelo de 97,6 M**, con AdamW como control y Muon con AdamW auxiliar para medir qué aporta la normalización por fila. Así se puede comparar con el **1,1688 de BPB ponderado** del minigolfo sin cambiar la arquitectura. Para estudiar 1B, repite los tres ensayos con `--modelo 1b`. El golfo aún no tiene una referencia publicada.

## Evidencia y límites

- En [NorMuon, ICML 2026](https://proceedings.mlr.press/v306/li26dh.html), el modelo de 1,1B necesitó un 21,74 % menos de pasos para igualar la pérdida de validación de AdamW. La ventaja en ahorro frente a Muon fue de 11,31 puntos porcentuales. [Usaron 50.000 M de tokens](https://arxiv.org/html/2510.05491v1#S4.SS1). En nuestro golfo de 1B solo caben unos 202 M. El estudio mide pasos hasta cierta pérdida, no una reducción porcentual de BPB.
- [Moonlight](https://arxiv.org/abs/2502.16982) respalda el decaimiento de pesos y el ajuste de escala que permiten partir del LR de AdamW. [Marin](https://marin.community/research-notes/dense-hero-optimizer-ladder/) encontró una pequeña ventaja de Muon a 10¹⁸ FLOPs, pero AdamW ganó en presupuestos mayores con sus recetas. Conviene conservar ambos controles.
- [Fantastic Pretraining Optimizers](https://arxiv.org/abs/2509.02046) también identifica SOAP como candidato competitivo y señala que la ventaja de estos métodos disminuye al aumentar el modelo. Dejaría SOAP para otra ronda. La comparación inicial aísla el efecto de ortogonalizar y después normalizar las filas.

## Qué cambia

| `--optimizador` | Matrices de atención y MLP | Embedding compartido, LayerNorm y sesgos |
|---|---|---|
| `adamw` | AdamW | AdamW |
| `muon` | Muon | AdamW |
| `normuon` | NorMuon | AdamW |

Se sigue la [partición de Muon](https://github.com/KellerJordan/Muon). La matriz QKV se trata como una sola matriz. El embedding también actúa como salida y se actualiza una sola vez. AdamW usa β = (0,9, 0,95). El decaimiento es 0,1 en todas las matrices, incluido el embedding, y cero en los vectores.

Ambas variantes usan Nesterov con momento 0,95 y cinco iteraciones de Newton–Schulz. [NorMuon](https://github.com/zichongli5/NorMuon) añade una media móvil de los cuadrados por fila (β₂ = 0,95) tras ortogonalizar y restaura la norma de Frobenius. En ambas se multiplica el LR de la actualización por `0.2 * sqrt(max(filas, columnas))`. El decaimiento usa el LR sin ese factor. No uses aquí el LR 0,02 de implementaciones con otra escala.

El LR máximo inicial es 6e-4 en el baseline y **3e-4 como hipótesis de partida** en 1B. `--lr` fija ambos máximos y `--lr-matriz` permite cambiar solo el de Muon o NorMuon. Los dos siguen el mismo warmup del 2 % y coseno hasta el 10 %. Se recorta el gradiente global a 1 antes de actualizar.

## Presupuesto

El modelo de 1B mantiene los bloques del baseline y usa 19 capas, ancho 2.048, 32 cabezas y MLP de 8.192. Se toma el prefijo de datos oficial que cabe en lotes completos de 128.000 tokens, limitado por la etapa y por 6 × parámetros × tokens.

| Modelo | Etapa | Parámetros | Pasos | Tokens |
|---|---|---:|---:|---:|
| baseline | minigolfo | 97.638.912 | 3.906 | 499.968.000 |
| baseline | golfo | 97.638.912 | 15.625 | 2.000.000.000 |
| 1b | minigolfo | 990.365.696 | 394 | 50.432.000 |
| 1b | golfo | 990.365.696 | 1.577 | 201.856.000 |

DDP replica el modelo y los estados en cada GPU. Para 1B, solo pesos, gradientes y momentos FP32 requieren más de 11 GiB por GPU en los híbridos y unos 14,8 GiB en AdamW. Hay que sumar activaciones, buffers y memoria temporal. Una GPU de 6 GiB sirve para probar el baseline con microbatch 1. El código usa FP32 si la GPU carece de BF16 nativo. Compara los tres ensayos en el mismo hardware y precisión.

## Ejecutar desde la raíz

Inspecciona la configuración y los cinco cortes sin GPU ni descarga.

```bash
python baseline/train_optimizers.py --modelo 1b --etapa golfo --optimizador normuon --plan
```

Prueba corta en una sola GPU, también desde PowerShell con el entorno activado. `--pasos` comprime el calendario y los cortes. Úsalo solo para comprobar el funcionamiento.

```bash
python baseline/train_optimizers.py --optimizador normuon --microbatch 1 --no-compile --pasos 2 --salida resultados/prueba-normuon
```

Para el minigolfo completo en Linux con cuatro GPU, ejecuta cada entrenamiento por separado.

```bash
torchrun --nproc_per_node=4 baseline/train_optimizers.py --optimizador adamw   --salida resultados/mini-adamw
torchrun --nproc_per_node=4 baseline/train_optimizers.py --optimizador muon    --salida resultados/mini-muon
torchrun --nproc_per_node=4 baseline/train_optimizers.py --optimizador normuon --salida resultados/mini-normuon
```

Para el golfo de 1B, en GPU con memoria suficiente, empieza con microbatch 1. En una GPU puedes sustituir `torchrun --nproc_per_node=4` por `python`.

```bash
for opt in adamw muon normuon; do
  torchrun --nproc_per_node=4 baseline/train_optimizers.py --modelo 1b --etapa golfo --optimizador "$opt" --salida "resultados/1b-golfo-$opt" || break
done
```

Usa una carpeta por configuración. El mismo comando reanuda desde `resume.pt`, que incluye ambos optimizadores en los híbridos. Se guardan los hiperparámetros en `config.json`, los LR y la pérdida en `log.jsonl` y el coste observado en `resumen.json`. La aproximación 6ND de las reglas no refleja el tiempo adicional de cada optimizador. Compara también tokens/s, horas de GPU y VRAM.

## Medir BPB

En Bash, cambia `run` para cada ejecución completa. Cada checkpoint debe tener su propia carpeta de evaluación.

```bash
run=resultados/mini-normuon
for ck in ck_010 ck_025 ck_050 ck_075 ck_100; do
  lm_eval --model hf --model_args "pretrained=$run/$ck,prefix_token_id=1" \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
    --batch_size auto --output_path "$run/eval/$ck" || break
  python evals/bpb_heldout/tools/bpb_ponderado.py "$run/eval/$ck" || break
done
```

Compara el BPB ponderado de `ck_100` y conserva los cuatro valores por lengua en cada corte. Un valor menor es mejor. Si ajustas LR, asigna el mismo número de pruebas a cada método, por ejemplo 0,5×, 1× y 2× con `--lr`. Mantén fijo el orden de los datos. No uses el examen para entrenar. Repite la mejor propuesta y su control con las mismas tres semillas, por ejemplo `--semilla 101`, `102` y `103`.
