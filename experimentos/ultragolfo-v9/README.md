# UltraGolfo-v9

En Minigolfo, la red neuronal base (`UltraGolfo-v9-Clean`) obtiene 0,932895 BPB ponderado (0,93290). Al añadir la interpolación de checkpoints, la memoria causal de n-gramas y frases, la corrección BPE, las compuertas calibradas y seis rutas en el corte final, **UltraGolfo-v9** alcanza **0,927032 BPB** (mejora conjunta de -0,005863 BPB con la semilla 101).

[Pesos por corte (Hugging Face)](https://huggingface.co/Iker/UltraGolfo-v9) · [Resultado final filtrado](results_ck_100.json) · [Configuración de entrada](config_gu840.json)

## Relación con el envío emparejado `UltraGolfo-v9-Clean`

Presentamos **dos envíos emparejados** a partir del **mismo entrenamiento neuronal base** (`gu840`, 16 capas, d=576, 768 expertos de ancho 96 con top-10 y cabeza directa de bigramas `DirectBigramLogits`):

- **`UltraGolfo-v9-Clean` (0,93290 BPB — envío hermano puro neuronal):** exactamente la misma red entrenada desde cero en una única pasada hacia delante, con pesos autocontenidos y **sin** tablas post-hoc de n-gramas ni índices de frases, sin máscara BPE, sin interpolación de checkpoints, sin compuertas post-hoc y sin mezcla de múltiples rutas en inferencia. Sirve como referencia limpia de arquitectura y entrenamiento neuronal puro.
- **`UltraGolfo-v9` (0,927032 BPB — este envío):** la versión completa sobre esa misma red, añadiendo interpolación `0,8/0,2` de las medias móviles de `ck_100` y `ck_075`, memoria exacta de n-gramas (`3..7`) e índice de frases (`4..32`) con corte en `<eos>`, compuertas contextuales secuenciales calibradas sobre 2.048 filas repetidas con exclusión de tramo (*leave-tranche-out*), penalización de pares BPE incompatibles y mezcla de seis rutas (`rutas6`) en `ck_100`.

Publicar ambos resultados por separado permite distinguir con claridad cuánto aporta la arquitectura neuronal base (0,93290 BPB) y cuánto aporta la capa post-hoc y de inferencia (0,927032 BPB, −0,005863 BPB adicionales).

## Resultados por corte

BPB en `spanislm_bpb_heldout` v1.2 (600 documentos, ventana de 1.000 tokens, `dtype=float32`, `prefix_token_id=1`):

| Corte | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|
| `ck_010` | 1,069448 | 1,207318 | 1,258329 | 1,367106 | 1,194330 |
| `ck_025` | 0,945096 | 1,042041 | 1,100114 | 1,194263 | 1,045322 |
| `ck_050` | 0,891822 | 0,976703 | 1,032200 | 1,117863 | 0,982082 |
| `ck_075` | 0,865795 | 0,942976 | 0,997475 | 1,078162 | 0,950041 |
| `ck_100` | 0,847595 | 0,918639 | 0,972581 | 1,048750 | 0,927032 |

## Arquitectura, entrenamiento y ajuste posterior

- **Red neuronal base (`config_gu840.json`):** 16 capas de ancho 576, atención GQA 6/2 de dimensión 64, SWA-256 alineada a bloques de 128 y una capa global de cada cuatro con máscara por documento. En cada capa hay 768 expertos de ancho 96 (top-10 activos por token) más un experto compartido con ancho por capa, memoria léxica, morfología, punteros de inducción, lectura delta, mezcla de salida y cabeza directa de bigramas (`use_bigram_logits=true`, `bigram_gate_bias_init=-2.0`, `bigram_logit_lr=0.004`, `bigram_logit_wd=0.08`) con regularización reforzada (`lex_wd=0.05` y calendario de dropout `0.10 -> 0.15 -> 0.03`).
- **Optimización y datos:** entrenamiento desde cero con semilla 101 sobre las primeras 500.000 filas de la revisión oficial `afaac338583a34e7437504a26f2bfb12f7424285`. Lote global de 64 filas (microlote 16), 12.247 pasos (783.808 filas = 500.000 distintas + 283.808 repetidas en orden desde la fila 0), Muon (5 pasos, 3 en espacio de Gram para expertos), AdamW por grupos, AdEMAMix en embeddings y cabeza, EMA (`0,998`) y ponderación progresiva por lengua y fuente. Cortes guardados en los pasos `1225`, `3062`, `6124`, `9185` y `12247`.
- **Capa post-hoc (`pg_posthoc/fit_posthoc_v9.py`):** cada corte indexa estrictamente su prefijo ya visto (`78.400`, `195.968`, `391.936`, `500.000` y `500.000` filas) con corte estricto en `<eos>`. Solo en `ck_100` se interpolan las medias móviles de `ck_100` y `ck_075` (`0,8/0,2`), se entrenan 23.977 parámetros de compuertas contextuales sobre las 2.048 filas repetidas siguientes `[283808, 285856)` excluyendo el tramo `[249600, 312000)` del índice durante el ajuste, se penalizan pares BPE incompatibles (salvo excepciones observadas en el prefijo) y se promedian 6 rutas (`rutas6`) en probabilidad. Las seis pasadas y la consulta de índices incrementan el coste de inferencia respecto a `UltraGolfo-v9-Clean`.

## Contabilidad de FLOPs y recursos

- **Red neuronal (`flops_audit.json`):** 12.247 pasos × 64 filas × 1.000 tokens = 783.808.000 tokens. Matrices activas (`6ND`): `6 × 51.074.248 × 783.808.000 = 240.194.425.058.304.000`. Atención ejecutada (bloques completos de 128 × 128, 2 productos en forward + 7 en backward): `35.150.260.384.825.344`. Relleno de expertos: `3.195.478.216.802.304`. Morfología: `276.113.912.758.272`. Punteros y reserva elemento a elemento: `3.934.358.743.552.000`. Lectura delta: `1.203.929.088.000.000`. Optimizador, recorte y EMA: `13.042.698.594.333.651`. **Subtotal red:** `296.997.263.998.575.571` FLOPs.
- **Ajuste posterior (`posthoc_audit.json`):** interpolación `5.984.499.135` + 8.192 pasadas congeladas (incluido el panel) `1.365.199.874.637.824` + rutas más anchas `13.045.963.161.600` + matrices de compuertas `589.258.752.000` + AdamW/recorte/EMA `589.258.752` + reserva post-hoc `34.490.810.368.000` = `1.413.332.480.677.311` FLOPs.
- **Total contabilizado:** **`298.410.596.479.252.882` FLOPs** (2,984 × 10¹⁷, por debajo del límite de 3 × 10¹⁷) y **785.856.000 tokens** (`500.000` filas distintas + `285.856` filas repetidas). La construcción entera de índices no consume operaciones de coma flotante. La evaluación queda fuera del presupuesto de entrenamiento.
- **Rendimiento medido (red neuronal en 1× NVIDIA H200):** 11.547 s (3,21 horas GPU), 67.878 tokens/s y 67,11 GiB de VRAM máxima. Esas medidas corresponden al entrenamiento neuronal; el total de tokens y FLOPs sí incluye la calibración posterior.

## Cómo reproducirlo

Ejecutar desde la raíz del repositorio en Linux con una NVIDIA H200. La ejecución original usó Python 3.12 y PyTorch `2.14.0a0+4fdf77b940.nv26.08` con CUDA 13.4 (requiere FlexAttention y `torch._grouped_mm`). Los directorios de salida deben ser nuevos.

```bash
python -m pip install 'lm_eval[hf]==0.4.13' 'transformers==4.57.6' 'datasets==3.6.0' pyarrow safetensors accelerate
exp=experimentos/ultragolfo-v9
export PYTHONPATH="$PWD/$exp${PYTHONPATH:+:$PYTHONPATH}"
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python "$exp/pg_posthoc/test_posthoc_v9.py"
hf download rubenfb23/parametro-golfo-train --repo-type dataset \
  --revision afaac338583a34e7437504a26f2bfb12f7424285 \
  --include 'data/train-00000-*' --local-dir datos/hf

python -m pg_trainer.train --config "$exp/config_gu840.json"
base=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["out"])' "$exp/config_gu840.json")
out=resultados/ultragolfo-v9
CUBLAS_WORKSPACE_CONFIG=:4096:8 python "$exp/pg_posthoc/fit_posthoc_v9.py" \
  --device cuda --source "$base" --output "$out" \
  --shard datos/hf/data/train-00000-of-00004.parquet --cache resultados/cache-ultragolfo-v9 \
  --interp-ck075-weight 0.2 --rutas rutas6 --table-device auto

for corte in ck_010 ck_025 ck_050 ck_075 ck_100; do
  modelo="$out/publico/$corte"
  python "$exp/pg_posthoc/release.py" "$out/$corte" "$modelo"
  python -m lm_eval --model hf \
    --model_args "pretrained=$PWD/$modelo,trust_remote_code=True,dtype=float32,max_length=1000,prefix_token_id=1" \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
    --batch_size 4 --output_path "$out/eval/$corte"
  python evals/bpb_heldout/tools/bpb_ponderado.py "$out/eval/$corte"
done
```

El ajuste genera artefactos locales de trabajo con las filas tokenizadas. **Solo se publican los cortes de `publico/`**. El empaquetador (`pg_posthoc/release.py`) elimina el tensor `corpus` de `model.safetensors`. En la primera consulta, el modelo descarga el primer fichero público del dataset oficial en la revisión fijada, verifica por SHA-256 el prefijo exacto del corte y lo mantiene como búfer no persistente en memoria. Hace falta acceso a Hugging Face Hub o tener esa revisión en caché. Conviene revisar el código local del corte antes de habilitar `trust_remote_code`.

El último corte tiene 1.994.857.022 parámetros aprendidos (51.074.248 activos en matrices por token al entrenar la red). La auditoría local contabiliza 3.656.862.183 elementos con el tensor `corpus` incluido; el fichero publicado sin filas contiene **3.156.362.183** elementos según `verificar.py` (incluyendo los índices y demás búferes persistentes).

## Procedencia

La referencia es el baseline de CervantesLabs. La red se entrenó desde cero. Agradecemos a Iznardo y Neorichi los precedentes de Alberti y los expertos finos con splines ([#193](https://github.com/cervanteslabs/parametro-golfo/pull/193), [#212](https://github.com/cervanteslabs/parametro-golfo/pull/212)), a pablosanchezcontento-afk la memoria de n-gramas ([#267](https://github.com/cervanteslabs/parametro-golfo/pull/267)), a CalvoSeko las frases, la compuerta y los pares BPE ([#283](https://github.com/cervanteslabs/parametro-golfo/pull/283)), a VictorUceda y Neorichi las mezclas de rutas ([#304](https://github.com/cervanteslabs/parametro-golfo/pull/304), [#321](https://github.com/cervanteslabs/parametro-golfo/pull/321)) y a FranciscoAndreo la referencia de memoria larga y lectura adaptativa de Marea F ([#325](https://github.com/cervanteslabs/parametro-golfo/pull/325)).

El código propio se ofrece bajo Apache-2.0. El optimizador adapta partes de [nanochat](https://github.com/karpathy/nanochat/blob/92d63d4/nanochat/optim.py) de Andrej Karpathy, con [licencia MIT](pg_trainer/LICENSE.nanochat) y las atribuciones de `optim.py`. Los datos conservan [sus licencias y atribuciones](../../README.md#licencia-y-contribuciones).
