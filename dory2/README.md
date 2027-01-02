# Dory 2.0 sobre Parámetro Minigolfo

Implementación y estudio de escalado de profundidad de [NVIDIA Nemotron-Labs Dory 2.0](https://research.nvidia.com/labs/nemotron/dory2.0/) bajo el [protocolo común de Parámetro Minigolfo](../README.md#reglas): mismo corpus ordenado (`rubenfb23/parametro-golfo-train`, rev. `afaac338583a34e7437504a26f2bfb12f7424285`), mismo tokenizador oficial de 16.384 entradas, mismo examen BPB v1.2 (`prefix_token_id=1`, 600 documentos) y presupuesto de `3 × 10¹⁷` FLOPs.

## Resultados principales (Minigolfo, semilla 101)

En el [examen oficial BPB v1.2](../evals/bpb_heldout/README.md) (`lm_eval 0.4.13`, `transformers 4.57.6`, `prefix_token_id=1`), **Dory 2.0 (`d=640`, partición `7/12/7`, `k ∈ {1..4}`, switch al 50 %)** obtiene **`1,1039 BPB ponderado`** en `k=4` (exactamente `1,1039` tanto en BF16 como en FP32), frente a **`1,1688`** del [GPT-98M de referencia](../baseline/README.md#resultados-del-minigolfo) (**−0,0649 BPB / −5,55 %**), bajando de `1,00` en castellano (`0,9926`).

| Cómputo | Modelo | Tokens | ES | CA | GL | EU | **Ponderado** | Δ vs GPT-98M |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10 % | GPT-98M (baseline) | 50,0 M | 1,6533 | 1,8592 | 1,9561 | 2,1495 | 1,8543 | — |
| 10 % | Dory 2.0 (`k=1`) | 59,4 M | 1,4105 | 1,5691 | 1,6646 | 1,8220 | **1,5753** | −0,2790 |
| 25 % | GPT-98M (baseline) | 125,0 M | 1,2605 | 1,4199 | 1,4866 | 1,6364 | 1,4128 | — |
| 25 % | Dory 2.0 (`k=1`) | 148,4 M | 1,1659 | 1,3046 | 1,3657 | 1,5119 | **1,3028** | −0,1100 |
| 50 % | GPT-98M (baseline) | 250,0 M | 1,1342 | 1,2703 | 1,3304 | 1,4559 | 1,2650 | — |
| 50 % | Dory 2.0 (`k=1`) | 296,7 M | 1,0796 | 1,2078 | 1,2659 | 1,3992 | **1,2064** | −0,0586 |
| 75 % | GPT-98M (baseline) | 375,0 M | 1,0736 | 1,2014 | 1,2596 | 1,3797 | 1,1976 | — |
| 75 % | Dory 2.0 (`k=1 / k=4`) | 392,0 M | 1,0516 / 1,0508 | 1,1750 / 1,1735 | 1,2353 / 1,2338 | 1,3729 / 1,3714 | **1,1773 / 1,1760** | −0,0216 |
| **100 %** | GPT-98M (baseline) | 500,0 M | 1,0491 | 1,1735 | 1,2297 | 1,3424 | **1,1688** | — |
| **100 %** | Dory 2.0 (`k=1`) | 487,0 M | 0,9951 | 1,1049 | 1,1636 | 1,2767 | **1,1071** | −0,0617 |
| **100 %** | Dory 2.0 (`k=2`) | 487,0 M | 0,9929 | 1,1013 | 1,1608 | 1,2732 | **1,1042** | −0,0646 |
| **100 %** | Dory 2.0 (`k=3`) | 487,0 M | 0,9928 | 1,1010 | 1,1606 | 1,2731 | **1,1040** | −0,0648 |
| **100 %** | **Dory 2.0 (`k=4`)** | 487,0 M | **0,9926** | **1,1010** | **1,1605** | **1,2730** | **1,1039** | **−0,0649** |

Todos los JSON oficiales de `lm_eval`, pesos en `safetensors` y `SHA256SUMS` están publicados en la release [dory2-minigolfo-s101](https://github.com/EduardGilM/parametro-golfo/releases/tag/dory2-minigolfo-s101).

## Estudio de escalado de profundidad (H200 en Hugging Face Jobs)

### 1. Escalado elástico en inferencia y extrapolación OOD (`ck_100`, `k = 1..16`)

Evaluando exactamente los mismos pesos (`ck_100`, entrenado en `k ∈ {1..4}`) en una NVIDIA H200 (141 GB):

| `k` | Subcapas ef. | Params activos | ES | CA | GL | EU | **BPB (cond, BF16)** | **BPB (sin cond)** | **COPA media** (`ES/CA/EU`) | Prefill H200 | VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | 26 | 83,1 M | 0,9951 | 1,1049 | 1,1636 | 1,2767 | 1,1071 *(FP32: 1,1070)* | 1,1253 | 52,40 % (`53,2/56,0/48,0`) | 443k tok/s | 1,80 GiB |
| 2 | 38 | 116,6 M | 0,9929 | 1,1013 | 1,1608 | 1,2732 | 1,1042 | 1,1876 | 52,47 % (`53,6/56,4/47,4`) | 300k tok/s | 1,80 GiB |
| 3 | 50 | 150,2 M | 0,9928 | 1,1010 | 1,1606 | 1,2731 | 1,1040 | 1,2684 | 52,60 % (`53,6/56,4/47,8`) | 226k tok/s | 1,80 GiB |
| **4** | **62** | **183,8 M** | **0,9926** | **1,1010** | **1,1605** | **1,2730** | **1,1039** *(FP32: **1,1039**)* | 1,3364 | 52,60 % (`54,0/56,2/47,6`) | 182k tok/s | 1,80 GiB |
| 5 *(OOD)* | 74 | 217,4 M | 0,9929 | 1,1012 | 1,1610 | 1,2734 | 1,1043 | — | — | 152k tok/s | 1,80 GiB |
| 6 *(OOD)* | 86 | 250,9 M | 0,9946 | 1,1033 | 1,1636 | 1,2756 | 1,1063 | 1,4327 | 53,20 % (`54,2/57,0/48,4`) | 130k tok/s | 1,80 GiB |
| 8 *(OOD)* | 110 | 318,1 M | 0,9962 | 1,1053 | 1,1658 | 1,2775 | 1,1082 | 1,4961 | **53,33 %** (`54,6/56,6/48,8`) | 102k tok/s | 1,80 GiB |
| 12 *(OOD)* | 158 | 452,4 M | 1,0038 | 1,1144 | 1,1755 | 1,2864 | 1,1168 | — | — | 71k tok/s | 1,80 GiB |
| 16 *(OOD)* | 206 | 586,7 M | 1,0096 | 1,1211 | 1,1828 | 1,2936 | 1,1233 | — | — | 54k tok/s | 1,80 GiB |

- **El *loop conditioning* evita la divergencia**: desactivarlo (`use_loop_conditioning=False`) degrada el modelo de `1,1039` a `1,3364` en `k=4` y a `1,4961` en `k=8`. Con él activo, el modelo permanece estable hasta `k=16` (206 subcapas efectivas, `1,1233 BPB`, aún `−0,0455` mejor que GPT-98M).
- **Memoria VRAM constante (`1,80 GiB`)**: multiplicar por `7,1×` el cómputo activo (`83,1 M → 586,7 M` parámetros efectivos) mantiene constante el consumo de memoria en inferencia.
- **COPA sigue mejorando en OOD hasta `k=8`**: media zero-shot de `52,40 %` (`k=1`) a `53,33 %` (`k=8`, con `copa_es` pasando de `53,2 %` a `54,6 %`).
- **Mejora uniforme por dominio y longitud (`k=1 → k=4`)**: Wikipedia (`1,1865 → 1,1830`), boletines oficiales (`0,8975 → 0,8948`), documentos `<2 kB` (`1,1017 → 1,0981`), `2–8 kB` (`1,1627 → 1,1593`) y `>8 kB` (`1,1198 → 1,1167`).

### 2. Ramificaciones controladas desde `ck_025` (sin bucles vs `k=1..4` vs `k=1..8` nativo)

Partiendo exactamente del mismo checkpoint intermedio `ck_025` (paso 1.159, `148,4 M` tokens) y ejecutando las continuaciones en NVIDIA H200 con presupuesto estricto `flops_exact ≤ 2,93 × 10¹⁷`:

| Variante | Receta (`switch`, `k_max`, `prior`) | Tokens | `flops_6nd` | `flops_exact` | BPB `k=1` | Mejor BPB | **Δ elástico (`k=1→k_max`)** | OOD (`+4` bucles) | Release |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Control `noloop` | `k=1` fijo (sin bucles) | 500,0 M | 2,468e17 | 2,640e17 | 1,1136 | 1,1136 (`k=1`) | — | — | [noloop-s101](https://github.com/EduardGilM/parametro-golfo/releases/tag/dory2-branch-noloop-s101) |
| **Dory 2.0 (`s=0,50`, `k=1..4`)** | Delayed 50 %, `first_only` | **487,0 M** | 2,929e17 | 3,138e17 | **1,1071** | **1,1039 (`k=4`)** | −0,0032 | `k=8`: +0,0043 | [minigolfo-s101](https://github.com/EduardGilM/parametro-golfo/releases/tag/dory2-minigolfo-s101) |
| Dory 2.0 (`s=0,25`, `k=1..4`) | Switch 25 %, `ones` | 410,2 M | 2,733e17 | **2,930e17** | 1,1239 | 1,1202 (`k=4`) | −0,0037 | `k=8`: +0,0163 | [s25-k4-s101](https://github.com/EduardGilM/parametro-golfo/releases/tag/dory2-branch-s25-k4-s101) |
| Dory 2.0 (`s=0,25`, `k=1..8`) | Switch 25 %, `ones`, **110 subcapas** | 324,7 M | 2,728e17 | **2,930e17** | 1,1523 | 1,1465 (`k=8`) | **−0,0058** | `k=12`: **+0,0008** | [s25-k8-s101](https://github.com/EduardGilM/parametro-golfo/releases/tag/dory2-branch-s25-k8-s101) |

Detalle completo `k=1..8` (+ OOD `k=10, 12`) del modelo entrenado nativamente hasta `k=8` (`dory2-branch-s25-k8-ones-s101`, `324,7 M` tokens, `2,930 × 10¹⁷` FLOPs exactos, FP32 en `k=8`: `1,1465`):

| `k` | Subcapas ef. | Params activos | ES | CA | GL | EU | **Ponderado** | Δ vs `k=1` | Δ vs GPT-98M |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 26 | 83,1 M | 1,0357 | 1,1492 | 1,2099 | 1,3310 | 1,1523 | — | −0,0165 |
| 2 | 38 | 116,6 M | 1,0319 | 1,1444 | 1,2049 | 1,3257 | 1,1478 | −0,0045 | −0,0210 |
| 3 | 50 | 150,2 M | 1,0315 | 1,1439 | 1,2045 | 1,3253 | 1,1473 | −0,0050 | −0,0215 |
| 4 | 62 | 183,8 M | 1,0311 | 1,1435 | 1,2036 | 1,3248 | 1,1468 | −0,0055 | −0,0220 |
| 5 | 74 | 217,4 M | 1,0310 | 1,1432 | 1,2034 | 1,3248 | 1,1467 | −0,0056 | −0,0221 |
| 6 | 86 | 250,9 M | 1,0311 | 1,1431 | 1,2034 | 1,3246 | 1,1466 | −0,0057 | −0,0222 |
| 7 | 98 | 284,5 M | 1,0310 | 1,1431 | 1,2034 | 1,3246 | 1,1466 | −0,0057 | −0,0222 |
| **8** | **110** | **318,1 M** | **1,0309** | **1,1430** | **1,2032** | **1,3244** | **1,1465** | **−0,0058** | **−0,0223** |
| 10 *(OOD)* | 134 | 385,2 M | 1,0312 | 1,1434 | 1,2039 | 1,3250 | 1,1470 | −0,0053 | −0,0218 |
| 12 *(OOD)* | 158 | 452,4 M | 1,0315 | 1,1437 | 1,2040 | 1,3256 | 1,1473 | −0,0050 | −0,0215 |

Conclusiones del compromiso profundidad vs tokens en Minigolfo:
1. **Amplitud elástica y convergencia asintótica**: entrenar nativamente hasta `k=8` casi duplica el rango elástico (`−0,0032 → −0,0058 BPB`), escala monotónicamente de `k=1` a `k=8` en las 4 lenguas y converge casi de forma plana incluso al extrapolar a `k=12` (158 subcapas, solo `+0,0008 BPB`).
2. **Por qué el *delayed switch* al 50 % es óptimo a presupuesto fijo**: en Minigolfo (`~5` tokens/parámetro), activar bucles largos demasiado pronto (`s=0,25`) reduce drásticamente el número de tokens procesados (`487 M → 410 M → 325 M`), penalizando el BPB absoluto (`1,1039 → 1,1202 → 1,1465`). Por el contrario, el *delayed switch* al 50 % aprovecha casi todo el corpus de 500 M tokens y supera en **`−0,0097 BPB`** al control sin bucles de 500 M tokens (`1,1136`), que choca contra el tope de filas de Minigolfo en `2,47 × 10¹⁷` 6ND (`2,64 × 10¹⁷` exactos).

## Arquitectura y contabilidad de cómputo

- **Estructura híbrida `7/12/7`** (`d=640`, 26 subcapas físicas: 11 Gated DeltaProduct `m=3` con `Conv1d(k=4)` y kernel chunkwise WY, 4 GQA NoPE `10/5` cabezas de dim `64`, 11 MLP Squared-ReLU con `d_ff=2.560`, RMSNorm y embeddings compartidos con `lm_head`).
- **Recurrencia latente elástica**: el bloque central de 12 subcapas se repite `k` veces con actualización *adaptive-delta* (`s_i = s_{i-1} + σ(W s̃ + b)·softplus(γ)·(r_i - s_{i-1})`), red de *loop conditioning* sinusoidal sobre `(i/k, min(k, k_max)/k_max)` con modulación AdaLN + adaptadores de rango `r=32`, y costuras de entrada/salida (*loop seam*) con inicialización a cero preservadora de función al cambiar de Fase 1 a Fase 2.
- **Entrenamiento**: AdamW (`lr=1e-3`, `β=(0,9, 0,95)`, `wd=0,1`, BF16), calendario WSD (2 % warmup, meseta, caída `1 − √u` en el último 20 % hasta `0,05×`), lote 128 (`128.000` tokens/paso) y *one-loop override* `f=1/8` en Fase 2.
- **Parámetros y FLOPs (`dory2-640-7-12-7-s101`)**:
  - Parámetros únicos: **`85.679.512`** (`82,29 M` activos en Fase 1 `k=1`; `83,06 M` en `k=1` condicionado; `183,79 M` en `k=4` condicionado; `318,08 M` en `k=8`).
  - FLOPs `6·N_act·D` (contando cada repetición de bucle, `Conv1d`, *adaptive-delta* y adaptadores): **`2,9292 × 10¹⁷`** (baseline `2,9290 × 10¹⁷`).
  - FLOPs exactos incluyendo recurrencia GDP `(4m+2)·H_v·d_v·d_k` y atención causal `2·T·H_q·d_h`: **`3,1379 × 10¹⁷`** (por debajo de los `3,2055 × 10¹⁷` exactos del baseline GPT-98M). El script `train_dory2.py` admite `--budget-mode exact` (por defecto) para acotar también los FLOPs exactos a `≤ 2,929 × 10¹⁷`, tal como se verificó en las ramificaciones `s25-k4` (`2,930 × 10¹⁷`) y `s25-k8` (`2,930 × 10¹⁷`).

## Reproducción desde la raíz

Probado con Python 3.12, PyTorch 2.16.0+cu132, Triton 3.9.0, `transformers==4.57.6`, `datasets==4.4.2`, `lm_eval==0.4.13`, `accelerate==1.16.0`, `peft==0.22.0`, `fla-core==0.6.2` y `flash-linear-attention==0.6.2` (funciona también en CPU/FP32 mediante el fallback WY exacto en PyTorch).

```bash
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests -v
PYTHONPATH=dory2 python -m unittest discover -s dory2 -p "test_*.py" -v

# Entrenamiento completo en Minigolfo (con presupuesto exacto <= 2,93e17)
python dory2/train_dory2.py --etapa minigolfo --arquitectura 7-12-7-d640 \
  --microbatch 32 --microbatch-loop 28 --switch-frac 0.50 --max-loops 4 --eval-on-ckpt

# Evaluación de escalado de profundidad en inferencia sobre cualquier checkpoint
python dory2/eval_dory2.py RUTA/ck_100 --loops 1 2 3 4 5 6 8 --copa --diagnostics
```

## Material de terceros

- Arquitectura y receta inspiradas en [NVIDIA Nemotron-Labs Dory 2.0](https://research.nvidia.com/labs/nemotron/dory2.0/).
- Kernels opcionales de aceleración en GPU de [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (licencia MIT), con fallback exacto propio en PyTorch para CPU y FP32.
- Corpus común [rubenfb23/parametro-golfo-train](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285), tokenizador y examen BPB v1.2 del repositorio.
