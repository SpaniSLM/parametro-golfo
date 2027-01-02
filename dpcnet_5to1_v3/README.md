# DPCNet 5:1 v3 para Parámetro Golfo

Evolución de [DPCNet 5:1 v2 (PR #79)](https://github.com/cervanteslabs/parametro-golfo/pull/79) y [DPCNet 5:1 v1 (PR #41)](https://github.com/cervanteslabs/parametro-golfo/pull/41) (**10 capas `DPCNetV3Mixer` + 2 capas Softmax RoPE GQA-4** en las capas `5` y `10`, proporción `5:1`) con **92.778.787** parámetros totales y activos (`+769` frente a v2, `−1,20 M` frente a v1, `−5,22 M` frente a GPT-98M), embeddings compartidos y **18× menos KV-cache** que el baseline GPT-98M (`2.048 B/tok` en BF16 frente a `36.864 B/tok`, más `16,30 MB` de estado fijo `O(1)`).

## Cambio arquitectónico único frente a v2 (inspirado en ROSA de RWKV-8)

El único cambio está **exclusivamente dentro del mezclador de la capa 0** (`DPCNetV3Mixer`, sin tocar `SwiGLU`, `GQA-4`, embeddings, `lm_head`, ni las ramas A/B/C de v2):

- **Lector causal de sucesor de trigrama (`CausalTrigramReader`, `W = 1.000`, `cap = 0,5`):** sobre la entrada normalizada `x_t` de la capa 0, busca el final estrictamente anterior más reciente `j ∈ [max(2, t − W), t − 1]` cuyo trigrama `(x_{j-2}, x_{j-1}, x_j)` coincide exactamente con `(x_{t-2}, x_{t-1}, x_t)` (prefiltro rápido de firma de 64 bits con 4 coordenadas en BF16 + verificación exacta de los 3 vectores completos en su precisión original, `0` colisiones) e inyecta el sucesor `x_{j+1}` como residual con puerta inicializada a cero:
  `C'_t = C_t + m_t · 0,5 · tanh(wᵀ x_t + b) · x_{j+1}` (`w = 0, b = 0` al inicio, identidad exacta con v2 en el paso 0).
- **Por qué en la capa 0 y como residual (no en logits):** al aportar la representación del sucesor al flujo residual temprano (en lugar de mezclar probabilidades sobre el softmax), descarga capacidad en las capas superiores y mejora tanto los tokens repetidos como los nuevos y la validación Web/Wikipedia. En streaming mantiene un anillo circular acotado de `W + 2 = 1.002` vectores (`1,54 MB` en BF16, estado `O(1)` en `T`).
- **Efecto medido en posición dentro de la ventana:** en v1 y v2 la ventaja frente al baseline GPT-98M decaía hacia el final de la ventana (`pos 900–999`: retención `49,7 %` en v1 y `57,8 %` en v2; en gallego `−0,0068` y `−0,0163`). En **v3** la ventaja entre `pos 300` y `pos 999` queda **prácticamente plana** (`−0,0455 → −0,0447`, retención global **`80,7 %`**; en gallego `pos 900–999` pasa a **`−0,0493`**, `×7,3` sobre v1 y `×3,0` sobre v2).

## Presupuesto de cómputo (Minigolfo)

| Concepto | Valor |
|---|---:|
| Parámetros totales / activos | `92.778.787` / `92.778.787` (`+769` vs v2, `−1.195.391` vs v1) |
| Tokens de entrenamiento (semilla `101`) | `499.968.000` (`7.812` pasos × `64` × `1.000`) |
| FLOPs aproximación `6·N·D` | `2,7832 × 10¹⁷` |
| FLOPs fórmula + reservas B y trigrama | `2,9290 × 10¹⁷` |
| **FLOPs conservadores (con centroides PKM completos + reserva entera `64·W`)** | **`2,9437 × 10¹⁷`** (`≤ 3,0 × 10¹⁷`, margen `1,88 %`) |
| Estado fijo DPCNet (10 capas + anillo L0 BF16) | `16.298.072` bytes (`15,54 MiB`) |
| KV-cache GQA-4 (2 capas, BF16) | `2.048 B/tok` (`18×` menor que MHA 12L) |
| Hardware (1× NVIDIA H200 141 GB HBM3e, `microbatch=64`) | `~253k tok/s` sostenidos (`2.201 s` / `0,61 GPU·h` totales con cortes, subidas y `lm_eval`) |

## Resultados en Minigolfo (semilla 101)

### Evaluación oficial `lm_eval 0.4.13` sobre `ck_100` (600 documentos, `prefix_token_id=1`, sin `--limit`)

| Modelo (`ck_100`, 500 M tok) | Params | ES | CA | GL | EU | **Ponderado ↓** | Δ vs GPT-98M | Δ vs v2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline GPT-98M | 98,00 M | 1,0491 | 1,1735 | 1,2297 | 1,3424 | **1,1688** | — | — |
| DPCNet 5:1 v1 (PR #41) | 93,97 M | 1,0185 | 1,1344 | 1,1995 | 1,3127 | **1,1367** | −0,0321 (−2,75 %) | — |
| DPCNet 5:1 v2 (PR #79) | 92,78 M | 1,0113 | 1,1257 | 1,1902 | 1,3015 | **1,1280** | −0,0408 (−3,49 %) | — |
| **DPCNet 5:1 v3 (`lm_eval` FP32)** | **92,78 M** | **1,0054** | **1,1212** | **1,1800** | **1,2970** | **1,1218** | **−0,0470 (−4,02 %)** | **−0,0062** |

### Evolución de los 5 cortes (ventanas `lm_eval` sobre los 600 documentos oficiales)

| Corte | Tokens | ES | CA | GL | EU | **v3 Ponderado ↓** | v2 | GPT-98M | Δ vs GPT-98M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10 %` (`ck_010`) | 50 M | 1,2982 | 1,4662 | 1,5300 | 1,6992 | **1,4584** | 1,4732 | 1,8543 | −0,3959 |
| `25 %` (`ck_025`) | 125 M | 1,1666 | 1,3148 | 1,3784 | 1,5255 | **1,3104** | 1,3196 | 1,4128 | −0,1024 |
| `50 %` (`ck_050`) | 250 M | 1,0814 | 1,2097 | 1,2701 | 1,4026 | **1,2090** | 1,2166 | 1,2650 | −0,0560 |
| `75 %` (`ck_075`) | 375 M | 1,0277 | 1,1483 | 1,2094 | 1,3310 | **1,1488** | 1,1554 | 1,1976 | −0,0488 |
| **`100 %` (`ck_100`)** | **500 M** | **1,0054** | **1,1212** | **1,1800** | **1,2970** | **1,1218** | **1,1280** | **1,1688** | **−0,0470** |

### BPB ponderado por posición dentro de la ventana (`ck_100`, FP32 + Triton)

| Posición | Baseline | Puro (`W=0`) | `5:1 v1` | `5:1 v2` | **`5:1 v3`** | Δ `v3 − Base` |
|---|---:|---:|---:|---:|---:|---:|
| `0–99` | 1,2820 | 1,2697 | 1,2394 | 1,2297 | **1,2266** | −0,0554 |
| `300–399` | 1,1516 | 1,1465 | 1,1174 | 1,1091 | **1,1060** | −0,0455 |
| `600–699` | 1,1460 | 1,1451 | 1,1181 | 1,1087 | **1,1010** | −0,0450 |
| `900–999` | 1,1572 | 1,1618 | 1,1360 | 1,1269 | **1,1124** | **−0,0447** |

## Artefactos publicados

Los cinco checkpoints completos en formato Hugging Face (`ck_010.zip`..`ck_100.zip`), el JSON oficial de `lm_eval 0.4.13` (`results_ck_100.json`), los logs (`log.jsonl`), los 5 cortes (`eval_cuts.json`), las sondas internas (`probe_ck100_v3.json`), `resumen.json` y `SHA256SUMS` están publicados en la Release:

- [https://github.com/EduardGilM/parametro-golfo/releases/tag/dpcnet-5to1-v3-minigolfo-s101](https://github.com/EduardGilM/parametro-golfo/releases/tag/dpcnet-5to1-v3-minigolfo-s101)

## Replicar entrenamiento y evaluación

Desde la raíz del repositorio (con el entorno indicado en `AGENTS.md`):

```bash
python dpcnet_5to1_v3/train.py --etapa minigolfo --microbatch 32 --salida resultados/dpcnet_5to1_v3

lm_eval --model hf \
  --model_args pretrained=resultados/dpcnet_5to1_v3/ck_100,trust_remote_code=True,prefix_token_id=1 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size 8 --output_path resultados/lm_eval_dpcnet_5to1_v3_ck100
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/lm_eval_dpcnet_5to1_v3_ck100
```

## Pruebas unitarias

```bash
python -m unittest discover -s dpcnet_5to1_v3 -p "test_*.py" -v
```

Comprueba recuento exacto de parámetros (`92.778.787`), presupuesto conservador de FLOPs minigolfo y golfo, inicialización cero de la puerta del trigrama, causalidad estricta (forward y gradiente futuro cero), equivalencia streaming (`use_cache=True` paso a paso y por bloques), desbordamiento circular del anillo, longitudes arbitrarias, recarga Hugging Face en BF16 y paridad de gradientes Triton vs Torch a `d=768, W=1000` incluyendo rechazo de colisiones.
