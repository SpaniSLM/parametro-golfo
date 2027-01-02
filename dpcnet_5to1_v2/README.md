# DPCNet 5:1 v2 para Parámetro Golfo

Evolución arquitectónica de [DPCNet 5:1 (PR #41)](https://github.com/cervanteslabs/parametro-golfo/pull/41) (**10 capas `DPCNetMixer v2` + 2 capas Softmax RoPE GQA-4** en las capas `5` y `10`, proporción `5:1`) con **92.778.018** parámetros totales y activos (`−1,20 M` frente a v1), embeddings compartidos y **18× menos KV-cache** que el baseline GPT-98M (`2.048 B/tok` en BF16 frente a `36.864 B/tok`, más `14,76 MB` de estado recurrente fijo `O(1)`).

Los cambios están **exclusivamente dentro de `DPCNetMixer`** (sin tocar `SwiGLU`, `GQA-4`, embeddings ni `lm_head`) y corrigen dos patologías estructurales medidas sobre el checkpoint entrenado de v1 (`500 M` tokens):

1. **Rama A — `DeltaProduct R = 2` multiescala:** en v1, el techo rígido de olvido `exp(-0,05·σ(g₃))` saturaba `σ(g₃) > 0,95` en el `68,50 %` de las actualizaciones (semivida mínima fija de `13,86` tokens). v2 sustituye esa ley por `u = softplus(g₃)`, `λ = u / (1 + u)` con inicialización geométrica de semividas por cabeza (`98 → 2` tokens), llevando la saturación a `0,001 %` y permitiendo especialización real (`209,8` tok en cabeza lenta frente a `1,04` tok en rápida) sin añadir parámetros ni FLOPs.
2. **Rama B — Diagonal de escritura firmada y bajo rango (`r = d/32 = 24`):** en v1, la recurrencia multiplicativa pura `s_t = (1 − 2σ(5b_t))·s_{t-1}` colapsaba a cero en el `98,99 %` de los canales al final de la ventana. v2 usa una proyección lineal de rango `24` (`−1,20 M` parámetros en 10 capas) con escritura firmada `s_t = f_t·s_{t-1} + (1 − |f_t|)·v_t` e inicialización de retención larga (`b = −1,6`) en `1/8` de los canales (`24` canales), reduciendo los ceros finales al `0,00 %` y conservando `40,0 %` de retención a 64 pasos (y `100 %` de paridad OOD a 4096 en ensayos dedicados).
3. **Rama C — `VerifiedPKMCache` (`LRU-816`):** sin cambios respecto a v1.

## Presupuesto de cómputo (Minigolfo)

| Concepto | Valor |
|---|---:|
| Parámetros totales / activos | `92.778.018` / `92.778.018` (`−1.196.160` vs v1) |
| Tokens de entrenamiento (semilla `101`) | `499.968.000` (`7.812` pasos × `64` × `1.000`) |
| FLOPs aproximación `6·N·D` | `2,7832 × 10¹⁷` |
| FLOPs fórmula + reserva scan B | `2,9285 × 10¹⁷` |
| **FLOPs conservadores (con centroides PKM completos)** | **`2,9433 × 10¹⁷`** (`≤ 3,0 × 10¹⁷`, margen `1,89 %`) |
| Estado recurrente fijo DPCNet (10 capas) | `14.759.000` bytes (`14,08 MiB`) |
| KV-cache GQA-4 (2 capas, BF16) | `2.048 B/tok` (`18×` menor que MHA 12L) |
| Hardware (1× NVIDIA H200 141 GB HBM3e, `microbatch=64`) | `~252k tok/s` (`~33 min` entrenamiento, `~39 min` con cortes y subidas) |

## Resultados en Minigolfo (semilla 101)

### Evaluación oficial `lm_eval 0.4.13` sobre `ck_100` (600 documentos, `prefix_token_id=1`, sin `--limit`)

| Modelo (`ck_100`, 500 M tok) | Params | ES | CA | GL | EU | **Ponderado ↓** | Δ vs GPT-98M | Δ vs v1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline GPT-98M | 98,00 M | 1,0491 | 1,1735 | 1,2297 | 1,3424 | **1,1688** | — | — |
| DPCNet 5:1 v1 (`lm_eval` FP32) | 93,97 M | 1,0185 | 1,1344 | 1,1995 | 1,3127 | **1,1367** | −0,0321 (−2,75 %) | — |
| **DPCNet 5:1 v2 (`lm_eval` FP32)** | **92,78 M** | **1,0113** | **1,1257** | **1,1902** | **1,3015** | **1,1280** | **−0,0408 (−3,49 %)** | **−0,0087** |
| **DPCNet 5:1 v2 (`lm_eval` BF16)** | **92,78 M** | **1,0112** | **1,1259** | **1,1902** | **1,3016** | **1,1280** | **−0,0408 (−3,49 %)** | **−0,0088** |

### Evolución de los 5 cortes (ventanas `lm_eval` sobre los 600 documentos oficiales)

| Corte | Tokens | ES | CA | GL | EU | **v2 Ponderado ↓** | GPT-98M | Δ vs GPT-98M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `10 %` (`ck_010`) | 50 M | 1,3130 | 1,4775 | 1,5489 | 1,7137 | **1,4732** | 1,8543 | −0,3811 |
| `25 %` (`ck_025`) | 125 M | 1,1750 | 1,3224 | 1,3904 | 1,5353 | **1,3196** | 1,4128 | −0,0932 |
| `50 %` (`ck_050`) | 250 M | 1,0887 | 1,2158 | 1,2798 | 1,4098 | **1,2166** | 1,2650 | −0,0484 |
| `75 %` (`ck_075`) | 375 M | 1,0339 | 1,1532 | 1,2195 | 1,3366 | **1,1554** | 1,1976 | −0,0422 |
| **`100 %` (`ck_100`)** | **500 M** | **1,0113** | **1,1257** | **1,1902** | **1,3015** | **1,1280** | **1,1688** | **−0,0408** |

## Artefactos publicados

Los cinco checkpoints completos en formato Hugging Face (`ck_010.zip`..`ck_100.zip`), el JSON oficial de `lm_eval 0.4.13` (`results_ck_100.json`), los logs de entrenamiento (`log.jsonl`), las sondas internas (`probe_ck100_v2.json`), `resumen.json` y `SHA256SUMS` están publicados en la Release:

- [https://github.com/EduardGilM/parametro-golfo/releases/tag/dpcnet-5to1-v2-minigolfo-s101](https://github.com/EduardGilM/parametro-golfo/releases/tag/dpcnet-5to1-v2-minigolfo-s101)

## Replicar entrenamiento y evaluación

Desde la raíz del repositorio (con el entorno indicado en `AGENTS.md`):

```bash
# Entrenar minigolfo (1 GPU H100/H200/A100; usar --microbatch 64 en H200 141 GB o 32 en H100 80 GB)
python dpcnet_5to1_v2/train.py --etapa minigolfo --microbatch 32 --salida resultados/dpcnet_5to1_v2

# O con múltiples GPUs (DDP)
torchrun --nproc_per_node=4 dpcnet_5to1_v2/train.py --etapa minigolfo --microbatch 8 --salida resultados/dpcnet_5to1_v2

# Evaluar el checkpoint final con el comando oficial
lm_eval --model hf \
  --model_args pretrained=resultados/dpcnet_5to1_v2/ck_100,trust_remote_code=True,prefix_token_id=1 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size 8 --output_path resultados/lm_eval_dpcnet_5to1_v2_ck100
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/lm_eval_dpcnet_5to1_v2_ck100
```

## Pruebas unitarias

```bash
python -m unittest discover -s dpcnet_5to1_v2 -p "test_*.py" -v
```

Comprueba recuento exacto de parámetros (`92.778.018`), presupuesto conservador de FLOPs, inicializaciones de A y B, causalidad estricta (forward y gradiente futuro cero), equivalencia streaming (`use_cache=True`), longitudes arbitrarias, recarga Hugging Face en BF16 y paridad de gradientes Triton vs Torch.
