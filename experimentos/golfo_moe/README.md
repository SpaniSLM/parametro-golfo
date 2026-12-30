# GolfoMoEForCausalLM (Vía 2 custom autocontenida, `trust_remote_code=True`)

Implementación autocontenida de un Transformer **Chinchilla-MoE** (`14` capas, `d=512`, `48` expertos finos `ReLU²` con `F.grouped_mm`) combinado con memoria léxica, máscara causal por documento, puntero causal de copia multicabeza, **NorMuon V5** y **EMA**.

## Arquitectura (`golfo_moe_v3_14l_48e`)

| Componente | Especificación |
|---|---|
| Tronco | `14` capas, `d=512`, GQA `8Q / 2KV` (`head_dim=64`), RoPE `10.000`, QK-Norm + `q_gain` por cabeza, contexto fijo `1.000` |
| Aislamiento por documento | `doc_id = (input_ids == 1).cumsum(-1)` aplicado en atención (`docmask` via SDPA / `FlexAttention`), Canon `Conv1d(k=4)`, *SmearGate*, *BigramHash* y puntero de copia |
| Mejoras de bloque | XSA (*Exclusive Self-Attention*), Gated Attention (`2·sigmoid`), Value Residuals (`v0`), saltos simétricos U-Net y residual `x0` |
| FFN / MoE | Capa 0 densa `ReLU² (2.048)`; capas 1–13 MoE con 1 experto compartido `ReLU² (512)` + `48` expertos `ReLU² (384, top-4)` despachados sin relleno con `F.grouped_mm` |
| Balanceo MoE | Router FP32 + `e_score_correction_bias` (congelado al 90 %) + `router_z_loss=1e-3` + pérdida auxiliar Switch ligera (`0,005`) |
| Memoria léxica y copia | *SmearGate* + *BigramHash* (`65.536 × 64`) + puntero causal de copia (`4 × 32`) con NLL exacta de mezcla integrada en **Chunked Linear CE** con *logit soft-capping* (`30,0`) |
| Optimizador y promedio | **NorMuon V5** (`lr=0,010`, `wd=0,02`, `ns_trunk=5`, `ns_experts=3`, `strength=0,25`, `adapt=0,05`) + AdamW por grupos + WSD `1-sqrt` (25 %, `floor=0,03`) + **EMA `max(1/paso, 0,005)`** |

## Presupuesto de parámetros y auditoría estricta de FLOPs

- **Parámetros totales:** `285.120.510`
- **Parámetros activos (incluyendo `embed_tokens` y tabla `bigram_embed`):** `60.200.958` (`47.618.046` en proyecciones matmul)
- **Pasos y tokens legales automáticos (`batch=64`, `≤ 0,992 × 3,00 × 10¹⁷`):** `12.643` pasos (`809.152.000` tokens)
- **`6ND` activos:** `2,9227 × 10¹⁷` FLOPs (`≤ 3,00 × 10¹⁷`)
- **Auditoría estricta total:** **`2,9759 × 10¹⁷` FLOPs** (`≤ 3,00 × 10¹⁷`), sumando proyecciones activas (`6·N_mm·D`), atención causal `6(T+1)dLD`, recomputación `(T+1)dLD`, puntero causal `4×32`, Newton-Schulz sobre todos los expertos (`2,27 × 10¹⁶`), AdamW, recorte, EMA y reserva escalar, sin descuentos por BF16.

## Resultados oficiales (`spanislm_bpb_heldout` v1.2, `lm_eval 0.4.13`, `transformers 4.57.6`, `prefix_token_id=1`, `max_length=1000`)

### Ejecución completa Minigolfo (`v3_custom_14l_48e_s101`, semilla `101`, 1× NVIDIA L4)

- **Tiempo / rendimiento / VRAM:** `8,607 h` GPU (`30.986 s`), `26.114 tok/s`, `16,38 GiB` VRAM pico.
- **Salud final del router (paso `12.643`):** `dead_experts = 0 / 624`, `router_avg_max_load = 1,363`, `router_max_load = 1,635`, `router_min_load = 0,323`, `router_aux_loss = 1,0275`.

| Corte | Tokens | ES (0,40) | CA (0,20) | GL (0,20) | EU (0,20) | **BPB Ponderado** |
|---|---:|---:|---:|---:|---:|---:|
| `ck_010` (EMA) | 80,9 M | 1,0609 | 1,1873 | 1,2418 | 1,3724 | **1,1847** |
| `ck_025` (EMA) | 202,3 M | 0,9783 | 1,0854 | 1,1434 | 1,2557 | **1,0882** |
| `ck_050` (EMA) | 404,6 M | 0,9366 | 1,0377 | 1,0947 | 1,2010 | **1,0414** |
| `ck_075` (EMA) | 606,9 M | 0,9202 | 1,0145 | 1,0728 | 1,1746 | **1,0205** |
| **`ck_100` (EMA)** | **809,2 M** | **0,8825** | **0,9691** | **1,0269** | **1,1212** | **0,9764** |
| `ck_100_raw` (ref. sin EMA) | 809,2 M | 0,8821 | 0,9688 | 1,0265 | 1,1206 | **0,9760** |

*Ablación previa al 10 % (`1.250` pasos, `80,0 M` tokens):* `1,1853` BPB (`ck_100_raw`) / `1,1893` (EMA `0,005`), con `0 / 624` expertos muertos.

## Verificación y entrenamiento

```bash
# 1. Suite completa de tests (presupuesto, causalidad + aislamiento <eos>, equivalencia chunked NLL,
#    recarga AutoModelForCausalLM + lm_eval --batch_size 4, grouped_mm vs loop, SDPA vs FlexAttention, NorMuon + EMA)
python experimentos/golfo_moe/test_golfo_moe.py --bench --preset golfo_moe_v3_14l_48e --microbatch 16

# 2. Entrenamiento completo Minigolfo (calcula automáticamente los pasos máximos legales <= 3e17)
python experimentos/golfo_moe/train.py \
    --preset golfo_moe_v3_14l_48e \
    --batch 64 --microbatch 16 \
    --optim normuon --lr-muon 0.010 --weight-decay 0.02 \
    --ns-trunk 5 --ns-experts 3 \
    --schedule wsd --decay-frac 0.25 --decay-shape sqrt --floor 0.03 \
    --bias-gamma 0.003 --z-loss-coef 0.001 --aux-loss-coef 0.005 \
    --ema-rate 0.005 --attn-mask-mode flex \
    --semilla 101 \
    --salida resultados/v3_custom_14l_48e_s101
```

## Atribuciones (Apache-2.0)

- Memoria léxica (*BigramHash* + *SmearGate*), puntero causal multicabeza de copia y EMA: inspirados en **Cauce Léxico** (`@EduardGilM`, PR #48) y **Cauce-MoE** (`@maarcoscuesta18`, PR #108), y en `openai/parameter-golf`.
- Máscara causal por documento en el tronco (`docmask`): inspirada en **R5** (`@LManuXx`, PR #92).
- Optimizador **NorMuon V5** vectorizado para GQA y expertos apilados: adaptado de **NorMuon V4/V5** (`@maarcoscuesta18`, PR #67 y #108) y `KellerJordan/modded-nanogpt`.
- Value Residuals, saltos U-Net, Canon Conv1d y balanceo `e_score_correction_bias`: inspirados en `modded-nanogpt`, `ResFormer` y `DeepSeek-V3`.
