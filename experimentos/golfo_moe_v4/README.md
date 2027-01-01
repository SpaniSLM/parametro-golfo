# GolfoMoEV4ForCausalLM (`trust_remote_code=True`, estricto 500.000 filas)

Implementación autocontenida de un Transformer **MoE fino con memoria léxica y morfológica multi-profundidad** (`14` capas, `d=640`, `32` expertos `top-4` con `SplineKAN7` y `F.grouped_mm`), entrenado bajo la regla estricta de **máximo las primeras 500.000 filas** en orden secuencial, sin barajar y **sin repeticiones** (`filas_repetidas = 0`), con pérdida NLL uniforme (`byte_balance_beta = 0,0`).

## Arquitectura (`golfo_moe_v4_14l_d640_32e_500m`)

| Componente | Especificación |
|---|---|
| Tronco | `14` capas, `d=640`, GQA `10Q / 2KV` (`attn_dim=640`, `head_dim=64`), embeddings desatados, RoPE `10.000`, QK-Norm, contexto fijo `1.000` |
| Aislamiento por documento y lote | `doc_id = (input_ids == 1).cumsum(-1)` en atención (`FlexAttention` / SDPA `docmask`), Canon-A/C (`k=4`), *SmearGate*/`lag2`, tablas léxicas, `Engram`, `ROSA`, puntero y sufijos. Verificado frente a fugas de futuro, `<eos>` y fila vecina (`0,000e+00`) |
| Mejoras de bloque | XSA (*Exclusive Self-Attention*), Gated Attention, Value Residuals (`v0`), saltos simétricos U-Net, residual `x0` y `ReadoutSkip` |
| FFN / MoE | `14/14` capas MoE con 1 experto compartido con puerta (`768`) + `32` expertos (`576`, `top-4`) en tensores contiguos 3D con `F.grouped_mm` BF16 y `SplineKAN7` compartida |
| Balanceo MoE | Router FP32 + `e_score_correction_bias` (`gamma=0,005`, congelado al 90 %) + `router_z_loss=5e-4` + pérdida auxiliar Switch (`0,005`) |
| Memoria léxica, morfológica y contextual | `lex_v5` (8 tablas coprimas `262.144 × 64` con mapas UTF-8 ByteLevel `canon_id`, `suffix3` y `prefsuf` persistentes) + `PLE-32` en capas `1..13` + **DeepSeek Engram** en capas `[2, 6, 10]` (4 tablas `131.072 × 48` con *context gating* y conv `<eos>`) + `ROSA` causal en 2 profundidades (`L0` y `L7`) |
| Salida adaptativa de 8 ramas | Cabeza generativa (`softcap=30,0`, calibración afín, `logit_z_loss=1e-4`) + puntero multicapa (`2` cabezas × `64`, `null-key`, 32 *buckets* logarítmicos, sesgo de frecuencia) + 5 ramas de continuación exacta de sufijos (`1..5-6g`) con NLL exacta integrada en Chunked Linear CE |
| Optimizador y agenda | **NorMuon V5** (`lr=0,010`, `wd=0,02`, `ns_trunk=5`, `ns_experts=3`, **Cautious WD**) + AdamW (`wd=0,0` en tablas hash/embeddings/PLE/Engram/SplineKAN7/escalares), `batch=64`, WSD `1-sqrt` (`decay_frac=0,40`, `floor=0,005`) + **EMA `max(1/paso, 0,0025)`** |

## Presupuesto de parámetros y auditoría estricta de FLOPs

- **Parámetros totales:** `591.346.465`
  - Activos matriciales (`matmul`): `81.642.945`
  - Tablas de consulta (`embed_tokens`, `lex_v5`, `PLE`, `Engram`): `220.689.760`
  - Expertos inactivos: `289.013.760`
- **Datos:** `483.584` filas (`483.584.000` tokens, **`0,9672` épocas**, **`filas_repetidas = 0`**), shard 0 en orden estricto (`rev afaac338583a34e7437504a26f2bfb12f7424285`).
- **Auditoría estricta de FLOPs (`≤ 3,00 × 10¹⁷`):** **`2,9759 × 10¹⁷`** (`297.590.731.476.328.076`):
  - `6 × N_mm × D`: `2,3689 × 10¹⁷`
  - Atención causal desacoplada + recomputación: `2,6023 × 10¹⁶ + 4,3372 × 10¹⁵`
  - Puntero causal (`2 × 64`): `3,7139 × 10¹⁴`
  - Optimizador (NorMuon V5 NS5/NS3 sobre todos los expertos + AdamW + clip + EMA): `2,8863 × 10¹⁶`
  - Reserva escalar/ROSA/sufijos/Canon/índices: `1,1087 × 10¹⁵`

## Resultados oficiales (`spanislm_bpb_heldout` v1.2, `lm_eval 0.4.13`, `transformers 4.57.6`, `prefix_token_id=1`, `max_length=1000`, `batch_size=32`)

### Ejecución completa Minigolfo (`v4_500k_14l_d640_32e_s101`, semilla `101`, 1× NVIDIA L4)

- **Pesos públicos (HF):** `a-vogel/minigolfo-golfo-moe-v4-14l-d640-32e-s101` @ `bf55413edc3827f323a4b7c51d7e69485cdc3e9f`
- **Hardware / tiempo / rendimiento / VRAM:** 1× `NVIDIA L4`, `11,991 h` GPU (`43.169 s`), `11.202 tok/s` medios, `18,44 GiB` VRAM pico.
- **Salud final del router (paso `7.556`):** `dead_experts = 0`, `router_max_load = 1,479`, `router_avg_max_load = 1,254`, `router_min_load = 0,568`, `router_entropy = 3,114`, `bias_abs_max = 0,1483`.

| Corte | Tokens (`ep`) | ES (0,40) | CA (0,20) | GL (0,20) | EU (0,20) | **BPB Ponderado** |
|---|---:|---:|---:|---:|---:|---:|
| `ck_010` (EMA) | 48,4 M (`0,10×`) | 1,1446 | 1,2830 | 1,3368 | 1,4606 | **1,2739** |
| `ck_025` (EMA) | 120,9 M (`0,24×`) | 0,9968 | 1,1135 | 1,1685 | 1,2836 | **1,1118** |
| `ck_050` (EMA) | 241,8 M (`0,48×`) | 0,9360 | 1,0364 | 1,0927 | 1,1936 | **1,0389** |
| `ck_075` (EMA) | 362,7 M (`0,73×`) | 0,9047 | 0,9989 | 1,0533 | 1,1530 | **1,0029** |
| **`ck_100` (EMA)** | **483,6 M (`0,97×`)** | **0,8857** | **0,9770** | **1,0309** | **1,1246** | **0,9808** |
| `ck_100_raw` (ref. sin EMA) | 483,6 M (`0,97×`) | 0,8852 | 0,9762 | 1,0300 | 1,1238 | **0,9801** |

- **Comparación frente al baseline (`1,1688`):** `−0,1880` BPB (**−16,08 %**) con `0` filas repetidas y `byte_balance_beta = 0,0`.
- **Ablación previa al 10 % (`756` pasos, `48,4 M` tokens):** `1,2200` BPB (`ck_100_raw`). En esa prueba se detectó una condición de carrera en `EMAHelper.update` al usar `--ema-device cpu` con `non_blocking=True` (corregida antes del entrenamiento completo y cubierta con test de regresión en `test_golfo_moe_v4.py`).

## Qué hemos aprendido y siguientes pasos

1. **Con `0,97×` épocas y pérdida uniforme (`beta = 0,0`), la arquitectura escala fuerte:** frente a nuestro V3 (`0,9764` con `809,2 M` tokens), V4 se queda a solo `+4,4 mBPB` usando un **40 % menos de tokens** (`483,6 M`), y logra `ES = 0,8857` (en línea con los mejores runs de `1,0×` época y por delante de `morfmore-v2-500` `1,0027` en `−21,9 mBPB`).
2. **Dónde se dejó margen:** sin reponderación de idioma (`beta = 0,0`), las lenguas cooficiales (`EU = 1,1246`, `GL = 1,0309`, `CA = 0,9770`) concentran casi toda la brecha frente a runs de `1,0×` reponderados (`alberti-v3`, `EU = 1,1083`). Además, los envíos recientes (`alberti-v4`, `picaro-v3`, `llull-v2`, `moe128-sobre-alberti-v4`) demuestran que bajar a `d=512` para hacer **`1,5×` épocas con regularización** (`lex_dropout`, `resid_dropout`, `wd_pairs`) y **expertos de grano aún más fino (`128 × 160 top-6`)** aporta mejoras adicionales consistentes.
3. **EMA vs raw en cola `1-sqrt`:** igual que en V3 (`0,9760` vs `0,9764`), `ck_100_raw` (`0,9801`) supera ligeramente a `ck_100` EMA (`0,9808`, `−0,7 mBPB`). Se publica la trayectoria consistente de 5 cortes EMA en el envío formal y se cita `ck_100_raw` como referencia.

## Verificación y entrenamiento

```bash
# 1. Suite de tests (presupuesto, aislamiento PR #149, equivalencia chunked NLL,
#    recarga AutoModelForCausalLM + lm_eval, grouped_mm vs loop, SDPA vs FlexAttention,
#    particionado NorMuon V5 + Cautious WD + regresión EMA CPU)
python experimentos/golfo_moe_v4/test_golfo_moe_v4.py

# 2. Entrenamiento completo Minigolfo (calcula automáticamente los 7.556 pasos legales <= 3e17)
python experimentos/golfo_moe_v4/train_v4.py \
    --preset golfo_moe_v4_14l_d640_32e_500m \
    --batch 64 --microbatch 8 \
    --lr-muon 0.010 --weight-decay 0.02 \
    --ns-trunk 5 --ns-experts 3 \
    --decay-frac 0.40 --floor 0.005 \
    --bias-gamma 0.005 --router-z-coef 5e-4 --logit-z-coef 1e-4 --aux-loss-coef 0.005 \
    --ema-rate 0.0025 --ema-device cpu --attn-mask-mode flex \
    --byte-balance-beta 0.0 \
    --semilla 101 \
    --save-resume-every 500 \
    --salida resultados/v4_500k_14l_d640_32e_s101
```

## Atribuciones (Apache-2.0)

- Memoria léxica (`lex_v5`, mapas UTF-8 ByteLevel), `SplineKAN7`, `PLE`, puntero causal multicabeza y continuación de sufijos: inspirados en **Cauce Léxico** y **Lexical SplineKAN** (`@EduardGilM`, PR #48 y #89), **N-gram PLE** (`@Jamarlli`, PR #98), **Pícaro v2** (`@ArthurOstapenko`, PR #111), **Machado / alberti** (`@Iznardo`, PR #131) y **Engram-MoE-20M** (`@hsilvosa`, PR #124).
- Máscara causal por documento (`docmask`): inspirada en **R5** (`@LManuXx`, PR #92).
- Optimizador **NorMuon V5** vectorizado para tensores 3D de expertos y Cautious WD: adaptado de **NorMuon V4/V5** (`@maarcoscuesta18`, PR #67 y #108) y `KellerJordan/modded-nanogpt`.
- Value Residuals, saltos U-Net, Canon Conv1d, DeepSeek-V3 (`e_score_correction_bias`) y DeepSeek Engram: inspirados en `modded-nanogpt`, `ResFormer`, `openai/parameter-golf` y DeepSeek.
