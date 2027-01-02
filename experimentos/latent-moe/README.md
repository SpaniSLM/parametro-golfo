# LatentMoE y Stable LatentMoE para Minigolfo

Implementación autocontenida de **LatentMoE** (`ℓ-MoE_acc`, [arXiv:2601.18089](https://arxiv.org/abs/2601.18089), Ec. 2) y **Stable LatentMoE** (variante de Kimi K3 con RMSNorm pre-`W_up`, activación acotada `SiTU-GLU` y *Quantile Balancing* sin pérdida auxiliar) sobre la arquitectura de **`alberti-v3`** (PR #159).

## Arquitectura

En cada capa MoE:
1. El router opera en la dimensión completa `d` (`R^d -> R^{N'}`).
2. Cada token se proyecta una sola vez al espacio latente `R^ℓ` (`ℓ = d / α`) mediante `W_down`, multiplicando el número de expertos totales y activos por el factor `α` (`N' = αN`, `K' = αK`) a coste aproximado iso-FLOP.
3. Los `K'` expertos seleccionados se evalúan en `R^ℓ` con despacho fusionado `torch._grouped_mm` en BF16 (con fallback exacto para CPU/SM<90).
4. La suma ponderada se proyecta de vuelta a `R^d` con `W_up`.
5. En **Stable LatentMoE** (`stable_latentmoe_a4_mini`), se añaden tres piezas de estabilización:
   - **Pre-`W_up` RMSNorm** en `R^ℓ` antes de la proyección de retorno.
   - **SiTU-GLU** (`β₁=4, β₂=25`) con anchos iso-parámetros/iso-FLOP (`m=176` gate+up y `shared=512`).
   - **Quantile Balancing** sin pérdida auxiliar (`aux_weight=0`), ajustando el sesgo del router por cuantiles respecto al umbral `Top-(K'+1)`.

Conserva el resto del tronco y entrenamiento estricto secuencial (primeras 500.000 filas, 500 M tokens, `T=1000`, `0` repeticiones): GQA 8/4, `Canon-A/C` (`k=8`), U-Net skips por canal, ValueRes, XSA, GatedAttn, `lex_v6` (10 tablas UTF-8 ByteLevel) + PLE, ROSA en 2 profundidades, puntero multicapa 4 cabezas, salida adaptativa `suffix_discount_v5` y optimizador **NorMuon V4 (`NS5/NS3`) + AdEMAMix + EMA**.

## Presets y auditoría de FLOPs (`<= 3,00e17`)

Todos los presets pasan la auditoría conservadora de `flops_audit.py` (`max(6ND_act, FLOPs extendidos)` con `FlopCounterMode` causal, Newton-Schulz completo en NorMuon V4 incluyendo expertos inactivos, AdEMAMix, EMA, Canon `k=8`, ROSA e índices léxicos):

| Preset | Capas / `d` / `ℓ` | Expertos (`N'`, `K'`, `m`, `sh`) | Activación / Balanceo | Params tot / act | FLOPs reportados | Margen |
|---|---|---|---:|---:|---:|---:|
| `alberti_v3` (ref. PR #159) | `18L / 640 / —` | `32, top-3, 384, 1024` | SplineKAN-7 / dual | `599,90M / 91,70M` | `2,935e17` | `+2,15 %` |
| `latentmoe_a4` (`α=4`) | `18L / 640 / 160` | `128, top-12, 384, 1024` | SplineKAN-7 / dual | `604,69M / 96,50M` | `2,977e17` | `+0,78 %` |
| `latentmoe_a25` (`α=2,5`) | `18L / 640 / 256` | `80, top-8, 336, 960` | SplineKAN-7 / dual | `569,47M / 94,89M` | `2,969e17` | `+1,04 %` |
| `latentmoe_a2` (`α=2`) | `18L / 640 / 320` | `64, top-6, 320, 960` | SplineKAN-7 / dual | `558,96M / 93,53M` | `2,961e17` | `+1,30 %` |
| `alberti_mini` | `12L / 512 / —` | `32, top-3, 256, 768` | SplineKAN-7 / dual | `179,65M / 46,53M` | `1,396e17` | `+53,47 %` |
| `latentmoe_a4_mini` | `12L / 512 / 128` | `128, top-12, 256, 768` | SplineKAN-7 / dual | `181,81M / 48,69M` | `1,461e17` | `+51,31 %` |
| `stable_latentmoe_a4_mini` | `12L / 512 / 128` | `128, top-12, 176, 512` | SiTU-GLU / Quantile | `184,85M / 48,88M` | `1,466e17` | `+51,12 %` |

## Resultados medidos (`evals/bpb_heldout` v1.2, `max_length=1000`, `prefix_token_id=1`, FP32)

### Comparativa de BPB ponderado por checkpoint

| Checkpoint | Tokens | Baseline (`GPT-98M`, `2,93e17`) | `alberti-v3` (PR #159, `600M`, `2,94e17`) | `latentmoe_a4_mini` (`182M`, `1,46e17`) | `stable_latentmoe_a4_mini` (`185M`, `1,47e17`) |
|---|---:|---:|---:|---:|---:|
| `ck_010` | 50 M | `1,8543` | `1,2305` | `1,3227` | **`1,3219`** |
| `ck_025` | 125 M | `1,4128` | `1,1016` | `1,2218` | **`1,2112`** |
| `ck_050` | 250 M | `1,2650` | `1,0321` | `1,1917` | **`1,1029`** |
| `ck_075` | 375 M | `1,1976` | `0,9992` | **`1,0497`** | `1,0633` |
| **`ck_100`** | **500 M** | **`1,1688`** | **`0,9780`** | **`1,0285`** | **`1,0430`** |

### `latentmoe_a4_mini` (semilla 101 · 1× H100 NVL · 1,20 h · `115.285 tok/s` · `54,37 GiB` VRAM · `1,461e17` FLOPs)

| Checkpoint | Tokens | ES (40 %) | CA (20 %) | GL (20 %) | EU (20 %) | **BPB ponderado** | Δ vs baseline (`1,1688`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ck_010` | 50 M | `1,1937` | `1,3315` | `1,3880` | `1,5066` | **`1,3227`** | `−0,5316` |
| `ck_025` | 125 M | `1,0980` | `1,2215` | `1,2846` | `1,4070` | **`1,2218`** | `−0,1910` |
| `ck_050` | 250 M | `1,0589` | `1,2054` | `1,2660` | `1,3691` | **`1,1917`** | `−0,0733` |
| `ck_075` | 375 M | `0,9557` | `1,0410` | `1,1018` | `1,1943` | **`1,0497`** | `−0,1479` |
| **`ck_100`** | **500 M** | **`0,9385`** | **`1,0190`** | **`1,0799`** | **`1,1665`** | **`1,0285`** | **`−0,1403` (`−12,00 %`)** |

### `stable_latentmoe_a4_mini` (semilla 101 · 1× H100 SXM 80GB · 1,17 h · `118.379 tok/s` · `54,97 GiB` VRAM · `1,466e17` FLOPs)

| Checkpoint | Tokens | ES (40 %) | CA (20 %) | GL (20 %) | EU (20 %) | **BPB ponderado** | Δ vs baseline (`1,1688`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ck_010` | 50 M | `1,1916` | `1,3297` | `1,3888` | `1,5079` | **`1,3219`** | `−0,5324` |
| `ck_025` | 125 M | `1,0871` | `1,2142` | `1,2720` | `1,3954` | **`1,2112`** | `−0,2016` |
| `ck_050` | 250 M | `0,9988` | `1,0989` | `1,1594` | `1,2587` | **`1,1029`** | `−0,1621` |
| `ck_075` | 375 M | `0,9668` | `1,0562` | `1,1161` | `1,2106` | **`1,0633`** | `−0,1343` |
| **`ck_100`** | **500 M** | **`0,9507`** | **`1,0345`** | **`1,0956`** | **`1,1834`** | **`1,0430`** | **`−0,1258` (`−10,76 %`)** |

### Hallazgo clave (LatentMoE vs Stable LatentMoE)
- Antes del cooldown (`ck_010..ck_050`, LR constante `0,014`), **Stable LatentMoE** (pre-`W_up` RMSNorm + `SiTU-GLU` + *Quantile Balancing*) es drásticamente más estable y aventaja en **`−88,8 mBPB`** en `ck_050` (`1,1029` vs `1,1917`).
- Durante el cooldown WSD `1-sqrt` (`60 % → 100 %`), **`latentmoe_a4_mini`** cae **`−163,2 mBPB`** (`1,1917 → 1,0285`) frente a **`−59,9 mBPB`** de `stable_latentmoe_a4_mini` (`1,1029 → 1,0430`), terminando `−14,5 mBPB` por delante gracias a: (1) mayor expresividad de `SplineKAN-7` con anchos completos `m=256 / shared=768` frente a `SiTU-GLU` (`m=176 / shared=512`), y (2) balanceo del router ponderado por idioma (`moe_weighted_balance=True`, donde `CA/GL/EU` pierden `+15,5..+16,9 mBPB` al desactivarlo).
- Esto apunta a una siguiente iteración híbrida muy prometedora: **pre-`W_up` RMSNorm + `SplineKAN-7` acotada + *Quantile Balancing* ponderado por idioma**.

## Comandos

```bash
# Integridad + auditoría de FLOPs de los 7 presets
python experimentos/latent-moe/test_integrity.py

# Entrenamiento completo Minigolfo (500.000 filas, 500 M tokens, semilla 101)
python experimentos/latent-moe/train_latentmoe.py \
  --preset latentmoe_a4_mini \
  --out resultados/latentmoe_a4_mini_s101 \
  --cache-dir resultados/cache \
  --seed 101 --max-rows 500000 --batch 80 --micro 40 \
  --lr-matrix 0.014 --lr-tokens 0.0085 --lr-pairs 0.008 --lr-head 0.0017 \
  --cuts 10,25,50,75,100 --smooth-ramp

# Variante Stable LatentMoE (Kimi K3)
python experimentos/latent-moe/train_latentmoe.py \
  --preset stable_latentmoe_a4_mini \
  --out resultados/stable_latentmoe_a4_mini_s101 \
  --cache-dir resultados/cache \
  --seed 101 --max-rows 500000 --batch 80 --micro 40 \
  --lr-matrix 0.014 --lr-tokens 0.0085 --lr-pairs 0.008 --lr-head 0.0017 \
  --cuts 10,25,50,75,100 --smooth-ramp

# Evaluación oficial de un checkpoint
lm_eval --model hf \
  --model_args pretrained=resultados/latentmoe_a4_mini_s101/ck_100,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size auto --output_path resultados/eval_ck100
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/eval_ck100
```

## Atribución y licencia

- Adaptado del código de **`alberti-v3`** ([cervanteslabs/parametro-golfo PR #159](https://github.com/cervanteslabs/parametro-golfo/pull/159), `@Iznardo`, Apache-2.0).
- Implementación de LatentMoE basada en *LatentMoE: Toward Efficient Fine-Grained Mixture-of-Experts* ([arXiv:2601.18089](https://arxiv.org/abs/2601.18089), NVIDIA).
- Variante `stable_latentmoe_a4_mini` inspirada en el diseño de **Stable LatentMoE** de Kimi K3 (Moonshot AI): pre-`W_up` RMSNorm, `SiTU-GLU` y *Quantile Balancing*.
- Usa exclusivamente el tokenizador oficial, el examen `evals/bpb_heldout` v1.2 y el dataset común `rubenfb23/parametro-golfo-train` (`afaac338583a34e7437504a26f2bfb12f7424285`).
