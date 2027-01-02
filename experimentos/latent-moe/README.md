# LatentMoE, Stable LatentMoE y LatentMoE++ para Minigolfo

Implementación autocontenida de **LatentMoE** (`ℓ-MoE_acc`, [arXiv:2601.18089](https://arxiv.org/abs/2601.18089), Ec. 2), **Stable LatentMoE** (variante de Kimi K3 con RMSNorm pre-`W_up`, `SiTU-GLU` y *Quantile Balancing*) y **LatentMoE++ (`stable_latentmoe_pp_full`)** sobre el tronco de **`alberti-v3`** ([PR #159](https://github.com/cervanteslabs/parametro-golfo/pull/159)).

## Evolución arquitectónica (`v1 → v2 / LatentMoE++`)

En cada capa MoE:
1. El router opera en la dimensión completa `d` (`R^d -> R^{N'}`).
2. Cada token se proyecta al espacio latente `R^ℓ` (`ℓ = d / α`) mediante `W_down`, multiplicando el número de expertos totales y activos por `α` (`N' = αN`, `K' = αK`) a coste iso-FLOP.
3. Los `K'` expertos seleccionados se evalúan en `R^ℓ` con despacho fusionado `torch._grouped_mm` en BF16 en SM90+ (`H100`/`H200`/`B200`), `torch.bmm` con padding en SM80/SM89 (`A100`/`L4`/`RTX 4070 Ti`), y fallback exacto en CPU.
4. En **LatentMoE++ (`stable_latentmoe_pp_full`, `0,9854 BPB` EMA · `0,9848` raw)** se integran las correcciones descubiertas mediante autopsia forense de checkpoints y ablaciones:
   - **Doble subespacio latente (`moe_subspaces=2`, E1):** divide la proyección en dos bancos independientes (`2 × 64e top-6`, permutación alterna bloque/intercalada por capa), duplicando el rango máximo de escritura de `160` a `320` con `ΔFLOPs = 0`.
   - **Doble estabilización RMSNorm + ganancia radial acotada:** `RMSNorm(W_down x)` evita la explosión de activaciones en capas tempranas (`RMS = 7,30` en L0 en v1), mientras `RMSNorm(M) * g_i` (`g_i ∈ [0,5, 1,5]` acotada por `tanh`) estabiliza el retorno `W_up` preservando información de escala.
   - **Activación `SplineKAN-7` C1 compartida por capa a ancho completo (`m=384`, `shared=1024`):** conserva la expresividad del cooldown frente al recorte de anchura de `SiTU-GLU` (`-33 %` ancho).
   - ***Global Exact Language-Weighted Quantile Balancing* (`λ=0,5`, `aux_weight=0`) + máscara anti-fantasma (`σ ≥ 1e-6`):** calcula cuantiles exactos sobre el lote completo de microbatches ponderados por los pesos de evaluación de idioma, y excluye expertos con `σ(z) < 1e-6` antes del top-k.
   - **D1 *Latent-Key AttnRes* sobre valores U-Net completos (`+12.960` parámetros):** utiliza claves latentes compactas para recuperar los skips de profundidad manteniendo valores de dimensión completa `d=640`.
   - **Aislamiento del momento lento de AdEMAMix en routers y puertas (`router_no_slow_mom=True`):** elimina la amplificación geométrica `(β₃/√β₂)^j` que disparaba `max|W_router|` de `0,22` a `1.612,19` en v1; en `stable_latentmoe_pp_full` mantiene `router_max_w = 1,0017` y `router_ghost_frac = 8,2 × 10⁻⁶` tras 500 M tokens.

Conserva íntegros los demás componentes y reglas estrictas de Minigolfo (primeras 500.000 filas de `rubenfb23/parametro-golfo-train` @ `afaac338583a34e7437504a26f2bfb12f7424285`, 500 M tokens, `T=1000`, `0` repeticiones): GQA 8/4, `Canon-A/C` (`k=8`), U-Net skips por canal, ValueRes, XSA, GatedAttn, `lex_v6` (10 tablas UTF-8 ByteLevel) + PLE, ROSA en 2 profundidades, puntero multicapa 4 cabezas, salida adaptativa `suffix_discount_v5` y optimizador **NorMuon V4 (`NS5/NS3`) + AdEMAMix + EMA**.

## Presets y auditoría de FLOPs (`<= 3,00e17`)

Todos los presets pasan `flops_audit.py` (`max(6ND_act, FLOPs extendidos)` con `FlopCounterMode` causal, Newton-Schulz completo en NorMuon V4 incluyendo expertos inactivos, AdEMAMix, EMA, Canon `k=8`, ROSA e índices léxicos):

| Preset | Capas / `d` / `ℓ` | Expertos (`N'`, `K'`, `m`, `sh`) | Subesp. / Act. / Balanceo | Params tot / act | FLOPs reportados | Margen |
|---|---|---|---:|---:|---:|---:|
| `alberti_v3` (ref. PR #159) | `18L / 640 / —` | `32, top-3, 384, 1024` | `1` / SplineKAN-7 / dual | `599,90M / 91,70M` | `2,935e17` | `+2,15 %` |
| `latentmoe_a4` (`α=4`) | `18L / 640 / 160` | `128, top-12, 384, 1024` | `1` / SplineKAN-7 / dual | `604,69M / 96,50M` | `2,977e17` | `+0,78 %` |
| `latentmoe_a25` (`α=2,5`) | `18L / 640 / 256` | `80, top-8, 336, 960` | `1` / SplineKAN-7 / dual | `569,47M / 94,89M` | `2,969e17` | `+1,04 %` |
| `latentmoe_a2` (`α=2`) | `18L / 640 / 320` | `64, top-6, 320, 960` | `1` / SplineKAN-7 / dual | `558,96M / 93,53M` | `2,961e17` | `+1,30 %` |
| **`stable_latentmoe_pp_full`** | **`18L / 640 / 160`** | **`128, top-12, 384, 1024`** | **`2` / SplineKAN-7 / Global QB `λ=0,5` + AttnRes** | **`604,70M / 96,51M`** | **`2,979e17`** | **`+0,71 %`** |
| `alberti_mini` | `12L / 512 / —` | `32, top-3, 256, 768` | `1` / SplineKAN-7 / dual | `179,65M / 46,53M` | `1,396e17` | `+53,47 %` |
| `latentmoe_a4_mini` | `12L / 512 / 128` | `128, top-12, 256, 768` | `1` / SplineKAN-7 / dual | `181,81M / 48,69M` | `1,461e17` | `+51,31 %` |
| `stable_latentmoe_a4_mini` | `12L / 512 / 128` | `128, top-12, 176, 512` | `1` / SiTU-GLU / QB local | `184,85M / 48,88M` | `1,466e17` | `+51,12 %` |
| `stable_v2_fixed` | `12L / 512 / 128` | `128, top-12, 176, 512` | `1` / SiTU-GLU / Global QB | `184,85M / 48,88M` | `1,466e17` | `+51,12 %` |
| `latentmoe_pp_e4` | `12L / 512 / 128` | `128, top-12, 264, 512` | `1` / Bounded Spline-7 / Global QB `λ=0,5` | `184,87M / 48,90M` | `1,467e17` | `+51,10 %` |
| `latentmoe_pp_e1` | `12L / 512 / 128` | `128, top-12, 176, 512` | `2` / SiTU-GLU / Global QB | `184,85M / 48,88M` | `1,466e17` | `+51,12 %` |
| `latentmoe_pp_e1e4` | `12L / 512 / 128` | `128, top-12, 264, 512` | `2` / Bounded Spline-7 / Global QB `λ=0,5` + AttnRes | `184,88M / 48,91M` | `1,467e17` | `+51,09 %` |

## Resultados oficiales (`evals/bpb_heldout` v1.2, `max_length=1000`, `prefix_token_id=1`, FP32)

### Comparativa de BPB ponderado por checkpoint

| Checkpoint | Tokens | Baseline (`GPT-98M`, `2,93e17`) | `alberti-v3` (PR #159, `2,94e17`) | `latentmoe_a4_mini` (`1,46e17`) | `stable_latentmoe_a4_mini` (`1,47e17`) | **`stable_latentmoe_pp_full` (`2,98e17`)** |
|---|---:|---:|---:|---:|---:|---:|
| `ck_010` | 50 M | `1,8543` | `1,2305` | `1,3227` | `1,3219` | **`1,2449`** |
| `ck_025` | 125 M | `1,4128` | `1,1016` | `1,2218` | `1,2112` | **`1,1141`** |
| `ck_050` | 250 M | `1,2650` | `1,0321` | `1,1917` | `1,1029` | **`1,0414`** |
| `ck_075` | 375 M | `1,1976` | `0,9992` | `1,0497` | `1,0633` | **`1,0076`** |
| **`ck_100` (EMA)** | **500 M** | **`1,1688`** | **`0,9780`** | **`1,0285`** | **`1,0430`** | **`0,9854`** |
| `ck_100_raw` (sin EMA) | 500 M | — | — | — | — | **`0,9848`** |

### `stable_latentmoe_pp_full` (semilla 101 · 1× NVIDIA B200 · `1,6446 h` · `83.724 tok/s` · `60,04 GiB` VRAM · `2,9787e17` FLOPs)

| Checkpoint | Tokens | ES (40 %) | CA (20 %) | GL (20 %) | EU (20 %) | **BPB ponderado** | Δ vs baseline (`1,1688`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ck_010` | 50 M | `1,1211` | `1,2491` | `1,3072` | `1,4259` | **`1,2449`** | `−0,6094` |
| `ck_025` | 125 M | `1,0025` | `1,1147` | `1,1723` | `1,2787` | **`1,1141`** | `−0,2987` |
| `ck_050` | 250 M | `0,9434` | `1,0378` | `1,0960` | `1,1862` | **`1,0414`** | `−0,2236` |
| `ck_075` | 375 M | `0,9164` | `1,0016` | `1,0591` | `1,1445` | **`1,0076`** | `−0,1900` |
| **`ck_100` (EMA)** | **500 M** | **`0,8988`** | **`0,9785`** | **`1,0355`** | **`1,1154`** | **`0,9854`** | **`−0,1834` (`−15,69 %`)** |
| `ck_100_raw` (sin EMA) | 500 M | `0,8984` | `0,9779` | `1,0348` | `1,1148` | **`0,9848`** | `−0,1840` (`−15,74 %`) |

### `latentmoe_a4_mini` (semilla 101 · 1× H100 NVL · `1,20 h` · `115.285 tok/s` · `54,37 GiB` VRAM · `1,461e17` FLOPs)

| Checkpoint | Tokens | ES (40 %) | CA (20 %) | GL (20 %) | EU (20 %) | **BPB ponderado** | Δ vs baseline (`1,1688`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ck_010` | 50 M | `1,1937` | `1,3315` | `1,3880` | `1,5066` | **`1,3227`** | `−0,5316` |
| `ck_025` | 125 M | `1,0980` | `1,2215` | `1,2846` | `1,4070` | **`1,2218`** | `−0,1910` |
| `ck_050` | 250 M | `1,0589` | `1,2054` | `1,2660` | `1,3691` | **`1,1917`** | `−0,0733` |
| `ck_075` | 375 M | `0,9557` | `1,0410` | `1,1018` | `1,1943` | **`1,0497`** | `−0,1479` |
| **`ck_100`** | **500 M** | **`0,9385`** | **`1,0190`** | **`1,0799`** | **`1,1665`** | **`1,0285`** | **`−0,1403` (`−12,00 %`)** |

### `stable_latentmoe_a4_mini` (semilla 101 · 1× H100 SXM 80GB · `1,17 h` · `118.379 tok/s` · `54,97 GiB` VRAM · `1,466e17` FLOPs)

| Checkpoint | Tokens | ES (40 %) | CA (20 %) | GL (20 %) | EU (20 %) | **BPB ponderado** | Δ vs baseline (`1,1688`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ck_010` | 50 M | `1,1916` | `1,3297` | `1,3888` | `1,5079` | **`1,3219`** | `−0,5324` |
| `ck_025` | 125 M | `1,0871` | `1,2142` | `1,2720` | `1,3954` | **`1,2112`** | `−0,2016` |
| `ck_050` | 250 M | `0,9988` | `1,0989` | `1,1594` | `1,2587` | **`1,1029`** | `−0,1621` |
| `ck_075` | 375 M | `0,9668` | `1,0562` | `1,1161` | `1,2106` | **`1,0633`** | `−0,1343` |
| **`ck_100`** | **500 M** | **`0,9507`** | **`1,0345`** | **`1,0956`** | **`1,1834`** | **`1,0430`** | **`−0,1258` (`−10,76 %`)** |

### Hallazgos clave
- **Autopsia de `stable_latentmoe_a4_mini` (`1,0430`) vs `latentmoe_a4_mini` (`1,0285`):** aunque `stable_latentmoe_a4_mini` dominaba en `ck_050` (`−88,8 mBPB`), el momento lento de AdEMAMix sobre `router.weight` amplificó `max|W_router|` de `0,22` hasta `1.612,19` en `ck_100`, produciendo `94.781` selecciones fantasma (`σ(z)=0`) y saturación del `78,3 %` de gates `SiTU-GLU` en la capa 0.
- **Solución validada en `stable_latentmoe_pp_full` (`0,9854` EMA · `0,9848` raw):** aislar `router_no_slow_mom=True` mantuvo `router_max_w = 1,0017` y `router_ghost_frac = 8,2 × 10⁻⁶` a lo largo de los 10.000 pasos. Combinado con doble subespacio (`2×64e top-6`), doble RMSNorm + ganancia radial, `SplineKAN-7` a ancho completo, *Global Exact Language-Weighted QB* (`λ=0,5`) y *Latent-Key AttnRes*, recorta **`−57,6 mBPB`** respecto a `stable_latentmoe_a4_mini` y **`−43,1 mBPB`** respecto a `latentmoe_a4_mini`, cerrando la distancia con `alberti-v3` en cada corte hasta **`+7,4 mBPB`** (`+6,8 mBPB` raw).

## Comandos

```bash
# Integridad + auditoría de FLOPs de los 12 presets
python experimentos/latent-moe/test_integrity.py

# Entrenamiento completo Minigolfo — stable_latentmoe_pp_full (500.000 filas, 500 M tokens, semilla 101)
python experimentos/latent-moe/train_latentmoe.py \
  --preset stable_latentmoe_pp_full \
  --out resultados/stable_latentmoe_pp_full_s101 \
  --cache-dir resultados/cache \
  --seed 101 --max-rows 500000 --batch 50 --micro 25 \
  --cuts 10,25,50,75,100 --smooth-ramp --save-raw-final --eval-proxy

# O mediante Modal (B200)
modal run --detach experimentos/latent-moe/modal_app.py::run_full \
  --preset stable_latentmoe_pp_full --seed 101 --micro 25 --batch 50

# Evaluación oficial de un checkpoint
lm_eval --model hf \
  --model_args pretrained=resultados/stable_latentmoe_pp_full_s101/ck_100,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size auto --output_path resultados/eval_ck100
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/eval_ck100
```

## Atribución y licencia

- Adaptado del código de **`alberti-v3`** ([cervanteslabs/parametro-golfo PR #159](https://github.com/cervanteslabs/parametro-golfo/pull/159), `@Iznardo`, Apache-2.0).
- Implementación de LatentMoE basada en *LatentMoE: Toward Efficient Fine-Grained Mixture-of-Experts* ([arXiv:2601.18089](https://arxiv.org/abs/2601.18089), NVIDIA).
- Estabilizadores inspirados en **Stable LatentMoE** de Kimi K3 (Moonshot AI), *Exact Quantile Balancing* ([arXiv:2609.28053](https://arxiv.org/abs/2609.28053)) y *Attention Residuals*.
- Usa exclusivamente el tokenizador oficial, el examen `evals/bpb_heldout` v1.2 y el dataset común `rubenfb23/parametro-golfo-train` (`afaac338583a34e7437504a26f2bfb12f7424285`).
