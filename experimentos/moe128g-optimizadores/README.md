# moe128g-optimizadores: Ablación de optimizadores (M1 y M2) sobre `moe128g-sobre-alberti-v4`

## 1. Resumen ejecutivo

Campaña controlada de optimizadores (semilla `101`, `1× NVIDIA H100 80GB SXM` en Vast.ai) sobre la arquitectura congelada **`alberti_v4_b_moe128g`** (`18L, d=512`, 128 expertos × 160 top-6, FFN compartido 576, `714.224.790` parámetros totales / `65.164.310` activos) en el horizonte oficial de Minigolfo (`11.953` pasos, `764.992.000` tokens = `500.000` filas únicas + `264.992` repetidas en orden, `rubenfb23/parametro-golfo-train` revisión `afaac338583a34e7437504a26f2bfb12f7424285`, contexto `1.000`).

- **M0 (referencia publicada, NO reentrenada)**: `moe128g-sobre-alberti-v4` (`Neorichi/parametro-golfo`, commit `f8849b39`, PR `#211` / envío `#212`, `1× H200 NVL`). NorMuon 2D (NS-5) + NorMuon 3D expertos (NS-3) + Safe Dense-Only AdEMAMix (`alpha=3,0, beta3=0,995`) + AdamW.
- **M1 (ablación sin AdEMAMix auxiliar)**: receta M0 exacta quitando únicamente `--ademamix`; los 44 tensores densos auxiliares (`20.336.588` params) pasan a AdamW con el mismo `lr`, `wd`, `beta1=0,9`, `beta2=0,96^(64/100)≈0,974212`.
- **M2 (Full Two-Sided SOAP en las 72 matrices 2D del tronco)**: receta M0 exacta con AdEMAMix selectivo nativo conservado, sustituyendo NorMuon 2D (NS-5) **exclusivamente** en las 72 matrices 2D de atención (`qkv.weight` particionado en `Q 384×512`, `K 128×512`, `V 128×512`; `proj.weight`) y FFN compartido (`shared_ffn.up.weight`, `shared_ffn.down.weight`) por Full Two-Sided SOAP (`lr=0,0014`, `betas=(0,95, 0,95)`, `shampoo_beta=0,95`, `precondition_frequency=20`, `max_precond_dim=4096`, `wd=0,025`, Cautious WD, WSD `1-sqrt 40%` `floor=0,005`). Los 36 tensores 3D de expertos permanecen en NorMuon 3D (NS-3).

---

## 2. Resultados oficiales (`lm-eval 0.4.13`, FP32, `prefix_token_id=1`, `trust_remote_code=True`)

Criterio principal fijado: **checkpoint EMA** (`ema_rate=0,0020`), validado con `evals/bpb_heldout/tools/bpb_ponderado.py`.

### Evolución del BPB ponderado (`0,40·ES + 0,20·CA + 0,20·GL + 0,20·EU`)

| Corte (% cómputo) | Tokens | M0 oficial (`H200 NVL`, s101) | **M1 sin AdEMAMix** (`H100 SXM`, s101) | Δ M1 − M0 | **M2 Full SOAP 2D** (`H100 SXM`, s101) | Δ M2 − M0 | Δ M2 − M1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ck_010` (10 %) | 76,5 M | `1,1797` | `1,1803` | `+0,54 mBPB` | `1,1882` | `+8,43 mBPB` | `+7,89 mBPB` |
| `ck_025` (25 %) | 191,2 M | `1,0541` | `1,0540` | `−0,04 mBPB` | `1,0573` | `+3,26 mBPB` | `+3,30 mBPB` |
| `ck_050` (50 %) | 382,5 M | `0,9970` | `0,9967` | `−0,26 mBPB` | `0,9970` | `−0,01 mBPB` | `+0,25 mBPB` |
| `ck_075` (75 %) | 573,7 M | `0,9665` | `0,9668` | `+0,24 mBPB` | **`0,9655`** | **`−1,06 mBPB`** | **`−1,30 mBPB`** |
| **`ck_100` (EMA)** | **765,0 M** | **`0,9485`** | **`0,9490`** | **`+0,54 mBPB`** | **`0,9481`** | **`−0,38 mBPB`** | **`−0,92 mBPB`** |
| `ck_100_raw` (diag.) | 765,0 M | `0,9491` | `0,9494` | `+0,26 mBPB` | **`0,9486`** | **`−0,49 mBPB`** | **`−0,74 mBPB`** |

### Desglose por lengua en `ck_100` (EMA)

| Run | ES (0,40) | CA (0,20) | GL (0,20) | EU (0,20) | **Ponderado** |
|---|---:|---:|---:|---:|---:|
| **M0 oficial** (PR #212, s101) | `0,8666` | `0,9381` | `0,9975` | `1,0737` | `0,9485` |
| **M1 sin AdEMAMix** (s101) | `0,8662` (`−0,32`) | `0,9391` (`+0,97`) | `0,9980` (`+0,53`) | `1,0755` (`+1,81`) | `0,9490` (`+0,54`) |
| **M2 Full SOAP 2D** (s101) | **`0,8658`** (`−0,72`) | `0,9384` (`+0,24`) | **`0,9970`** (`−0,47`) | **`1,0734`** (`−0,26`) | **`0,9481`** (`−0,38`) |

*(Nota: los deltas entre paréntesis están en mBPB frente a M0 oficial; negativo = mejor.)*

---

## 3. Presupuesto de FLOPs, auditoría de operaciones omitidas y eficiencia

| Métrica | M0 oficial | M1 sin AdEMAMix | M2 Full SOAP 2D |
|---|---:|---:|---:|
| Pasos × Lote (`micro`) | `11.953 × 64 (32)` | `11.953 × 64 (32)` | `11.953 × 64 (32)` |
| Tokens | `764.992.000` | `764.992.000` | `764.992.000` |
| `6 · N_act · D` | `2,99101e17` | `2,99101e17` | `2,99101e17` |
| Auditoría extendida causal (`flops_audit_w7.py`) | `2,82380e17` | `2,82378e17` | **`2,81715e17`** |
| └─ FLOPs optimizador (`opt.total_flops`) | `1,26167e16` | `1,26147e16` | **`1,19516e16`** (`−0,665 PF`) |
| Ops elementwise omitidas estimadas (`AdamW + NorMuon + Spline-KAN7 + norms`) | `0,965 PF` (`0,322%` cap) | `0,967 PF` (`0,323%` cap) | `0,961 PF` (`0,320%` cap) |
| FLOPs declarados = `max(6ND, ext)` | `2,99101e17` (`+0,30%` margen) | `2,99101e17` (`+0,30%` margen) | `2,99101e17` (`+0,30%` margen) |
| GPU / Tiempo de entrenamiento | H200 NVL / `1,574 h` | H100 SXM / `1,630 h` | H100 SXM / `1,688 h` |
| Rendimiento medio | `135.005 tok/s` | `130.341 tok/s` | `125.864 tok/s` |
| VRAM máxima (`GiB` / `GB`) | `66,07 GiB` (`70,94 GB`) | `65,26 GiB` (`70,07 GB`) | `65,76 GiB` (`70,60 GB`) |

**Nota clave de auditoría**: `flops_audit_w7.py` (copia exacta de M0) usa `FlopCounterMode` sobre `use_grouped_mm=False` + `SDPBackend.MATH` (capturando el 100 % de matmuls de expertos), pero no contabiliza operaciones elementwise de `AdamW` (~`0,043 PF`), `NorMuon` (~`0,072–0,076 PF`), `apply_spline_kan7` (~`0,508 PF`) ni `RMSNorm`/residuales (~`0,338 PF`). Incluso sumando el total estimado de esas operaciones omitidas (`~0,965 PF`), el total extendido queda en `~2,833e17` (`M0/M1`) y `~2,827e17` (`M2`), muy por debajo tanto de `6ND = 2,99101e17` como del límite `3,00e17`. **M2 NO requiere recortar pasos** respecto a M0/M1 porque SOAP 2D con `qkv` particionado (`Q 384×512, K 128×512, V 128×512`, `freq=20`) cuesta **0,665 PF menos** que NorMuon NS-5 sobre las mismas 72 matrices.

---

## 4. Manifiesto de grupos de parámetros

Partición exhaustiva y disjunta verificada por aserción sobre los `714.224.790` parámetros entrenables (`432` tensores, `0` omitidos, `0` dobles actualizaciones):

- **`trunk_2d`** (`72` tensores, `20.054.016` params): exclusivamente `layers.{0..17}.{qkv,proj,shared_ffn.up,shared_ffn.down}.weight`.
  - M1: `NorMuon 2D NS-5`, `lr=0,0125`, `wd=0,025`, CWD, `beta: 0,85→0,95` (`ramp=600`).
  - M2: `Full Two-Sided SOAP`, `lr=0,0014`, `wd=0,025`, CWD, `betas=(0,95, 0,95)`, `shampoo_beta=0,95`, `freq=20`, `max_dim=4096`, `qkv.weight` particionado en `Q(384×512), K(128×512), V(128×512)` sin cambiar `forward()`. Estado FP32 de SOAP: `505,1 MiB`.
- **`experts_3d`** (`36` tensores, `377.487.360` params): `layers.{0..17}.{w_up,w_down}`. Idéntico en M0/M1/M2: `NorMuon 3D NS-3`, `lr=0,0125`, `wd=0,025`, CWD.
- **`aux_ademamix`** (`44` tensores, `20.336.588` params en M0 y M2; `0` en M1): `tokens.weight`, `head.weight`, `mos_base`, `mos_q`, `morph_to_emb`, `morph_to_head`, `lex_proj*`, `lex_ple_down`, `lex_ple_ups.*`, `engrams.*.{k,v}_proj`, `delta_readout.{q,k,val,pred,o}_proj`, `pointer*`, `router_in`, `router_out`.
  - M2 (y M0): `SafeAdEMAMixOptim` (`alpha=3,0`, `beta3=0,995`, warmup 25%, `beta1=0,9`, `beta2=0,974212`, `lr=0,008` en `tokens` / `0,0016` resto, `wd=0,0` / `0,015`).
  - M1: estos 44 tensores se mueven a `aux_adamw` con el mismo `lr`, `wd`, `beta1=0,9`, `beta2=0,974212`.
- **`aux_adamw`** (`280` tensores / `296.346.826` params en M0 y M2; `324` tensores / `316.683.414` params en M1): `lex_embs`, `engrams.*.embs`, `morph_emb`, `value_emb_tables`, routers/gates, 1D/scalars/convs/splines.

---

## 5. Diagnósticos de estabilidad, router e integridad PR #149

- **Integridad PR #149 en `ck_100` (FP32)**:
  - **M1**: `future_diff=0.0`, `batch_diff=1.72e-5`, `logsumexp_err=2.38e-7` (**PASS**).
  - **M2**: `future_diff=0.0`, `batch_diff=2.10e-5`, `logsumexp_err=2.38e-7` (**PASS**).
- **Router MoE por capa (18 capas × 128 expertos)**:
  - **M1**: `mean_cv` medio de corrida `0,2274` (final `0,1564`), `bias_span` final medio `1,683` (máx `2,154`), **`0` expertos muertos** en todos los pasos registrados.
  - **M2**: `mean_cv` medio de corrida `0,2300` (final `0,1704`), `bias_span` final medio `1,664` (máx `2,406`), **`0` expertos muertos** en todos los pasos registrados.
- **Normas de gradiente y ratio `||Δw||_F / ||w||_F`**:
  - Gradiente global máximo `0,4422` en ambos (sin clips ni NaN en `11.953` pasos).
  - En el paso `6.000` (meseta WSD): `trunk_2d upd/w` fue `0,00408` en M1 vs `0,00225` en M2 (explicando el arranque conservador y el cruce tardío favorable de SOAP en `ck_075`/`ck_100`); `experts_3d upd/w` prácticamente idéntico (`0,00361` M1 vs `0,00359` M2).
- **Sondas FP32 de logits (29 sondas por run)**: 100 % finitas en M1 y M2 (`max_lse1`: `11,815` en M1 vs `11,927` en M2; `lse1_mean` final `2,76` en M2). Observación diagnóstica: en M2 (con `AdEMAMix` activo en `head.weight`), `l1_max_abs` alcanzó `1.058,9` en el paso `6.000` y descendió a `822,7` en el `11.953` (frente a `74,7` en M1 sin AdEMAMix); al mantenerse `lse1_max <= 11,93`, corresponde a logits negativos muy bajos en tokens improbables (reforzados por `logit_calib` + momento lento en `head.weight`), completamente benignos en FP32 (`logsumexp_err = 2,38e-7`).
- **Nota de telemetría**: durante la ejecución de M2, el log de `upd_weight_ratios["aux_ademamix"]` devolvió `0.0` por alias sin `.clone()` sobre tensores FP32 en el acumulador de diagnóstico (sin ningún efecto en la actualización real ni en los pesos); corregido en `optim_w7.py` para ejecuciones futuras.

---

## 6. Interpretación científica y límites

1. **Efecto de AdEMAMix en auxiliares densos (M0 vs M1)**: desactivar AdEMAMix empeora `ck_100` en `+0,54 mBPB` (`0,9485 → 0,9490`), con un patrón muy claro por lengua: neutro/ligeramente positivo en castellano (`−0,32 mBPB`, 70 % del corpus) pero negativo en las tres lenguas minoritarias (`+0,97` CA, `+0,53` GL, **`+1,81 mBPB` EU**). Esto es coherente cualitativamente con el hallazgo en el modelo denso del hilo A100 (`B0` vs `B1`, `−3,2 mBPB` por momento lento auxiliar en 100M).
2. **Efecto de Full Two-Sided SOAP en las 72 matrices 2D del tronco (M2 vs M0 y M1)**:
   - Muestra un patrón clásico de **cruce tardío**: SOAP con `lr=0,0014` arranca significativamente detrás en `ck_010` (`+8,44 mBPB`) y `ck_025` (`+3,26 mBPB`), empata en `ck_050` (`−0,01 mBPB`), toma ventaja clara al entrar en cooldown WSD en `ck_075` (`−1,06 mBPB` vs M0, `−1,30 mBPB` vs M1) y cierra por delante en **`ck_100` (`0,9481`, `−0,38 mBPB` vs M0 y `−0,92 mBPB` vs M1)** y `ck_100_raw` (`0,9486`, `−0,49 mBPB` vs M0), mejorando en ES, GL y EU con menos FLOPs de optimizador (`−0,665 PF`).
   - Sugiere que `lr_soap=0,0014` es conservador al inicio (`upd/w` ~55 % del de NorMuon en la meseta), lo que abre la puerta a que un ajuste moderado de `lr_soap` (o warmup/schedule) pueda aprovechar aún más SOAP en una campaña futura.
3. **Límites de validez**:
   - **Semilla única (`101`)**: en `moe128g-sobre-alberti-v4`, M0 dio `0,9485` (s101) y `0,9475` (s102, rango `1,0 mBPB`), y la desviación típica multi-semilla del baseline denso es `1,8 mBPB`. Por tanto, tanto `Δ(M1−M0)=+0,54 mBPB` como `Δ(M2−M0)=−0,38 mBPB` (y `Δ(M2−M1)=−0,92 mBPB`) están dentro del rango de ~0,5–1σ de semilla única y no deben sobrerreivindicarse como definitivos sin replicación multi-semilla.
   - **Diferencia de hardware M0 vs M1/M2**: M0 corrió en `H200 NVL` (Hopper) y M1/M2 en `H100 SXM` (Hopper). M1 y M2 sí comparten hardware, binario, PyTorch y entorno idénticos (`Δ(M2−M1) = −0,92 mBPB` en `ck_100` y `−1,30 mBPB` en `ck_075`, totalmente emparejados).
   - **Horizonte**: idéntico (`11.953` pasos / `764,992 M` tokens) en M0, M1 y M2; no hubo cambios de horizonte.
   - **M3**: no ejecutado en esta primera campaña (queda condicionado a cierre de B3/B4 y decisión del usuario).

---

## 7. Reproducibilidad y artefactos locales

Todos los artefactos completos (`34,4 GB`: 12 checkpoints safetensors verificados por SHA-256, 12 JSONs de `lm-eval`, `manifest.json`, `receta.json`, `resumen.json`, `log.jsonl`, `checkpoints_hashes.json`) se respaldaron fuera de la instancia en `resultados/moe128g_vast/campaign_s101/` antes de destruir la instancia Vast.ai (`ID 69145383`).
- `modeling_w7.py` SHA-256: `0139150c95888328bb75e494a503aa5a561277b6416630e1d15834ce37a13c37` (idéntico byte a byte a M0 `f8849b39`).
- `flops_audit_w7.py` SHA-256: `be999f803834552d3447284e724d1d267f0b30f8c140638a0cc5eb5041e2bc54` (idéntico byte a byte a M0 `f8849b39`).
- `M1/ck_100/model.safetensors` SHA-256: `fb97c77ec0624a69...` (ver `resultados/moe128g_vast/campaign_s101/m1_no_ademamix_s101/checkpoints_hashes.json`).
- `M2/ck_100/model.safetensors` SHA-256: `843abe26642ef683...` (ver `resultados/moe128g_vast/campaign_s101/m2_soap2d_s101/checkpoints_hashes.json`).
