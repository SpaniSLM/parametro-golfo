# Plan y cola de campaña MoE (M1 → M2) en Vast.ai

## 1. Referencia M0 (publicada, NO reentrenar por defecto)

- **Fuente**: `moe128g-sobre-alberti-v4` (`Neorichi/parametro-golfo`, commit `f8849b3991448825bb8951c474d7c38f4d86c2a2`, PR código `#211`, PR envío `#212`).
- **Arquitectura**: `alberti_v4_b_moe128g` — 18L, `d=512`, atención desacoplada `Q=384 / KV=128` (GQA 6/2, `hd=64`), 128 expertos × 160 top-6, FFN compartido 576 con puerta, Spline-KAN7, `lex_v6` + PLE-48, 3-depth Engram, `MorphEmbed` + `MoS-Morph`, 2-depth ROSA, `CausalDeltaReadoutV2`, CopyAbstain 11 ramas, 2 Value Embeddings simétricos.
- **Parámetros**: `714.224.790` totales / `65.164.310` activos.
- **Datos y horizonte**: `rubenfb23/parametro-golfo-train` revisión `afaac338583a34e7437504a26f2bfb12f7424285`, `wrap_rows=500.000`, `max_rows=765.000`, `batch=64`, `micro=32`, `steps=11.953`, `tokens=764.992.000` (`500.000` filas únicas + `264.992` repetidas, en orden, contexto 1.000).
- **Presupuesto publicado (M0)**:
  - `6 * N_act * D = 2,99101e17` FLOPs (margen `0,30 %` bajo `3,00e17`)
  - Auditoría extendida causal (`flops_audit_w7.py`): `2,82380e17` FLOPs
  - Declarado: `max = 2,99101e17`
- **Hardware publicado**: `1× NVIDIA H200 NVL`, `1,574 h`, `135.005 tok/s` (`154k` sin evals simultáneas), `70,94 GB` VRAM máxima.
- **Resultados oficiales (JSON de PR #212, seed 101, EMA, `lm-eval 0.4.13`, FP32, `prefix_token_id=1`)**:
  - `ck_010`: ES `1,0615` | CA `1,1845` | GL `1,2381` | EU `1,3531` → **Ponderado `1,1797`**
  - `ck_025`: ES `0,9522` | CA `1,0505` | GL `1,1092` | EU `1,2062` → **Ponderado `1,0541`**
  - `ck_050`: ES `0,9045` | CA `0,9904` | GL `1,0496` | EU `1,1363` → **Ponderado `0,9970`**
  - `ck_075`: ES `0,8808` | CA `0,9578` | GL `1,0162` | EU `1,0970` → **Ponderado `0,9665`**
  - `ck_100`: ES `0,8666` | CA `0,9381` | GL `0,9975` | EU `1,0737` → **Ponderado `0,9485`** (raw: `0,9491`; seed 102 EMA: `0,9475`).

---

## 2. Cola autorizada de la campaña (seed 101, secuencial en una única GPU Vast.ai)

### Experimento M1 — Ablación sin AdEMAMix auxiliar (`normuon_w7` puro)
- **Cambio único respecto a M0**: desactivar `--ademamix` (`use_ademamix=False`).
  - Los grupos densos auxiliares elegibles (`tokens.weight`, `head.weight`, `mos_base`, `mos_q`, `pointer*`, `lex_proj*`, `lex_ple_down`, `lex_ple_ups.*`, `engrams.*.{k,v}_proj`, `delta_readout.{q,k,val,pred,o}_proj`, `morph_to_emb`, `morph_to_head`, `router_in`, `router_out`) pasan a `AdamW` con el mismo `lr`, `wd`, `beta1=0.9`, `beta2=0.96**(64/100)≈0.974212`.
  - Routers/gates/escalares/hashes/morph/value_emb ya eran AdamW: intactos.
  - NorMuon 2D tronco (NS-5) y NorMuon 3D expertos (NS-3): intactos.
  - Arquitectura, routing, Domain Annealing, dropout, batch=64, micro=32, precisión, EMA=0.0020, WSD 1-sqrt 40% floor=0.005 y datos: idénticos a M0.
- **Horizonte**: `11.953` pasos (`764.992.000` tokens). `6ND = 2,99101e17 <= 3e17`.

### Experimento M2 — Full Two-Sided SOAP en las 72 matrices 2D del tronco (atención + FFN compartido)
- **Cambio único respecto a M0**: sustituir NorMuon 2D (NS-5) por Full Two-Sided SOAP **exclusivamente** en las 72 matrices 2D de atención y FFN compartido:
  1. `layers.{0..17}.qkv.weight` `(640, 512)` — particionado explícitamente en `Q (384×512)`, `K (128×512)`, `V (128×512)` sin modificar `forward`.
  2. `layers.{0..17}.proj.weight` `(512, 384)`.
  3. `layers.{0..17}.shared_ffn.up.weight` `(576, 512)`.
  4. `layers.{0..17}.shared_ffn.down.weight` `(512, 576)`.
- **Lo que permanece intacto (idéntico a M0)**:
  - AdEMAMix selectivo nativo (`--ademamix`, `alpha=3.0`, `beta3=0.995`, warmup 25%) en auxiliares densos elegibles.
  - Expertos 3D (`layers.{0..17}.w_up`, `layers.{0..17}.w_down`) en NorMuon 3D (NS-3, `lr=0.0125`, `wd=0.025`, CWD).
  - Resto de parámetros (hashes, `value_emb_tables`, routers/gates, 1D/scalars/splines/convs) en AdamW.
  - Arquitectura, routing, Domain Annealing, dropout, batch=64, micro=32, precisión, EMA=0.0020, WSD 1-sqrt 40% floor=0.005 y datos.
- **Hiperparámetros SOAP**:
  - `lr_soap = 0.0014` (NO copiar `0.0125` de NorMuon)
  - `betas = (0.95, 0.95)`, `shampoo_beta = 0.95`, `eps = 1e-8`
  - `precondition_frequency = 20`, `max_precond_dim = 4096` (Full Two-Sided en los 6 grupos: todas las dims `<= 576 <= 4096`)
  - `wd_soap = 0.025`, `cautious_wd = True`
  - WSD nativo (`warmup=30`, `decay_frac=0.40`, `decay_shape=sqrt`, `floor=0.005`).
- **Auditoría FLOPs y VRAM de M2**:
  - SOAP 2D (72 matrices con Q/K/V particionado, `freq=20`): `~1,933 PF` vs NorMuon 2D NS-5 `2,598 PF` (**−0,665 PF** respecto a M0).
  - Por tanto, M2 **NO requiere recortar pasos**: corre en exactamente `11.953` pasos (`764.992.000` tokens), `6ND = 2,99101e17 <= 3e17`, `extended_causal ≈ 2,817e17 <= 3e17`.
  - Estado FP32 adicional de SOAP: `~505 MiB` (`+0,42 GiB` netos respecto a NorMuon 2D).
- **M3**: NO se ejecuta en esta campaña (condicionado a resultados Bx/B3/B4 y estabilidad/beneficio de M2; no llevar momento lento a expertos).

---

## 3. Verificaciones previas y criterios de ejecución

1. **En local (CPU) antes de alquilar**:
   - Verificar identidad SHA-256 de `modeling_w7.py` respecto a M0 (`f8849b39`).
   - Verificar equivalencia numérica exacta del wrapper `NorMuonW7Optim` (M0 y M1) frente al original de M0.
   - Verificar partición exhaustiva y disjunta (0 omitidos, 0 dobles actualizaciones) en M0, M1, M2.
   - Verificar equivalencia numérica de `SOAP2DW7` batcheado vs `SOAP` de `exp02_optimizadores/optimizers.py` en matrices 2D y `qkv` particionado (`< 1e-5` tras 25 pasos incluyendo `eigh` paso 1 y `QR` paso 20).
   - Verificar reanudación exacta (`state_dict` / `load_state_dict`) para M1 y M2.
   - Ejecutar `test_integrity_w7.py` (PR #149) y auditoría de FLOPs a escala completa + estimación de ops omitidas.
2. **En la instancia Vast.ai antes del run largo**:
   - Comprobar disco libre, driver NVIDIA, PyTorch, `F.grouped_mm`, `torch.compile`, `lm_eval==0.4.13`, `transformers>=4.57,<5`, `datasets<4.5`.
   - Smoke test corto de M0 (control 10 pasos), M1 (25 pasos) y M2 (25 pasos, cruzando paso 1 `eigh` y paso 20 `QR`) con `batch=64, micro=32`: verificar VRAM pico, `tok/s`, ausencia de NaN/Inf y ETA real.
3. **Ejecución de campaña**:
   - Cola: `M1 (11.953 pasos)` → evaluar `ck_010, ck_025, ck_050, ck_075, ck_100, ck_100_raw` + causalidad PR #149 → sincronizar backup fuera de instancia → `M2 (11.953 pasos)` → evaluar `ck_010, ck_025, ck_050, ck_075, ck_100, ck_100_raw` + causalidad PR #149 → sincronizar backup fuera de instancia → verificar integridad SHA-256 → destruir instancia Vast.ai.
   - Política de no cancelación prematura: NO cancelar por `ck_025` peor, solo por divergencia/NaN/fallo irrecuperable.
   - Criterio principal: checkpoint EMA (`ck_010..ck_100`) evaluado con `lm-eval 0.4.13`, FP32, `prefix_token_id=1`, `trust_remote_code=True`, validado por `bpb_ponderado.py`; `ck_100_raw` guardado y evaluado como diagnóstico.
