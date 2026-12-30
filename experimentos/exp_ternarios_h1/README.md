# Ternarios H1 — Optimizadores de 2.º orden / espectrales (`NorMuon++` / `SOAP`) en 1,58-bit + Continual QAPT + Tequila

Implementación y resultados completos de la **Hipótesis 1** de la línea de Modelos Ternarios sobre la geometría exacta del baseline oficial de Parámetro golfo (`12L × 768d`, `12` cabezas, `MLP=3072`, `97.638.912` parámetros, `2,929 × 10¹⁷` FLOPs en Minigolfo, semilla `101`, examen `spanislm_bpb_heldout` v1.2 con `prefix_token_id=1`).

## Resultado principal (`500 M` tokens · `1,1702` BPB en 1,58-bit puro)

| Experimento | Optimizador / Receta | ES | CA | GL | EU | **BPB pond. `ck_100`** | Δ vs Denso (`1,1688`) | Δ vs A0 (`1,2403`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ref. oficial | Baseline denso BF16 (`AdamW` cosine) | `1,0491` | `1,1735` | `1,2297` | `1,3424` | **`1,1688`** | `0,0000` | `−0,0715` |
| Ref. #144 (`A0`) | Ternario 1,58-bit `AdamW` STE cosine | `1,1093` | `1,2477` | `1,3060` | `1,4293` | `1,2403` | `+0,0715` | `0,0000` |
| Ref. #145 (`A0b`) | Ternario 1,58-bit `AdamW` WSD 75/25 `wd=0` | `1,0768` | `1,2082` | `1,2655` | `1,3866` | `1,2028` | `+0,0340` | `−0,0375` |
| Ref. #147 (`A2a`) | `A0b` + Branch-and-Fix (90 % fijado) | `1,0762` | `1,2077` | `1,2657` | `1,3862` | `1,2024` | `+0,0336` | `−0,0379` |
| **H1 ganador** | **`NorMuon++` + `wsd_1sqrt` + `wd=0` + `QAPT 20→24%` + `Tequila 1e-2`** | **`1,0472`** | **`1,1715`** | `1,2320` | `1,3531` | **`1,1702`** | **`+0,0014`** | **`−0,0701`** |

### Evolución en los 5 checkpoints oficiales (`s101_normuon_wsd_qapt_tequila/`)

| Checkpoint | Tokens | Estado | ES | CA | GL | EU | **BPB pond.** |
|---|---:|---|---:|---:|---:|---:|---:|
| `ck_010` | `50 M` | BF16 pre-transición QAPT (`λ=0`) | `1,3217` | `1,4957` | `1,5606` | `1,7239` | `1,4847` |
| `ck_025` | `125 M` | **100 % ternario (`λ=1`)** | `1,2331` | `1,3995` | `1,4668` | `1,6185` | `1,3902` |
| `ck_050` | `250 M` | **100 % ternario (`λ=1`)** | `1,1637` | `1,3089` | `1,3744` | `1,5157` | `1,3053` |
| `ck_075` | `375 M` | **100 % ternario (`λ=1`)** | `1,0961` | `1,2312` | `1,2934` | `1,4260` | `1,2285` |
| **`ck_100`** | **`500 M`** | **100 % ternario (`λ=1`)** | **`1,0472`** | **`1,1715`** | **`1,2320`** | **`1,3531`** | **`1,1702`** |

## Ablaciones controladas (`ablaciones/plan_h1_summary.json`)

### Etapas 1–2 · Duelo de optimizadores en 1,58-bit (`400 pasos · 51,2 M tokens`)

| Variante | Optimizador | Calendario | `lr_2d` | **BPB pond.** | Loss fin | `flip1` fin | `deadzone` |
|---|---|---|---:|---:|---:|---:|---:|
| `e1-t0-adamw-lr3e3` | `adamw` | `cosine` | `3e-3` | `2,3041` | `5,7190` | `0,129 %` | `31,86 %` |
| `e1-t0-adamw-lr15e4` | `adamw` | `cosine` | `1,5e-3` | `2,2712` | `5,6417` | `0,102 %` | `31,44 %` |
| `e1-t0-adamw-lr6e4` | `adamw` | `cosine` | `6e-4` | `2,1279` | `5,3019` | `0,073 %` | `31,15 %` |
| `e2-soap-lr4e3-p400` | `soap` (Full) | `cosine` | `4e-3` | `1,8925` | `4,7819` | `0,126 %` | `31,84 %` |
| `e2-soap-lr2e3-p400` | `soap` (Full) | `cosine` | `2e-3` | `1,8691` | `4,7324` | `0,096 %` | `31,40 %` |
| `e2-soap-lr1e3-p400` | `soap` (Full) | `cosine` | `1e-3` | `1,8435` | `4,6903` | `0,069 %` | `31,24 %` |
| `e2-normuon-lr1e2-p400` | `normuon_plus` | `cosine` | `1e-2` | `1,7407` | `4,4312` | `0,090 %` | `31,72 %` |
| `e2-normuon-lr2e2-p400` | `normuon_plus` | `cosine` | `2e-2` | `1,6720` | `4,2738` | `0,113 %` | `31,90 %` |
| **`e2-normuon_plus-wsd-p400`** | **`normuon_plus`** | **`wsd_1sqrt`** | **`2e-2`** | **`1,5974`** | **`4,1297`** | **`0,000 %`** | `32,10 %` |

### Etapa 3 · Ablación incremental de receta sobre `NorMuon++` + `wsd_1sqrt` (`800 pasos · 102,4 M tokens`)

| Variante | Cambio incremental | **BPB pond.** | Δ vs R0 | Loss fin | `deadzone` |
|---|---|---:|---:|---:|---:|
| `e3-r0-base-p800` | `NorMuon++` (`2e-2`, CWD) + `wsd_1sqrt` | `1,3625` | `0,0000` | `3,6438` | `33,00 %` |
| `e3-r1-wd0cool-p800` | `+ wd=0` en cooldown | `1,3611` | `−0,0014` | `3,6428` | `32,97 %` |
| `e3-r2-qapt20-p800` | `+ Continual QAPT` (`20 % → 24 %`) | `1,3457` | `−0,0168` | `3,6058` | `33,21 %` |
| `e3-r3a-teq1e3-p800` | `+ Tequila` (`λ=1e-3`) | `1,3464` | `−0,0161` | `3,6088` | `33,20 %` |
| **`e3-r3b-teq1e2-p800`** | **`+ Tequila` (`λ=1e-2`)** | **`1,3455`** | **`−0,0170`** | `3,6084` | `33,18 %` |

## Reproducción y comprobaciones

```bash
# Tests unitarios y paridad exacta con GPTNeoXForCausalLM (sin trust_remote_code)
python -m unittest experimentos/exp_ternarios_h1/test_ternarios_h1.py -v
python experimentos/exp_ternarios_h1/train.py --verificar-hf

# Entrenamiento completo ganador (500 M tokens, 3.906 pasos, ~1,05 h en 1× RTX 4090)
python experimentos/exp_ternarios_h1/train.py \
  --etapa minigolfo --optimizador normuon_plus --calendario wsd_1sqrt \
  --lr-2d 2e-2 --wd-cooldown-zero --qapt --qapt-start 0.20 --qapt-ramp 0.04 \
  --tequila-lambda 1e-2 --semilla 101 --variante h1-normuon-wsd-qapt-tequila-s101
```
