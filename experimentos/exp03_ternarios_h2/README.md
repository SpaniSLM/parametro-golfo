# Modelos Ternarios · Hipótesis 2 (ADMM Dual / ProxQuant + Proyección por Curvatura Babai/ICD) y Unión H1+H2

Estudio experimental de cuantización ternaria `W1.58A16` (`{-α, 0, +α}` con escalas separadas por proyección `Q, K, V, O, Up, Down`) sobre la geometría exacta del baseline oficial de Minigolfo (`12L × 768d`, `97.638.912` parámetros, `84.934.656` ternarios, `2,929 × 10¹⁷` FLOPs, semilla `101`, `spanislm_bpb_heldout` v1.2 con `prefix_token_id=1`).

## Arquitectura del paquete

- `projections.py`: proyecciones `absmean`, `AltMin` exacto euclídeo y ponderado por Hessiano (`hessian_altmin_alpha`), Cholesky amortizado (`prepare_curvature_factors`), **Blocked Babai Nearest Plane** (`B=128`, `ActOrder`) e **Integer Coordinate Descent (`ICD`)** con acotación de escala `±15 %` y salvaguarda de monotonicidad cuadrática estricta.
- `ternary_h2.py`: `TernaryH2Linear` compatible con `torch.compile` (`0` *graph breaks*), estado dual `U` en FP32, operador proximal `ProxQuant`, desdoblamiento Lagrangiano `ADMM` (`smooth_to_discrete` / `discrete_ste`), actualización `sync_curvature` y telemetría (`r_primal`, `r_dual`, `r_flip`, `p_0`, ganancia cuadrática).
- `model.py`: `TernaryH2GPT`, exportación 100 % nativa a `GPTNeoXForCausalLM` (sin `trust_remote_code`) y verificación automática `verify_hf_ternary` (`<= 3` valores únicos por proyección `Q, K, V, O, Up, Down`).
- `optimizers.py` y `schedules.py`: `AdamW`, `SOAP` y `NorMuon++` (`Polar Express T=5`, `Split QKV`, `CWD`, `wd=0` en cooldown) junto con `wsd` y `wsd_1sqrt` (reutilizados de la línea H1 para la unión H1+H2).
- `train.py`: entrenamiento reanudable, `--verificar-hf`, ramificación en `ck_070` (`--save-branch-at` / `--desde-resume`) y `--babai-on-lock` / `--final-curv-polish`.
- `run_h2_stack.py`, `run_h2_phase2b.py`, `run_h1h2_union.py`: orquestadores reproducibles para sondas y corridas oficiales en GPU.
- `test_h2.py`: `9` tests unitarios en CPU (proyecciones, Babai/ICD en Hessianos anisotrópicos, ProxQuant, ADMM, `NorMuon++ + ADMM + Babai-Lock`, exportación y paridad HF).

## Resumen de resultados en Minigolfo (`500 M` tokens, semilla `101`)

| Estudio | Configuración | `ck_075` | **`ck_100` BPB** | ES | CA | GL | EU | Δ vs Denso (`1,1688`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline denso BF16 | Oficial (`baseline/train.py`) | `1,2267` | `1,1688` | `1,0491` | `1,1735` | `1,2297` | `1,3424` | `0,0000` |
| H3 `A0` (#144) | `AdamW` STE coseno `wd=0,1` | `1,3224` | `1,2403` | `1,1093` | `1,2477` | `1,3060` | `1,4293` | `+0,0715` |
| H3 `A0b` (#145) | `AdamW` STE WSD 75/25 `wd=0` | `1,2884` | `1,2028` | `1,0768` | `1,2082` | `1,2655` | `1,3866` | `+0,0340` |
| H3 `A2a` (#147) | `A0b` + Branch-and-Fix 90 % | `1,2875` | `1,2024` | `1,0762` | `1,2077` | `1,2657` | `1,3862` | `+0,0336` |
| **H2-L2 (`ADMM`)** | `AdamW` WSD + ADMM Dual (`smooth→Z`) + `AltMin` | `1,2670` | **`1,1988`** | `1,0738` | `1,2036` | `1,2641` | `1,3789` | `+0,0300` |
| **H2-L3a (`Babai-Lock`)** | `H2-L2` + Babai/ICD en lock-in (`70 %`) | `1,2658` | **`1,1988`** | `1,0736` | `1,2032` | `1,2638` | `1,3796` | `+0,0300` |
| **H2-L3b (`Babai-Periodic`)** | `H2-L2` + Babai cada `K=100` (`70→95 %`) | **`1,2618`** | `1,2057` | `1,0800` | `1,2102` | `1,2715` | `1,3867` | `+0,0369` |
| **Unión H1+H2** | `NorMuon++` + `wsd_1sqrt` + ADMM (`lock=55 %`) + Babai-Lock | **`1,2549`** | **`1,1877`** | `1,0629` | `1,1890` | `1,2505` | `1,3733` | `+0,0189` |
| H1 ganador (#171) | `NorMuon++` + `wsd_1sqrt` + QAPT (`20→24 %`) + Tequila | `1,2285` | **`1,1702`** | `1,0472` | `1,1715` | `1,2320` | `1,3531` | `+0,0014` |

## Comprobación rápida en CPU

```bash
python -m unittest experimentos/exp03_ternarios_h2/test_h2.py -v
python experimentos/exp03_ternarios_h2/train.py --verificar-hf
```

## Comandos reproducibles

### H2-L2 (`ADMM Dual + AltMin`, `1,1988` BPB)
```bash
python experimentos/exp03_ternarios_h2/train.py \
  --etapa minigolfo --semilla 101 --variante h2-l2-admm \
  --lr 6e-4 --schedule wsd --cooldown-frac 0.25 --floor 0.05 --wd 0.1 --cooldown-wd 0.0 \
  --metodo admm --projector altmin --admm-fwd smooth_to_discrete \
  --admm-start 0.10 --admm-lock 0.70 --rho-min 0.5 --rho-max 15.0 --rho-cool 0.0 \
  --beta-u 0.15 --z-every 5 --save-branch-at 0.70
```

### H2-L3a (`Babai-Lock @ 70 %`, `1,1988` BPB)
```bash
python experimentos/exp03_ternarios_h2/train.py \
  --etapa minigolfo --semilla 101 --variante h2-l3a-babai-lock \
  --lr 6e-4 --schedule wsd --cooldown-frac 0.25 --floor 0.05 --wd 0.1 --cooldown-wd 0.0 \
  --metodo admm --projector altmin --admm-fwd smooth_to_discrete \
  --admm-start 0.10 --admm-lock 0.70 --rho-min 0.5 --rho-max 15.0 --rho-cool 0.0 \
  --beta-u 0.15 --z-every 5 --babai-on-lock --curv-mu 0.25 --hessian-ema 0.0 \
  --curv-block-size 128 --icd-sweeps 1 --curv-pull 0.25 --final-curv-polish \
  --desde-resume resultados/exp03_ternarios_h2/minigolfo/h2-l2-admm-s101/resume_070.pt
```

### Unión H1+H2 (`NorMuon++ + wsd_1sqrt + ADMM + Babai-Lock @ 55 %`, `1,1877` BPB)
```bash
python experimentos/exp03_ternarios_h2/train.py \
  --etapa minigolfo --semilla 101 --variante h1h2-normuon-admm-babai \
  --opt normuon_plus --lr-2d 0.02 --wd-2d 0.01 \
  --schedule wsd_1sqrt --floor 0.0 --cooldown-frac 0.35 --cooldown-wd 0.0 \
  --metodo admm --projector altmin --admm-fwd smooth_to_discrete \
  --admm-start 0.10 --admm-lock 0.55 --rho-min 0.015 --rho-max 0.45 --rho-cool 0.0 \
  --beta-u 0.15 --z-every 5 --babai-on-lock --curv-mu 0.25 --hessian-ema 0.0 \
  --curv-block-size 128 --icd-sweeps 1 --curv-pull 0.20 --final-curv-polish
```
