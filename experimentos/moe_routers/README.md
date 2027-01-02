# `r9_ternary_experts_null` — MoE con banco de expertos ternario 1,58-bit (Minigolfo)

Experimento controlado en **Parámetro Minigolfo** (`<= 3 × 10¹⁷` FLOPs, semilla `101`, `14.800` pasos, `947,2 M` tokens) que traslada la receta ternaria H1 (PR `#171`: **Continual QAPT `20→24 %` + Tequila `1e-2` + `wd=0` en cooldown WSD `75–100 %`**) al banco de expertos de un MoE con router global de expertos nulos (`r6b_global_null_top8`).

## Arquitectura (`preset M`)

- **Tronco:** `14` capas × `d = 512`, GQA `8Q / 2KV` (`head_dim = 64`), RoPE (`θ = 10.000`), máscara intra-documento en `<eos>`, contexto `1.000`, vocabulario oficial `16.384` sin compartir embeddings.
- **MoE:** `64` expertos enrutados (`d_exp = 160`) + `16` slots nulos + `1` experto compartido (`d_sh = 768`), router global `top-8` con `global_null_bias` compartido entre las 14 capas (`k_medio ≈ 6,0`).
- **Parámetros:** **`184,35 M` totales / `51,31 M` activos** por token.
  - **Ternario puro 1,58-bit `{-α, 0, +α}` (en eval/export):** `146,80 M` (**79,6 %** del modelo — todo el banco de expertos `w_up` y `w_down`, con `34,8 %` de ceros exactos en `ck_100`).
  - **Precisión completa (FP/BF16):** `37,55 M` (**20,4 %** — `embed_tokens`, `lm_head`, atención `Q/K/V/O`, experto compartido, routers y normas).
- **Optimizador y calendario:** `NorMuon` 2D/3D (NS-5 / NS-3, `lr = 0,015`, Cautious WD `0,02`, `wd = 0` en cooldown `75–100 %`) + `AdamW` (`emb_lr = 0,003`, `router_lr = 0,0015`), WSD `1 − √t` (`warmup 3 %`, `cooldown 25 %`, suelo `5 %`), `batch = 64` (`microbatch = 16`).

## Comando reproducible

```bash
python3 experimentos/moe_routers/train.py \
  --preset M \
  --router r9_ternary_experts_null \
  --semilla 101 \
  --batch 64 \
  --microbatch 16 \
  --pasos 14800 \
  --log-every 100 \
  --eval-all-cuts \
  --eval-batch 16 \
  --salida resultados/moe_full_M/r9_ternary_experts_null
```

## Resultados oficiales en Minigolfo (`spanislm_bpb_heldout` v1.2, `lm_eval 0.4.13`, `prefix_token_id=1`)

| Corte | Tokens (`M`) | `r0_baseline` (BF16) | `r3b_null` (BF16) | **`r9_ternary_experts_null`** | Δ `r9 − r3b` |
|---|---:|---:|---:|---:|---:|
| `ck_010` | 94,7 | 1,3295 | 1,3283 | 1,7031 *(pre-QAPT evaluado en ternario)* | +0,3748 |
| `ck_025` | 236,8 | 1,2048 | 1,2026 | **1,2225** | +0,0199 |
| `ck_050` | 473,6 | 1,1407 | 1,1397 | **1,1596** | +0,0199 |
| `ck_075` | 710,4 | 1,1150 | 1,1136 | **1,1347** | +0,0211 |
| **`ck_100`** | **947,2** | **1,0238** | **1,0235** | **1,0429** | **+0,0194** |

Desglose por lengua en `ck_100`: **ES `0,9386`** · **CA `1,0394`** · **GL `1,0984`** · **EU `1,1997`** → **`1,0429` ponderado** (`−0,1259` frente al baseline denso oficial `1,1688`, y `−0,1273` frente al denso ternario H1 de PR `#171` `1,1702`).

Los 5 JSON oficiales filtrados y las trazas de entrenamiento están en `s101_r9_ternary_experts_null/`.
