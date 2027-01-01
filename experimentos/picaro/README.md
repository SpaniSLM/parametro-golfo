# Tramontana & Pícaro (Parámetro Golfo · Minigolfo)

Self-contained PyTorch implementation for **Tramontana** (`1.0289 BPB`, 100% unweighted) and **Pícaro** (`1.0256 BPB`, smooth progressive language/domain loss weighting) under the Minigolfo `3.0e17` FLOPs budget (`500,000` sequential rows of `rubenfb23/parametro-golfo-train` @ `afaac338583a34e7437504a26f2bfb12f7424285`, official 16k ByteLevel BPE tokenizer).

## Architecture & Optimization
- **Backbone:** 16 layers, `d=640`, GQA-5 (`10` Q heads / `5` KV heads, `head_dim=64`), `ffn=2560` with `xIELU` activation, `CanonConv (k=4, <eos>-reset)` before QKV and FFN, `XSA`, `Gated Attention`, `Value Residual`, `U-Net` symmetric skips, and intra-document `<eos>` causal SDPA mask.
- **Lexical Memory & Output Head:** `lag` + `lag2` (`<eos>-reset`), collision-free coprime dual bigram tables (`65521 x 32` and `65519 x 32` with independent sigmoid gates, exhaustively verified zero joint collisions across all `16,384^2` bigrams), and a 3-way output mixture `[neural generation (z_loss=1e-4 + affine logit calibration), neural causal copy pointer (dim=64, null-key + suffix features), parameter-free exact 1..4-gram causal suffix continuation (weights 1/8/64/512)]`.
- **Optimizer:** `NorMuon V4` (split QKV orthogonalization, `v^-0.25` col/row second-moment scaling, adaptive cosine momentum, fixed-point polish, 2% trust cap, `Cautious WD`) + decoupled `AdamW` (`wd=0` on embeddings/bigrams), `batch=32` (`15,625` steps), `1-sqrt WSD` cooldown over the final 25% to `0.03`, `EMA=0.005`.
- **Attributions:** Built on open community advances in this repository: Cauce Léxico (`@EduardGilM`, PR #48), NorMuon V4 (`@maarcoscuesta18`, PR #67), and Brétema / Brétema v2.1 (`@rubenfb23`, PR #75–#78).

## FLOP & Parameter Accounting
- Parameters: `97,516,759` total = `97,516,759` active.
- `6 * N * D`: `292.55e15 <= 300e15`.
- Exact causal `FlopCounterMode` (dense matrices + causal attention + pointer + NorMuon V4 NS-5 + EMA + lexical index ops): `294.36e15 <= 300e15`.

## Reproduction Commands

### Tramontana (100% unweighted — `1.0289 BPB`)
```bash
python experimentos/picaro/train_frontier.py \
  --out resultados/tramontana --batch 32 --micro 32 \
  --layers 16 --d 640 --kv-heads 5 --ffn 2560 \
  --pointer 64 --pointer-null-key --pointer-suffix-feats \
  --suffix-branch --unet-skips --canon-conv --dual-bigrams --pair-dim 64 \
  --lag2 --ffn-act xielu --z-loss 1e-4 --logit-calib \
  --intra-doc-mask --value-residual \
  --normuon-v4 --cautious-wd --wd-tokens 0.0 --wd-pairs 0.0 \
  --decay-shape sqrt --decay-frac 0.25 \
  --cuts 10,25,50,75,100 --seed 101
```

### Pícaro (smooth progressive weighting — `1.0256 BPB`)
```bash
python experimentos/picaro/train_frontier.py \
  --out resultados/picaro --batch 32 --micro 32 \
  --layers 16 --d 640 --kv-heads 5 --ffn 2560 \
  --pointer 64 --pointer-null-key --pointer-suffix-feats \
  --suffix-branch --unet-skips --canon-conv --dual-bigrams --pair-dim 64 \
  --lag2 --ffn-act xielu --z-loss 1e-4 --logit-calib \
  --intra-doc-mask --value-residual \
  --normuon-v4 --cautious-wd --wd-tokens 0.0 --wd-pairs 0.0 \
  --decay-shape sqrt --decay-frac 0.25 \
  --lang-alpha 0.45 --byte-lang-beta 0.35 --wiki-boost 1.30 --lang-ramp-frac 0.55 \
  --cuts 10,25,50,75,100 --seed 101
```

### Pícaro + Full SOAP + WSD 1-sqrt + Cautious WD (`1.0284 BPB`, EXP-02)

Combina la arquitectura intacta de **Pícaro** (`model_frontier.py` sin cambios, PR #82 de `@ArthurOstapenko`, `97.516.759` parámetros) con el mejor optimizador de la línea de investigación **EXP-02** (**Full Two-Sided SOAP + WSD `1-sqrt` Straight-to-Zero + Cautious WD**, PR #83 de `@maurovidal23`).

- **Optimizador (`SoapFrontierOptim`):** Full Two-Sided SOAP (`max_precond_dim=4096`) con *Split QKV* exacto para GQA (`Q 640×640`, `K 320×640`, `V 320×640`), iteración de subespacio QR cada `30` pasos (+ alineación temprana en pasos `5, 10, 20`), `lr_soap=0,0014`, `wd_soap=0,1` con `Cautious WD`, `betas=(0,95, 0,984099)`, `shampoo_beta=0,984099`, `batch=40` (`12.500` pasos exactos = `500.000.000` tokens), `ema_rate=0,00625` y calendario WSD `1-sqrt` hasta `floor=0,0` en el último `35 %`.
- **Cómputo:** `97.516.759` parámetros totales y activos, `6ND = 292,55 PF`, `flops_measured = 299,48 PF ≤ 300 PF` (`modelo + atención 278,95 PF`, `soap 20,53 PF`, `ema + índices 0,0037 PF`).
- **Hardware:** `1 × NVIDIA GeForce RTX 3090` (24 GB), `2,9862 h` GPU (`10.750,42 s`), `46.490 tok/s`, `13,75 GiB` VRAM máx.
- **Resultados oficiales (`s101_picaro_soap_full_wsd/`, examen v1.2, FP32, `prefix_token_id=1`):**

| Corte | Tokens | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|---:|
| `ck_010` | 50 M | 1,1253 | 1,2580 | 1,3138 | 1,4535 | 1,2552 |
| `ck_025` | 125 M | 1,0338 | 1,1544 | 1,2121 | 1,3350 | 1,1538 |
| `ck_050` | 250 M | 0,9895 | 1,0936 | 1,1533 | 1,2597 | 1,0971 |
| `ck_075` | 375 M | 0,9578 | 1,0545 | 1,1151 | 1,2129 | 1,0596 |
| **`ck_100`** | **500 M** | **0,9329** | **1,0217** | **1,0822** | **1,1721** | **1,0284** |

```bash
python experimentos/picaro/train_frontier.py \
  --out resultados/s101_picaro_soap_full_wsd --batch 40 --micro 10 \
  --layers 16 --d 640 --kv-heads 5 --ffn 2560 \
  --pointer 64 --pointer-null-key --pointer-suffix-feats \
  --suffix-branch --unet-skips --canon-conv --dual-bigrams --pair-dim 64 \
  --lag2 --ffn-act xielu --z-loss 1e-4 --logit-calib \
  --intra-doc-mask --value-residual \
  --optim soap --soap-max-dim 4096 --soap-freq 30 --lr-soap 0.0014 --wd-soap 0.1 \
  --soap-warm 23 --cautious-wd --wd-tokens 0.0 --wd-pairs 0.0 \
  --ema-rate 0.00625 --decay-shape sqrt --decay-frac 0.35 --lr-floor 0.0 \
  --lang-alpha 0.45 --byte-lang-beta 0.35 --wiki-boost 1.30 --lang-ramp-frac 0.55 \
  --cuts 10,25,50,75,100 --seed 101
```
