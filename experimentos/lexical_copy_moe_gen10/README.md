# Entrenador de referencia Minigolfo (`lexical-copy-moe-gen10`)

Implementación mínima y autocontenida en PyTorch estándar que reproduce la arquitectura y matemática exacta de **LexicalCopyMoE Gen-10 B3** (`gen10_b3_512e_hg_bigram_joint_full_s101`):

- **Tronco:** `LexicalCopyMoEForCausalLM` (`16L`, `d=512`, `GQA 6/2`, `hd=64`, `Clean-CLB S=2` Cayley ortogonal de 2 flujos, sin skips `U-Net` ni `Engram` ni rama de sufijos).
- **MoE ultra-granular + reloj de arena:** `512` expertos enrutados `top-10` (`h=96`) + `1` experto compartido con puerta de anchura variable `layer_shared_intermediate = [448, 128×13, 384, 640]`, activación `Spline-KAN7` C1 y balanceo dual ponderado causalmente por idioma (`gamma=0,005` hasta `0,70`, decaimiento lineal a `0,0` en `0,90`, `aux_loss=0,005`).
- **Memoria en red y cabeza de salida:** `lex_v6` (9 tablas coprimas 96d + `PLE` rango 48), `MorphEmb 48d`, `LagEmb`, `XSA`, `ROSA-0`/`ROSA-mid`, `CanonConv k=8`, `Gated Attention`, `Value Residual`, `ReadoutSkip (5, 8, 12)`, copia multicapa 4 cabezas (`copy_induction_head=True`), `lm_head` desatado, `DirectBigramLogits` (`16384×16384`, puerta inicial `-2,0`), calibración logit monótona y `z_loss=0,0001`.
- **Memoria conjunta de n-gramas (`joint_ngram.py`):** co-entrenada desde el paso 0 (órdenes `3..7`, `min_count=2`, compuerta oculta `64`, `0,5·NLL(mezcla) + 0,5·NLL(red)`). Totalmente causal y aislada por `<eos>`: en época 1 el chunk `k` solo consulta filas `[0, k·50.000)`; en época 2 el chunk `k` usa *leave-one-chunk-out*.
- **Optimización:** `NorMuon` (`NS=5` con pulido polar final en tronco y en los 512 expertos, `lr=0,016`, `CWD=0,02`) + `DenseAdEMAMix` solo en `head_params` (`alpha=3,0`, `beta2=0,999`, `beta3=0,995`, `t_warmup=2000`; `embed_tokens` queda en `AdamW`) + `AdamW` dedicado para tablas hash (`lr=0,008`, `wd=0,04`), `bigram_logits` (`lr=0,004`, `wd=0,08`), routers/gates (`lr=0,0015`, `wd=0,0`) y `nodecay` (`lr=0,0015`, `wd=0,0`). Recorte desacoplado (`decouple_lex_clip=True`).
- **Calendario:** `wsd_1sqrt` (`cooldown=0,60`, `warmup=0,015`, `min_lr=0,005`), `dropout_schedule=epoch_floor18` (`lex`: `0,08 → 0,18 → 0,18`; `resid`: `0,02 → 0,03 → 0,00`), EMA FP32 (`min_decay=0,002`, `every=4`). En el corte final (`ck_100`) se exporta `live`, seleccionado frente a `ema` estrictamente en `eval_val_clean.npz`.

> Script de referencia en PyTorch estándar equivalente en matemáticas; las trayectorias BF16 bit a bit pueden variar según hardware y kernels.

## Datos, parámetros y contabilidad exacta (estricto 500k filas)

Consume únicamente las primeras `500.000` filas en orden estricto de [`rubenfb23/parametro-golfo-train`](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train) (`revision = afaac338583a34e7437504a26f2bfb12f7424285`), sin barajar:

- `1,712` épocas secuenciales (`856.000` filas servidas, **`356.000` `filas_repetidas`**, `856.000.000` tokens), contexto `1000`, lote global `50` (`50.000` tok/paso), `17.120` pasos, semilla `101`.

### Contabilidad de parámetros entrenables y FLOPs

| Concepto | Valor |
|---|---:|
| Parámetros entrenables totales | `1.340.924.766` |
| Parámetros activos | `53.320.542` |
| Parámetros activos (vocabulario estricto) | `56.466.078` |
| `6ND` activos | `2,7385e17` |
| `6ND` vocabulario estricto | `2,9001e17` (`<= 3,0e17`) |
| `F_tri` activo | `2,6347e17` |
| `NS5` (`NorMuon`, `NS=5` tronco y 512 expertos) | `3,1179e16` |
| **`F_tri + NS5` (conservador)** | **`2,9465e17` (`<= 3,0e17`)** |

## Créditos

Esquema léxico `lex_v6` de `@Iznardo`; expertos de grano fino y `NS=5` en expertos de `@Neorichi`; `Clean-CLB S=2` de `@ArthurOstapenko`; co-entrenamiento de memoria exacta de n-gramas de `@pablosanchezcontento-afk`; mantenimiento de suelo de dropout en época 2 junto a `@ploliver`; y exclusión de tablas hash dispersas en AdEMAMix (AdamW dedicado) junto a `@DAG00DAG33`.

## Uso

Desde la raíz del repositorio:

```bash
python experimentos/lexical_copy_moe_gen10/train.py --salida resultados/lexical-copy-moe-gen10
```
