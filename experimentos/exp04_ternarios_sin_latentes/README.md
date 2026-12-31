# exp04 · MoE ternario sin pesos latentes (`votos` vs `lagrangiano` vs `ste`)

Comparación controlada en Minigolfo (`500 M` tokens, `3.906` pasos, ventana `1.000`, semilla `101`, `spanislm_bpb_heldout` v1.2 con `prefix_token_id=1`) de tres recetas para entrenar expertos MoE ternarios (`{-α, 0, +α}`) desde cero, incluyendo dos métodos **sin pesos maestros continuos**:

1. **`votos`**: réplica exacta de la regla de votación de `david_morell` (trits `int8` + contador `int8`, `umbral=8`, `banda=0.25`, escala fija por matriz `1/sqrt(2*d_in)`).
2. **`lagrangiano`**: optimizador propio *Proximal Linearized ADMM* sin latentes (trits `int8` + acumulador dual `dual_q int8`, redondeo estocástico, `beta_dual=0.98`, `eta_dual=0.20`, `clip_u=3.0` y escala escalar aprendible `log_alpha` por matriz con `weight_decay=0.0`).
3. **`ste`**: réplica exacta del control con pesos latentes FP32 + AdamW (`absmean` por matriz).

Las tres ramas comparten el mismo tronco continuo, inicialización efectiva (`nats_inicio_m0 ≈ 9,8062–9,8064`), hiperparámetros de entrenamiento (`BATCH=128`, `CTX=1000`, `LR=6e-4`, coseno `warmup=0.02`, `floor=0.1`, `WD=0.1`, `CLIP=1.0`, `AUX_WEIGHT=0.005`) y orden exacto de los datos (`rubenfb23/parametro-golfo-train`, revisión `afaac338583a34e7437504a26f2bfb12f7424285`, shard 0, `head_sha256=8d4c8798544b5659f6a06c122d60246712454f1505c7e2f179a908eac3f191ab`).

## Arquitectura y vectorización

- Geometría (sobre `baseline/model.py`, con MoE SwiGLU y rama común): `12` bloques, `d=640`, `10` cabezas, `h=512`, `compartido=768`, `n=32` expertos, `k=2` por token, `vocab=16.384`, `contexto=1.000`.
- Parámetros: **`425.637.504` totales**, **`71.743.104` activos**, **`377.487.360` ternarizables** (`1.152` matrices de expertos).
- Cómputo (`6ND` sobre parámetros activos): `2,152 × 10¹⁷` FLOPs (`499.968.000` tokens).
- Peso estimado empaquetado para inferencia: `181,84 MiB` a 2 bits (`163,84 MiB` a 1,6 bits).
- Implementación vectorizada en `model.py`: tensores apilados `(n, out, in)` ejecutados con `F.grouped_mm` en CUDA BF16 (paridad numérica `max diff = 0.0` frente al bucle por experto en forward y backward, y `~4,5×` de aceleración en RTX 4090, con fallback automático en CPU/FP32).
- Exportación Hugging Face autocontenida (`modeling_moe_ternario.py` con `register_for_auto_class`, router en FP32 y `verify_hf_ternary`).

## Estructura de la carpeta

```text
experimentos/exp04_ternarios_sin_latentes/
├── __init__.py
├── model.py                   # MoE apilado (F.grouped_mm), reglas votos/lagrangiano/ste, SondaConflicto y exportar_hf
├── modeling_moe_ternario.py   # Modelo causal HF autocontenido (trust_remote_code=True)
├── train.py                   # Entrenador reanudable y --verificar-hf
├── eval_suite.py              # Evaluación oficial con lm_eval (prefix_token_id=1, v1.2)
├── test_exp04.py              # 9 tests unitarios en CPU
├── s101_lagrangiano/          # 5 JSON filtrados, bpb_minigolfo.json, resumen.json, config.json, log.jsonl
├── s101_ste/                  # 5 JSON filtrados, bpb_minigolfo.json, resumen.json, config.json, log.jsonl
└── s101_votos/                # 5 JSON filtrados, bpb_minigolfo.json, resumen.json, config.json, log.jsonl
```

## Piloto previo de 40 pasos (réplica del paquete de `david_morell`)

Antes de escalar a Minigolfo se ejecutó el piloto corto de 40 pasos (`4L × d=256`, `8` expertos, `k=2`, `12.337.696` parámetros totales / `7.619.104` activos) en RunPod (`NVIDIA GeForce RTX 3090`, PyTorch `2.9.1+cu128`, `14/14` tests unitarios del piloto en verde, `filas_sha256=1762c4bc6138cbbf6ee99d752e71f08a585f7306cc57fcfb1d103125a95f5f7c`, `nats_inicio=9,7756`):

- `votos`: `nats_fin=7,6852`, `489.701` trits cambiados (`7,78 %`), pico `712,3 MiB`, `10,18 s`, sonda `sin indicio` (`348` muestras/grupo).
- `ste`: `nats_fin=7,7622`, pico `749,6 MiB`, `9,42 s`, sonda `sin indicio` (`632` muestras/grupo).

## Resultados en Minigolfo (`spanislm_bpb_heldout` v1.2)

Todos los entrenamientos y evaluaciones oficiales se ejecutaron en `1 × NVIDIA GeForce RTX 4090` (PyTorch `2.11.0+cu128`, `transformers 4.57.6`, `lm_eval 0.4.13`). Los `15/15` checkpoints superan `es_ternario_puro=True` (`1.152` matrices, `max_unique=3`).

### 1. Evolución de BPB ponderado

| Rama / Referencia | `ck_010` | `ck_025` | `ck_050` | `ck_075` | **`ck_100`** | `ES / CA / GL / EU` (`ck_100`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline denso BF16 (`97,6 M`) | `1,8543` | `1,4128` | `1,2650` | `1,1976` | `1,1688` | `1,0491 / 1,1735 / 1,2297 / 1,3424` |
| `#171` denso ternario (latentes) | `1,4847` | `1,3902` | `1,3053` | `1,2285` | `1,1702` | `1,0472 / 1,1715 / 1,2320 / 1,3531` |
| **`ste`** (MoE, latentes FP32) | `1,9438` | `1,4592` | `1,2774` | `1,2037` | **`1,1728`** | `1,0522 / 1,1772 / 1,2356 / 1,3469` |
| **`lagrangiano`** (MoE, sin latentes) | `2,2174` | `1,7442` | `1,3880` | `1,2631` | **`1,2350`** | `1,1075 / 1,2387 / 1,2997 / 1,4216` |
| **`votos`** (MoE, sin latentes) | `2,0638` | `1,5589` | `1,3508` | `1,2860` | **`1,2624`** | `1,1279 / 1,2715 / 1,3279 / 1,4568` |

### 2. Memoria, velocidad y dinámica de entrenamiento

| Rama | Estado estático | Pico VRAM (`mb=16`) | `tok/s` · Horas GPU | Flips acum. (pico ventana → cierre) | `aux` · `carga_c0` (`3.906`) | `p0` · `%` distintos | Sonda (`n=1024`) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| `ste` | `4,7573 GiB` | `18,6009 GiB` | `76.906` · `1,8058 h` | n/a | `1,1008` · `2.324 / 14.537` | `0,2840` · `28,81 %` | `sin indicio` |
| `lagrangiano` | **`1,2417 GiB`** | **`15,1009 GiB`** | **`80.255`** · `1,7305 h` | `3.035.097.926` (`99,5 M` → **`10`**) | **`1,0871`** · `1.778 / 22.164` | `0,3042` · `49,74 %` | `sin indicio` |
| `votos` | **`1,2417 GiB`** | `15,5400 GiB` | `79.823` · `1,7399 h` | `9.343.645.402` (`140,6 M` → `16,6 M`) | `1,2630` · `1.105 / 114.225` | `0,3383` · `66,64 %` | `sin indicio` |

### 3. Hallazgos principales

- **Sin latentes, `lagrangiano` supera a `votos` en `−0,0274` BPB y en los 4 idiomas** (`ES −0,0204`, `CA −0,0328`, `GL −0,0282`, `EU −0,0352`) con idéntico estado estático (`1,2417 GiB`), `−0,44 GiB` de pico VRAM y `3,08×` menos flips acumulados. Supera a `votos` en pérdida alrededor del paso `2.550–2.600`, enfría de forma natural hasta **`10` flips** en el paso `3.906` (`alpha_med`: `0,02905 → 0,02562` en paso `1.850 → 0,02796`) y mantiene mejor balance del router (`aux=1,0871`) que `votos` (`aux=1,2630`, monopolio severo en capa 0) e incluso que `ste` (`1,1008`).
- **Con latentes FP32 (`ste`)**, el MoE ternario queda a solo **`+0,0040` BPB** del baseline BF16 (`1,1688`) y **`+0,0026`** de `#171` (`1,1702`, mejorándolo en euskera: `1,3469` vs `1,3531`), a costa de `3,83×` más estado estático (`4,7573 GiB`) y `+3,50 GiB` de pico VRAM frente a `lagrangiano`.
- **Sonda de conflicto:** `sin indicio` en las tres ramas (`1.024` muestras por grupo).

## Reproducir

```bash
# Tests unitarios en CPU
python -m unittest discover -s experimentos/exp04_ternarios_sin_latentes -p "test_*.py" -v

# Verificación de exportación HF
python experimentos/exp04_ternarios_sin_latentes/train.py --verificar-hf

# Entrenamiento completo en GPU CUDA con BF16 (cambia --modo a lagrangiano, ste o votos)
python experimentos/exp04_ternarios_sin_latentes/train.py \
  --modo lagrangiano --semilla 101 --microbatch 16 --beta-dual 0.98 --eta-dual 0.20

# Evaluación oficial de los 5 cortes
python experimentos/exp04_ternarios_sin_latentes/eval_suite.py \
  resultados/exp04_ternarios_sin_latentes/s101_lagrangiano
```

*(Los JSON de `s101_{lagrangiano,ste,votos}/results_ck_*.json` están filtrados con `leaderboard/preparar_envio.py::filtrar`, conservando solo los campos requeridos por `bpb_ponderado.py`.)*

## Atribuciones y licencia

Implementación propia en PyTorch bajo licencia Apache-2.0, basada en `baseline/model.py` y `baseline/train.py` de este repositorio. La regla `votos`, la variante `ste` y el diseño del MoE con sonda de conflicto replican conceptualmente el paquete piloto de `david_morell` compartido en el hilo de *Modelos ternarios* de CervantesLabs (Discord). La variante `lagrangiano` implementa una actualización propia de ADMM proximal linealizado con acumulador dual `int8` y escala `log_alpha` aprendible. No se incluye código ni pesos copiados de terceros.
