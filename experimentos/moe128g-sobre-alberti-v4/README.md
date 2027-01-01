# moe128g-sobre-alberti-v4: alberti-v4 con expertos de grano fino (128 × 160, top-6)

## Qué es

Este experimento toma **alberti-v4**, el preset `alberti_v4_b` de Iznardo @ `f2c477a` (PR #193, n.º 1 de Minigolfo con 0,9534), y le hace **un solo cambio**: parte cada experto en dos.

| | alberti-v4 | este experimento |
|---|---|---|
| expertos enrutados por capa | 64 × 320 | **128 × 160** |
| expertos activos por token | top-3 | **top-6** |
| anchura enrutada activa por token | 3 × 320 = 960 | 6 × 160 = 960 |
| neuronas de expertos por capa | 20.480 | 20.480 |
| router por capa | 512 → 64 | 512 → 128 (+32.768 parámetros) |
| coeficientes Spline-KAN por capa | 9 × 320 | 9 × 160 (−1.440) |

Por token se activa la misma anchura y el banco de expertos es igual de grande, pero cada token elige entre muchas más combinaciones. Es la segmentación fina de expertos de DeepSeekMoE (Dai et al., 2024, arXiv:2401.06066). Krajewski et al. (2024, arXiv:2402.07871) estudian esa granularidad como un hiperparámetro más de las leyes de escala.

Todo lo demás es alberti-v4 sin tocar:
- experto compartido de 576 con puerta;
- balanceo wRouter por idioma, con `router_bias`, γ y aux_loss iguales;
- Spline-KAN;
- NorMuon + AdEMAMix, calendarios, dropout, Domain Annealing, EMA y exportación;
- datos, orden y número de pasos.

El código está en [`modeling_w7.py`](modeling_w7.py), que añade el preset `alberti_v4_b_moe128g` en `make_w7_config`, y en [`train_w7.py`](train_w7.py), que lo añade a `--preset`. El resto de ficheros son copias exactas del original (ver [NOTICE](NOTICE)).

## Comando exacto

Desde esta carpeta, en Linux con una GPU NVIDIA (usó 70,9 GB en una H200 NVL):

```bash
python test_integrity_w7.py   # tests de alberti-v4 sin cambios; acaba en "ALL WAVE 7 INTEGRITY ... PASSED"
python train_w7.py --out RUN --cache-dir CACHE \
  --preset alberti_v4_b_moe128g --seed 101 --max-rows 765000 --wrap-rows 500000 --batch 64 --micro 32 \
  --cuts 10,25,50,75,100 --ademamix --save-raw-ck100 --ema-rate 0.0020
```

Es el comando de alberti-v4 con otro preset y sin `--eval-proxy`. `train_w7.py` descarga el tokenizador oficial (verificado por SHA-256) y el primer fichero del dataset en la revisión `afaac33`. Lee solo las primeras 500.000 filas, en orden, y vuelve a empezar por la primera al llegar a la 500.000.

Cada `ck_XXX` se evaluó con el examen oficial:

```bash
lm_eval --model hf --model_args pretrained=RUN/ck_XXX,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks --batch_size 8 --output_path EVAL/ck_XXX
```

## Presupuesto

Lo calcula la auditoría de alberti-v4 (`flops_audit_w7.py`, sin cambios) antes del paso 1:

| | alberti-v4 | este experimento |
|---|---:|---:|
| pasos × lote | 11.953 × 64 | 11.953 × 64 |
| tokens | 764.992.000 | 764.992.000 |
| filas distintas / repetidas | 500.000 / 264.992 | 500.000 / 264.992 |
| parámetros totales | 713.660.886 | 714.224.790 |
| parámetros activos | 64.600.406 | 65.164.310 |
| 6·N_act·D | 2,96513e17 | **2,99101e17** (margen 0,30 %) |
| auditoría extendida | 2,92397e17 | 2,82380e17 |
| FLOPs declarados = máx(6ND, ext) | 2,96513e17 | **2,99101e17** |

La auditoría extendida baja aunque suban los parámetros activos. El motivo es el Newton-Schulz de NorMuon sobre los tensores 3D del MoE: 128 matrices de 160 × 512 cuestan la mitad que 64 de 320 × 512 (optimizador: 2,534e16 → 1,262e16 FLOPs). La parte de modelo y atención sube un 1 % (2,6623e17 → 2,6893e17).

## Resultados

BPB del examen v1.2 (lm-eval 0.4.13, FP32, `prefix_token_id=1`, `trust_remote_code=True`), checkpoint EMA de cada corte. Semilla 101.

| Corte | alberti-v4 publicado (B200) | E0: alberti-v4 reproducido (H200) | **este experimento (H200 NVL)** | Δ frente a E0 |
|---|---:|---:|---:|---:|
| ck_010 | 1,1823 | 1,1821 | 1,1797 | −2,4 mBPB |
| ck_025 | 1,0591 | 1,0586 | 1,0541 | −4,5 mBPB |
| ck_050 | 1,0019 | 1,0012 | 0,9970 | −4,2 mBPB |
| ck_075 | 0,9713 | 0,9701 | 0,9665 | −3,6 mBPB |
| **ck_100** | **0,9534** | **0,9524** | **0,9485** | **−3,9 mBPB** |

En ck_100, por lengua:

| | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|
| alberti-v4 publicado | 0,8703 | 0,9437 | 1,0045 | 1,0784 | 0,9534 |
| E0 (reproducción) | 0,8697 | 0,9425 | 1,0035 | 1,0766 | 0,9524 |
| este experimento | **0,8666** | **0,9381** | **0,9975** | **1,0737** | **0,9485** |

E0 es el código y el comando de alberti-v4 sin tocar, con la misma semilla, en una H200. Este experimento corrió en una H200 NVL; las dos son Hopper. E0 queda a −1,0 mBPB de la cifra publicada, que se obtuvo en una B200. Por eso la comparación justa es contra E0: −3,9 mBPB en el corte final, y mejora en las cuatro lenguas y en los cinco cortes.

Segunda semilla (102), con el mismo comando y otra H200 NVL:

| Corte | semilla 101 (el envío) | semilla 102 | media | Δ media frente a E0 |
|---|---:|---:|---:|---:|
| ck_010 | 1,1797 | 1,1811 | 1,1804 | −1,7 mBPB |
| ck_025 | 1,0541 | 1,0551 | 1,0546 | −4,0 mBPB |
| ck_050 | 0,9970 | 0,9965 | 0,9968 | −4,4 mBPB |
| ck_075 | 0,9665 | 0,9657 | 0,9661 | −4,0 mBPB |
| **ck_100** | **0,9485** | **0,9475** | **0,9480** | **−4,4 mBPB** |

Con la semilla 102, ck_100 por lengua da ES 0,8658, CA 0,9371, GL 0,9963 y EU 1,0722. La semilla del envío (101) se fijó antes de ver resultados; la 102 solo sirve para medir el ruido.

Comprobaciones en la GPU:
- `test_integrity_w7.py` de alberti-v4 pasa;
- la auditoría de FLOPs del entrenador da 2,99101e17 antes del paso 1;
- la comprobación de causalidad de la PR #149 sobre ck_100, en FP32, también pasa: future_diff 0, batch_diff 1,7e-5 y error de logsumexp 2,4e-7.

Sin EMA, ck_100 da 0,9491 (`ck_100_raw`, solo diagnóstico). El envío usa ck_100, con EMA, como alberti-v4.

## Notas

- **Coste.** 1,57 horas de una H200 NVL, a 135.005 tokens/s de media (154.000 sin evaluaciones simultáneas), con 70,9 GB de VRAM máxima. Por esa cifra debería caber en una GPU de 80 GB con micro 32, aunque no lo he probado.
- **Otras granularidades.** Con la misma semilla también se probó MoE-80 × 320 top-3, más expertos del mismo tamaño (+25 % de parámetros de expertos). No mejoró: 1,1815 / 1,0585 en ck_010 / ck_025 frente a 1,1821 / 1,0586 de E0, y se paró en ck_025. También se probó partirlos en cuatro, MoE-256 × 80 top-12, con 11.742 pasos para no pasarse de cómputo. Dio 1,1886 / 1,0594 en ck_010 / ck_025, peor que este experimento (1,1797 / 1,0541), y también se paró en ck_025. En estas pruebas, lo que ayudó fue partir los expertos en dos, no tener más ni partirlos en cuatro.
- **Semillas.** Con cuatro semillas, el baseline denso varía con una desviación típica de 1,8 mBPB en ck_100 (PR #210). Con esa cifra, la diferencia entre la media de dos semillas y una sola semilla de E0 tiene un error típico de 1,8 × √(1/2 + 1) ≈ 2,2 mBPB. La mejora medida, −4,4 mBPB, son unas 2 veces ese error. E0 tiene una sola semilla.
- **Verificación.** `leaderboard/verificar.py --todos --codigo-revisado`, sobre los pesos publicados y en una H200 NVL con batch automático (28), reproduce las cinco puntuaciones declaradas a 4 decimales. También cuenta 714.823.921 parámetros en los pesos frente a 714.224.790 declarados: +0,084 %, dentro de la tolerancia del 0,1 %.
- **Crédito.** Todo el modelo y el entrenador son de Iznardo (alberti-v4, Apache-2.0). Aquí solo cambia la forma del MoE.
