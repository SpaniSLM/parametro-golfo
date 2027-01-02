# MorfMoRE para Minigolfo

Arquitectura original para Minigolfo (`spanislm-16k-baseline`, `max_length=1000`, prefijo secuencial estricto de `rubenfb23/parametro-golfo-train` @ `afaac338583a34e7437504a26f2bfb12f7424285`) que combina cinco mecanismos propios dentro de un presupuesto estrictamente auditado (`<= 293 PF` operativos y `<= 280 PF` 6ND conservador incluyendo todas las filas de tablas de consulta):

1. **MoRE condicionado por profundidad (`Depth-Conditioned Mixture of Reused Experts`):** los expertos enrutados se almacenan en grupos compartidos por bloques de capas adyacentes (2 capas por grupo en v2). Cada capa conserva su enrutador FP32, su experto compartido, un vector aprendido `depth_input` antes del enrutado y una escala `depth_scale` en la salida. Compartir el almacenamiento entre dos capas duplica los tokens efectivos por experto y reduce a la mitad el coste de Newton–Schulz sobre expertos.
2. **MorphEmbed + MoS-Morph:** composición morfológica exacta sin colisiones sobre los 16.384 tokens del tokenizador oficial (inversión ByteLevel + UTF-8 `surrogateescape`, n-gramas de caracteres de longitud 2–4: 28.286 n-gramas únicos y 317.388 apariciones, empaquetados en CSR en `config.json`). Se compone una sola vez por microlote. `MoS-Morph` añade una segunda distribución generativa de rango bajo (`r=64` en v2, `r=128` en v1) que rompe el cuello de botella de la softmax y se especializa empíricamente en tokens poco frecuentes (`mos_pi2_rare` +30–46 % por encima de `mos_pi2` global).
3. **TN-gram PLE (`Tensorized N-gram Per-Layer Embeddings`):** factorización multiplicativa compartida de bigramas y trigramas sobre formas canónicas (`U_0, U_1, U_2` de rango 48) más dos residuos coprimos sensibles a mayúsculas/superficie (`65.521/65.519 × 16` en v2; `16.381/16.411 × 16` en v1), inyectados en cada capa mediante puerta de 64 canales. Toda la memoria se contabiliza íntegra dentro del cálculo conservador 6ND.
4. **CopyAbstain verificado (7 ramas en v2, 3 ramas en v1):** en v2 mezcla el generador morfológico con dos punteros causales de 32 dimensiones con distintos papeles —**puntero de copia de token** (`j <= t`, copia `ids[j]`) y **puntero de inducción neuronal** (`j < t`, copia `ids[j+1]`), ambos con 32 cubos logarítmicos de distancia y sesgo causal de frecuencia— y **cuatro ramas simultáneas de sufijos exactos** (`n = 1..4`) con decaimiento exponencial de recencia aprendido. Antes de mezclar, la puerta de abstención verifica la log-probabilidad exacta del generador `log p_gen(c_k)` para el candidato modal de cada rama junto con confianza, recencia y corroboración entre ramas, reutilizando la misma pasada por bloques del vocabulario sin multiplicaciones extra.
5. **Atención causal por bloques verificable (`attn_block_size=256`) y ponderación acotada por ESS (`>= 88 %`):** en v2 las consultas se dividen en bloques de 256 posiciones pasando únicamente claves/valores hasta el final de cada bloque (`655.360` posiciones cargadas por secuencia incluyendo el relleno y los triángulos diagonales, con factor 14 incluyendo recomputación QK). La ponderación por idioma y fuente (Wikipedia) usa los repartos empíricos del propio prefijo de entrenamiento con rampa lineal al 50 % y cota cerrada de tamaño efectivo de muestra `ESS >= 0,88` (0,8937 teórico en el prefijo oficial).

Todas las dependencias causales y de frontera de documento se reinician exactamente en cada token `<eos>`.

## Presets y presupuestos exactos

Presupuestos verificados mediante `python -m morfmore.budget` (`1 PF = 10¹⁵ FLOPs`, tope preventivo `293 PF`, tope oficial `300 PF`):

| Preset | Tokens | Capas / Ancho | MoRE (grupos × exp × FFN, top-k, comp.) | Parámetros tot / act | Operating PF | 6ND PF (conserv.) |
|---|---:|---|---|---:|---:|---:|
| `morfmore-v1` | 500 M | 12 × 640 | 2 × 64 × 448, top-4, comp. 768 | 120.991.916 / 75.116.716 | 279,0877 | 225,3501 |
| `morfmore-wide768` | 500 M | 12 × 768 | 3 × 32 × 512, top-2, comp. 768 (sin MoS) | 129.554.759 / 72.931.655 | 286,7867 | 218,7950 |
| `morfmore-simrouter` | 500 M | 12 × 640 | 2 × 64 × 448, top-4, xIELU + DepthAttn + Sim | 120.999.870 / 75.124.510 | 279,4921 | 225,3735 |
| `morfmore-v2-500` | 500 M | 12 × 768 | 6 × 32 × 576, top-2, comp. 768 (v2) | 237.331.219 / 88.695.571 | 287,3593 | 266,0867 |
| `morfmore-v2-900` | 900 M | 12 × 512 | 6 × 64 × 576, top-2, comp. 256 (v2) | 263.125.133 / 50.788.493 | 288,1536 | 274,2579 |
| `morfmore-v2-1000` | 1.000 M | 10 × 512 | 5 × 96 × 448, top-2, comp. 512 (v2) | 257.559.736 / 46.533.816 | 285,9617 | 279,2029 |

## Resultados experimentales en 1 × RTX 4090 (24 GB)

Evaluación oficial con `lm_eval==0.4.13`, `transformers==4.57.6`, `prefix_token_id=1`, `max_length=1000`, `spanislm_bpb_heldout` v1.2, semilla `101`, `padding_factor=1,0000` (`F.grouped_mm` BF16 compilado):

| Variante | Tokens | Horas 4090 | Tok/s | VRAM máx. | `ck_010` | `ck_025` | `ck_050` | `ck_075` | **`ck_100`** | ES | CA | GL | EU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morfmore-wide768` | 500 M | 1,90 h | 73.273 | 9,82 GiB | 1,268810 | 1,149011 | 1,090082 | 1,064462 | 1,028546 | 0,926937 | 1,026992 | 1,080814 | 1,181051 |
| `morfmore-simrouter` | 500 M | 2,57 h | 54.022 | 10,18 GiB | 1,263051 | 1,144506 | 1,088070 | 1,063541 | 1,026236 | 0,924267 | 1,021451 | 1,077857 | 1,183341 |
| `morfmore-v1` | 500 M | 2,33 h | 59.590 | 9,88 GiB | 1,264291 | 1,143163 | 1,085380 | 1,060527 | 1,024375 | 0,922962 | 1,020150 | 1,077061 | 1,178742 |
| `morfmore-v2-500` | 500 M | 2,46 h | 56.471 | 10,96 GiB | 1,239308 | 1,129628 | 1,070269 | 1,033601 | **1,002721** | 0,911421 | 0,994818 | 1,053784 | 1,142163 |
| `morfmore-v2-900` | 900 M | 4,33 h | 57.796 | 10,61 GiB | 1,193118 | 1,090030 | 1,039365 | 1,004282 | **0,980911** | 0,893286 | 0,971844 | 1,031555 | 1,114584 |
| **`morfmore-v2-1000`** | **1.000 M** | **4,87 h** | **56.994** | **9,72 GiB** | 1,177415 | 1,086970 | 1,040153 | 1,004344 | **0,978738** | **0,891766** | **0,969148** | **1,029135** | **1,111875** |

### Hallazgos de ablación

- **Wave 1 (500 M, pérdida uniforme):** `morfmore-v1` (`ReLU² + U-Net + MoS-Morph`, `1,024375`) superó en **−0,004171 BPB** a `wide768` sin `MoS-Morph` (`1,028546`) y en **−0,001861 BPB** a `simrouter` (`xIELU + DepthAttnRes + SimRouter`, `1,026236`), además de entrenar más rápido.
- **Wave 2 (500 M → 1.000 M):** el paso de grupos de 6 capas a grupos de 2 capas con `depth_input`, embeddings desacoplados con `wd=0` en tablas léxicas, `CopyAbstain` verificado de 7 ramas, atención por bloques `bs=256`, enfriamiento WSD al 40–45 %, pérdida auxiliar Switch `0,005` + `gamma=0,004` y ponderación acotada `ESS >= 0,88` redujo el BPB a 500 M en **−0,021654 BPB** (`1,024375 -> 1,002721`) y llevó `morfmore-v2-1000` hasta **`0,978738 BPB`** en una sola RTX 4090.

## Uso desde la raíz

Requiere el [entorno del proyecto](../AGENTS.md) (`transformers>=4.57,<5`, `lm_eval[hf]==0.4.13`, PyTorch con BF16 y `F.grouped_mm` para entrenamiento CUDA).

```bash
python -m morfmore.budget
python -m unittest tests/test_morfmore.py -v
python -m morfmore.train --smoke --preset morfmore-v2-1000 --out resultados/prueba-v2
python -m morfmore.train --preset morfmore-v2-1000 --out resultados/morfmore/v2-1000-s101
python -m morfmore.eval_run --run resultados/morfmore/v2-1000-s101 --out resultados/morfmore/eval-v2-1000-s101 --draft morfmore-v2-1000
```

Opciones útiles en `morfmore.train`: `--weighting {preset,uniform,ess}`, `--no-mos`, `--micro N`, `--stop STEP`, `--save-bf16`, `--resume-every N`, `--no-compile`, `--data-dir DIR`, `--cache-dir DIR`.

## Cómputo

[La auditoría](budget.py) contabiliza los parámetros almacenados una sola vez (incluyendo sesgos de enrutamiento) y calcula:

- **`flops_6nd_active` (conservador):** conserva íntegras todas las tablas de embeddings, morfología y `TN-gram` dentro de `N_act`, sustituyendo los grupos MoRE almacenados por `L × K` aplicaciones de expertos activos.
- **`F_operating_total`:** suma proyecciones lineales, expertos activos con relleno real, composición morfológica por microlote, atención por bloques (`14 × L × d × 655.360 × filas` incluyendo recomputación QK y triángulos diagonales), ambos punteros sin descuento triangular, Newton–Schulz sobre todas las matrices de todos los expertos (`NS3` expertos / `NS5` tronco en v2; `NS5` global en v1), AdamW, EMA, recorte y reservas escalares explícitas.

## Licencia y créditos

[Apache-2.0](../LICENSE). Se conservan las atribuciones a [Pícaro de ArthurOstapenko](https://github.com/ArthurOstapenko/parametro-golfo/tree/b42cb26496d2ceb914bff5284b5f1b9d731e8392/experimentos/picaro), Cauce Léxico (`@EduardGilM`), NorMuon V4/V5 (`@maarcoscuesta18`), Brétema (`@rubenfb23`), la selección sin pérdida auxiliar de GLM4-MoE, la reutilización de expertos entre capas (MoRE), la memoria tensorizada (TN-gram) y SimRouter (Omi et al., 2025). Los datos y el tokenizador conservan [sus atribuciones originales](../README.md#licencia-y-contribuciones).
