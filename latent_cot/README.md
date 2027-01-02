# LatentCoTGPT v3 — Razonamiento Continuo en Espacio Latente en Pretraining (Minigolfo)

Arquitectura experimental de **razonamiento continuo en espacio latente durante el pretraining** sobre el benchmark de Minigolfo de `parametro-golfo` (`500 M` tokens exactos, semilla `101`, tokenizador oficial `spanislm-16k-baseline`, examen BPB v1.2, presupuesto estricto $\le 3 \times 10^{17}$ FLOPs).

En lugar de colapsar cada estado oculto al espacio discreto de tokens antes de reutilizarlo —o de forzar un número fijo de vueltas verticales en todos los tokens—, **`LatentCoTGPT v3`** combina:

1. **Reinyección continua pre-colapso ($\mathbb{R}^d$)** a través de un núcleo recurrente compartido (`2 Prelude + 4 Shared Core + 2 Dense Coda`).
2. **Apertura y cierre adaptativos por token sin tokens `<think>`** ($K \in \{0, 1, 2\}$ pasos latentes por posición), entrenados causalmente contra la ganancia marginal real $\Delta \mathcal{L}_t$ medida con sondas desacopladas de la Coda.
3. **Scratchpad horizontal creciente en la KV cache:** cada pensamiento latente escribe sus propias claves y valores causales (`[KV_base || KV_lat1 || KV_lat2]`), permitiendo comunicación continua entre posiciones sin pasar por el cuello de botella discreto del vocabulario.

---

## 1. En qué se diferencia de otras arquitecturas recurrentes y del repositorio

A primera vista comparte la macro-topología **Prelude → Core recurrente → Coda** popularizada por los *Looped Transformers* (Huginn / Recurrent Depth), pero se distingue en ejes arquitectónicos clave frente a **Dory 2.0 (#54)**, **DoryNeon (#59/#60)**, **Inkling 2 Mini** y los modelos densos/MoE del repositorio:

| Dimensión | **Baseline GPT-98M** | **Dory 2.0 (#54) / DoryNeon (#59/#60)** | **Inkling 2 Mini** *(Thinking Machines Lab)* | **`LatentCoTGPT v3` (este trabajo)** |
| :--- | :--- | :--- | :--- | :--- |
| **Familia de bloque** | Transformer denso (`12L`) | Híbrido **GatedDeltaProduct (SSM/lineal) + Attention + MLP** (+ MoE y AttnRes en DoryNeon) | **MoE** (`~26,4B` tot / `~3,4B` act) + **Block AttnRes** + *cross-loop message passing* | Transformer denso puro (`2 + 4 + 2`, GQA `12/6`, SwiGLU, RMSNorm, QK-Norm; sin MoE, sin SSM, sin AttnRes) |
| **Quién decide cuántas vueltas dar** | Fijo (`0` vueltas) | **Uniforme por secuencia** (`num_loops = K ∈ {1..4}` externo; todos los tokens ejecutan el mismo `K`) | **Fijo:** `K = 3` para el **100 %** de los tokens (`6 + 3×12 + 6 = 48` capas lógicas) | **Adaptativo por token (sin `<think>`):** router causal entrenado contra $\Delta\mathcal{L}_t$ decide `K ∈ {0, 1, 2}` en cada posición |
| **Eje del bucle y KV cache** | Sin bucle | **Vertical *in-place*:** cada vuelta recalcula Q/K/V solo sobre el estado de esa vuelta (sin acumular KV de vueltas anteriores) | **Vertical** con mensajes entre vueltas (en contexto largo comparte KV entre vueltas, ej. `last_loop`) | **Horizontal + vertical (scratchpad KV creciente):** cada paso latente añade `[K_lat, V_lat]` causales visibles para pensamientos posteriores |
| **Prevención de colapso del bucle** | N/A | `exit_gate` inicializado a `0` (`prior=0` para vueltas `≥2`); en DoryNeon las vueltas 2–4 colapsaron a `~0,35 %` | *Cross-loop gating* y `K=3` siempre activo | Sin puerta externa inicializada a cero; continuación residual directa + Coda densa + sondas desacopladas + controlador causal de cuantiles |
| **Parámetros únicos** | `97,64 M` | `118,85 M` (DoryNeon) | `~26,4 B` | **`57,44 M`** (`-41,2 %` frente al baseline) |

---

## 2. Arquitectura y entrenamiento (`LatentCoTGPT v3`)

Implementación autocontenida en [`modeling_latent_gpt.py`](modeling_latent_gpt.py), [`configuration_latent_gpt.py`](configuration_latent_gpt.py), [`train.py`](train.py) y [`audit.py`](audit.py):

- **Topología `2 + 4 + 2` (`d=768`, `12` cabezas Q / `6` KV GQA, SwiGLU `1664`, RoPE, RMSNorm, QK-Norm, embeddings compartidos):**
  - **Prelude (`2` capas):** extrae rasgos léxicos y sintácticos una vez por token.
  - **Shared Core (`4` capas):** se ejecuta primero en el paso base (`Pass 0`, profundidad efectiva `8L` con Prelude+Coda) y se reutiliza de forma adaptativa en el paso latente `k=1` (`12L` efectivas) y `k=2` (`16L` efectivas), añadiendo un embedding de paso `thought_emb[k]` (sin *reset* de escala ni puerta multiplicativa a cero).
  - **Dense Coda (`2` capas):** decodifica el estado final hacia el espacio de logits tras finalizar todos los pasos latentes de cada token.
- **Scratchpad horizontal causal:** el paso base `Pass 0` escribe `K_0, V_0` en las capas del Core. Los tokens admitidos al paso `k=1` atienden causalmente a `[K_0 || K_1]` (hasta su propia posición `t`), y los admitidos a `k=2` atienden a `[K_0 || K_1 || K_2]` (`latent_attn_mode="causal_all"`, `rope_thought_offset=0`). Así un pensamiento en la posición `t` puede leer tanto tokens pasados como pensamientos latentes previos de la secuencia.
- **Apertura y cierre aprendidos sin `<think>` y sin fugas causales:**
  - En cada paso `k`, un router lineal sin sesgo (`router_init_std=0.01`) puntúa en FP32 el estado normalizado **desacoplado** (`detach()`): $r_t^{(k)} = w_k^\top \mathrm{RMSNorm}(\mathrm{sg}(h_t^{(k-1)}))$.
  - Decisión causal estricta: $A_t^{(k)} = A_t^{(k-1)} \cdot \mathbf{1}[r_t^{(k)} > \tau_k]$ con tope cronológico por fila (`max_slots_per_row=[608, 160]`) para garantizar un techo duro de FLOPs.
  - Los umbrales $\tau_k$ permanecen congelados durante todo el paso del optimizador y se actualizan *después* del paso mediante EMA de cuantiles causales (`tau_ema_decay=0.5`, tasas objetivo `[0.56, 0.15]`, exploración decaimiento `1.0 → 0.15 → 0.10 → 0.0`).
  - **Supervisión de ganancia real sin contaminar el backbone:** sobre `2` filas por lote (`probe_rows=2`), se evalúa la Coda + `lm_head` en `torch.no_grad()` antes y después de cada paso ejecutado para obtener $\Delta_t^{(k)} = \mathcal{L}_t^{(k-1)} - \mathcal{L}_t^{(k)}$ y entrenar `router_proj` con pérdida Huber en un optimizador AdamW separado. El gradiente del router nunca toca el backbone.
  - **Dropout de `K=0` (`k0_dropout_prob=0.08`):** en el 8 % de los pasos de entrenamiento se desactivan los pasos latentes para mantener calibrado el camino `K=0` y poder medir ganancias reales frente a `K=0` en inferencia.
- **Optimizador:** `NorMuon` (ortogonalización polar Newton-Schulz de 5 iteraciones + *Cautious Weight Decay* `0.05`, `lr=0.012`) en matrices 2D del backbone, `AdamW` en embeddings/normas (`lr=0.006`) y `AdamW` separado para routers (`lr=0.003`), con *schedule* WSD (enfriamiento lineal el último 35 % hasta `1,5 %`), lote `32` (`15.625` pasos = `500.000.000` tokens exactos).

---

## 3. Evolución diagnóstica (v1 → v2 → v3)

Antes del entrenamiento completo de 500 M tokens se realizaron tres ciclos diagnósticos controlados (sin tocar jamás el examen oficial BPB):

1. **v1 (puerta continua + EMA lento + pérdida auxiliar sin `detach`):** falló por tres motivos aislados: la puerta continua colapsó a `0,0025`, el umbral EMA `tau` derivó a `-22,69`, y el gradiente auxiliar no desacoplado degradó la *loss* (`+0,7 nats`). También detectamos y corregimos una mutación *in-place* de `tau` durante el forward de entrenamiento.
2. **v2 (ReZero inicializado a cero + *reset* `0,02` + router `std=1,0` sin Coda):** arregló la causalidad y la estabilidad del controlador, pero la puerta ReZero inicializada a cero (el mismo fenómeno observado en DoryNeon) ahogó el gradiente de la rama latente al `0,4 %` y dejó la ganancia en `+0,00007 nats` (`tail_256 = 5,31–5,33`).
3. **v3 (continuación residual directa + `2+4+2` con Coda densa + router `std=0,01` + sondas desacopladas + NorMuon):** desbloqueó aprendizaje real del canal latente, del *scratchpad* horizontal y del router de apertura/cierre.

---

## 4. Resultados experimentales

### 4.1 Prueba sintética en CPU (inducción con *offset* variable)

En una tarea sintética de inducción con *offset* variable (`latent_cot/bench_synthetic.py`), donde 1 capa estándar no basta para resolver el salto multi-paso:

- Precisión con pasos latentes desactivados (`K=0`): **`70,0 %`**
- Precisión con pasos latentes activos (`K=1..2`): **`99,1 %`** (`+0,890 nats` de ganancia real; `+0,014 nats` atribuibles a KV latente)
- Tasa de apertura del router: **`93 %`** en tokens de inducción frente a **`22 %`** en tokens fáciles.

### 4.2 Piloto controlado iso-FLOP en H200 (`57,6 M` tokens, `1.800` pasos, FP32 `highest`)

Comparación en 512 filas no vistas del final del parquet (sin tocar el examen oficial), bajo mismo optimizador `NorMuon` y mismo orden de datos:

| Variante / Intervención (FP32 `highest`) | Params únicos | Params ejec. | Pasos lat. | NLL `tail_512` ↓ | Δ vs `normal` |
|---|---:|---:|---:|---:|---:|
| `v3_dense_12L_muon` (control denso moderno) | `79,84 M` | `79,84 M` | `0,000` | `3,51849` | `−0,04139` |
| **`v3_adaptive_gain` (`normal`)** | **`57,44 M`** | **`75,29 M`** | **`0,689`** | **`3,55988`** | **—** |
| `v3_adaptive_gain` (`k1_only`) | `57,44 M` | — | `0,587` | `3,55969` | `−0,00019` |
| `v3_adaptive_gain` (`k0_disabled`) | `57,44 M` | — | `0,000` | `3,56468` | `+0,00480` |
| `v3_adaptive_gain` (`matched_random_on_same_weights`) | `57,44 M` | — | `0,682` | `3,56134` | `+0,00146` |
| `v3_adaptive_gain` (`frozen_init_router_same_weights`) | `57,44 M` | — | `0,657` | `3,56173` | `+0,00185` |
| `v3_adaptive_gain` (`no_cross_pos_kv_same_masks`) | `57,44 M` | — | `0,689` | `3,57741` | **`+0,01753`** |

### 4.3 Minigolfo oficial (`500 M` tokens, semilla `101`, `lm_eval==0.4.13`, `prefix_token_id=1`)

Receta `v3_adaptive_gain_full` (`15.625` pasos, lote `32`, `0,423` horas de `NVIDIA H200`, `328.564` tok/s, `20,05 GB` VRAM):

| Corte | Tokens | ES ↓ | CA ↓ | GL ↓ | EU ↓ | **BPB ponderado ↓** | Baseline GPT-98M |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ck_010` | `50 M` | `1,2600` | `1,4319` | `1,4880` | `1,6570` | **`1,4194`** | `1,8543` |
| `ck_025` | `125 M` | `1,1815` | `1,3382` | `1,3993` | `1,5553` | **`1,3312`** | `1,4128` |
| `ck_050` | `250 M` | `1,1485` | `1,2957` | `1,3590` | `1,5119` | **`1,2927`** | `1,2650` |
| `ck_075` | `375 M` | `1,1001` | `1,2427` | `1,3025` | `1,4420` | **`1,2375`** | `1,1976` |
| **`ck_100`** | **`500 M`** | **`1,0003`** | **`1,1158`** | **`1,1742`** | **`1,2907`** | **`1,1162`** | **`1,1688` (`−0,0526`)** |

Evaluación zero-shot adicional (`ck_100`, `lm_eval`): `copa_es = 0,536 ± 0,022`, `copa_ca = 0,558 ± 0,022`, `xcopa_eu = 0,492 ± 0,022`.

### 4.4 Diagnósticos mecanicistas FP32 (`ck_100`, 600 documentos del examen v1.2)

Ejecutado con `latent_cot/diagnose.py` en FP32 estricto (`torch.set_float32_matmul_precision("highest")`):

| Intervención sobre `ck_100` | Pasos/tok | ES ↓ | CA ↓ | GL ↓ | EU ↓ | **BPB ponderado ↓** | Δ vs `normal` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`normal` (router de ganancia aprendido)** | **`0,7140`** | **`1,00026`** | **`1,11581`** | **`1,17420`** | **`1,29068`** | **`1,11624`** | **—** |
| `k0_disabled` (pensamientos apagados) | `0,0000` | `1,00147` | `1,11706` | `1,17611` | `1,29237` | `1,11770` | `+0,00146` |
| `k1_only` (solo paso 1, sin paso 2) | `0,5695` | `1,00025` | `1,11580` | `1,17420` | `1,29068` | `1,11624` | `0,00000` |
| `matched_random_same_weights` (mismo cómputo) | `0,7137` | `1,00072` | `1,11628` | `1,17488` | `1,29133` | `1,11679` | `+0,00055` |
| **`no_cross_pos_kv_same_masks` (corta KV horizontal)** | **`0,7140`** | **`1,00818`** | **`1,12573`** | **`1,18320`** | **`1,29947`** | **`1,12495`** | **`+0,00871`** |
| `ttc_tau_p04_uncapped` (`τ + 0,4σ`) | `0,4913` | `1,00031` | `1,11605` | `1,17426` | `1,29082` | `1,11635` | `+0,00011` |
| `ttc_tau_m02_uncapped` (`τ − 0,2σ`) | `0,9029` | `1,00014` | `1,11571` | `1,17392` | `1,29048` | `1,11608` | `−0,00016` |
| `ttc_tau_m04_uncapped` (`τ − 0,4σ`) | `1,0479` | `1,00013` | `1,11568` | `1,17387` | `1,29042` | **`1,11605`** | **`−0,00019`** |
| `ttc_force_all` (`K=2` forzado en 100 % tokens) | `2,0000` | `1,00016` | `1,11570` | `1,17399` | `1,29037` | `1,11608` | `−0,00016` |

- **Asignación emergente por lengua:** sin ninguna señal de idioma en el router, el modelo asigna más cómputo latente a lenguas morfológicamente más complejas: **ES `0,696`** < **CA `0,704`** < **GL `0,711`** < **EU `0,742`** pasos/token.
- **Perfil por profundidad (~50k tokens):** los tokens con `K=0` tienen entropía media en `Pass 0` de **`2,05 nats`** (subpalabras deterministas), frente a **`2,89 nats`** en `K=1` (`+0,00693 nats` de ganancia media) y **`3,04 nats`** en `K=2` (`+0,00357 nats` de ganancia media vs `K=0`).

---

## 5. Contabilidad conservadora de FLOPs (`latent_cot/audit.py`)

- **Parámetros únicos entrenables:** `57.438.976` (`57.438.988` elementos totales en `model.safetensors` al incluir `12` buffers escalares del controlador EMA).
- **Parámetros ejecutados observados por token:** `75.016.388,3` (contando todos los slots con *padding*, los routers sobre todos los tokens y el equivalente de las sondas desacopladas de Coda).
- **FLOPs `6ND` observados:** `2,250 × 10¹⁷` (`0,7684×` baseline GPT-98M).
- **FLOPs exactos conservadores totales:** **`286.492.516.405.765.376` (`2,865 × 10¹⁷`, 95,5 % del límite `3,000 × 10¹⁷`)**, sumando `3×` matrices y operaciones elementwise, `3,5×` atención base y atención rectangular latente (incluyendo recálculo en backward de Flash/SDPA), sondas forward-only de Coda + `lm_head`, y las 5 iteraciones Newton-Schulz de NorMuon + AdamW.

---

## 6. Lectura científica honesta y visión a futuro: del canal latente al razonamiento latente real

Conviene separar claramente **lo que este experimento ya demuestra** de **lo que todavía no hace**:

### Lo que NO es todavía
- **No es razonamiento deductivo multi-paso en prosa web:** en Minigolfo (`500 M` tokens de FineWeb-2 + FineWiki), la mayor parte de la mejora frente a GPT-98M (`1,1688 → 1,1162 BPB`) proviene del *stack* moderno (`NorMuon + SwiGLU + GQA + QK-Norm`). En el piloto a `57,6 M` tokens, el control denso `v3_dense_12L_muon` (`79,8 M` únicos) superó al modelo latente (`57,4 M` únicos) en `0,041 nats`, y en el examen final `K=2` aportó prácticamente `0` BPB marginal sobre `K=1`.
- **Por qué ocurre esto:** el 80–90 % del texto web general premia **capacidad de memoria léxica y factual** (pesos únicos en las FFN), no iteración algorítmica profunda.

### Lo que SÍ demuestra y por qué importa a futuro
- **Construye el canal latente nativo durante el pretraining:** en lugar de intentar forzar razonamiento continuo *solo* en post-training (donde un Transformer estándar tiene que inventar desde cero un protocolo interno $\mathbb{R}^d \to \text{capa } 0$ para el que nunca fue preentrenado), `LatentCoTGPT v3` demuestra que en pretraining ya se puede forjar:
  1. Un **scratchpad horizontal continuo** funcional que la atención aprende a leer y escribir entre posiciones (`+0,00871 BPB` al cortarlo con idénticas máscaras de cómputo).
  2. Una **interfaz causal de apertura y cierre de 1 bit** sin tokens `<think>` que no colapsa, supera al azar a igual cómputo, se adapta a la dificultad lingüística y escala monotónicamente en inferencia ajustando `τ`.
- **Cómo puede evolucionar a razonamiento latente verdadero:**
  1. **Mid-training en datos algorítmicamente densos (código, matemáticas, seguimiento de estado):** donde una profundidad fija choca con un muro computacional (como ya se observa en la prueba sintética de inducción, donde el mismo mecanismo pasa de `70,0 %` a `99,1 %`).
  2. **Post-training con RL sobre verificadores (GRPO / REINFORCE):** optimizar directamente vectores continuos en $\mathbb{R}^d$ con RL tiene varianza altísima, pero optimizar la **política binaria de apertura/cierre de 1 bit** (junto con ajuste fino de pesos para recompensas verificables y presupuestos mayores `K = 2, 4, 8…`) tiene varianza muy baja y premia cadenas latentes largas solo cuando resuelven el problema.
  3. **Combinación con MoE / mayor memoria única:** combinar una base con suficiente capacidad paramétrica única (MoE o *prelude/coda* más anchos) con este *core* horizontal adaptativo elimina la penalización de memoria léxica frente a modelos densos de igual FLOPs.

---

## 7. Reproducción y comprobaciones

```bash
# 1. Verificar tokenizador y examen oficial
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py

# 2. Suite de tests unitarios (causalidad train/eval, aislamiento de gradiente, NorMuon, HF round-trip, FLOPs)
python -m latent_cot.test_latent_gpt

# 3. Auditoría de FLOPs de todas las recetas
python -m latent_cot.audit

# 4. Entrenamiento completo Minigolfo (500 M tokens, semilla 101, 5 checkpoints)
python -m latent_cot.train --recipe v3_adaptive_gain_full --out resultados/latent_cot/s101

# 5. Evaluación oficial con lm-eval (repetir para ck_010 .. ck_100)
lm_eval --model hf \
  --model_args pretrained=resultados/latent_cot/s101/ck_100,prefix_token_id=1,trust_remote_code=True \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size auto --output_path resultados/latent_cot/eval_bpb/ck_100
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/latent_cot/eval_bpb/ck_100

# 6. Diagnósticos mecanicistas en FP32
python -m latent_cot.diagnose --checkpoint resultados/latent_cot/s101/ck_100 \
  --out resultados/latent_cot/diagnostics/diag_ck_100.json
```

## Atribuciones y licencias

- Datos, tokenizador `spanislm-16k-baseline` y examen `bpb_heldout` v1.2 de `cervanteslabs/parametro-golfo` bajo sus respectivas licencias ([README.md](../README.md#licencia-y-contribuciones)).
- Código propio bajo Apache-2.0 (`LICENSE`). Inspiración conceptual en *Chain of Continuous Thought* (COCONUT), *Recurrent Depth / Huginn* y *NorMuon* (ortogonalización Newton-Schulz).
