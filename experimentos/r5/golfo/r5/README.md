# R5

Receta pensada para un envío válido al leaderboard de minigolfo. Usa las **500.000 primeras filas, una vez y en orden**, con contexto 1.000.

## Qué es

Es un Transformer de 98 M de parámetros (12 capas, ancho 768, 12 cabezas de 64, MLP ReLU² de 2.176) que se entrena y se evalúa con el mismo `modeling_r5.py`.

| Pieza | Qué hace | De dónde sale |
|---|---|---|
| Copia causal | Un puntero de 64 dimensiones reparte probabilidad sobre los tokens ya leídos del documento. Una puerta lo mezcla con la softmax. Pérdida: NLL exacta de la mezcla. | Cauce #37, Pointer Sentinel |
| Memoria de pares | Tabla hash de 65.536×64 indexada por (token anterior, token actual), con proyección y puerta | Cauce Léxico #48, BigramHash de parameter-golf |
| Smear | Cada canal mezcla el embedding del token anterior. Se corta en `<eos>`. | Cauce Libre #44, SmearGate |
| Atención | QK-norm, ganancia de q por cabeza, XSA y puerta sigmoide por cabeza | #44, Gated Attention, XSA |
| Máscara por documento | El tronco no atiende a documentos anteriores, igual que en el examen | **Nuestra** (R4) |
| Optimizador | Muon agrupado (lr 0,010, momento 0,85→0,95) y AdamW para embeddings, cabeza y escalas | #48, modded-nanogpt |
| Plan | Lote de 25 filas y 20.000 pasos. Calentamiento corto y bajada lineal en el 45 % final hasta el 3 %. | #48 |
| EMA | Media móvil de los pesos, `max(1/paso, 0,005)`. Es lo que se guarda en cada corte. | #48, parameter-golf |

## Presupuesto

| Cuenta | FLOPs |
|---|---:|
| 6·N·D (todos los parámetros, 500 M tokens) | 2,940 × 10¹⁷ |
| Contando operaciones: proyecciones 2,436e17 + atención y copia 2,787e16 + Muon 2,537e16 + EMA e índices | 2,969 × 10¹⁷ |

Las tablas de entrada (embeddings y pares) se indexan. La matriz de salida sí se multiplica. `train_r5.py` se niega a arrancar si alguna de las dos cuentas pasa de 3 × 10¹⁷.

## Uso

```bash
python golfo/r5/train_r5.py --nombre r5_s101                       # receta completa
python golfo/r5/train_r5.py --nombre prueba --frac 0.01 --micro 5  # prueba (plan comprimido)
python golfo/r5/train_r5.py --nombre r5_s101 --reanudar             # seguir desde el último corte
```

Para hacer ablaciones: `--tau 0.5` (pesos por lengua, no incluidos en la receta), `--sin-doc-mask`, `--puntero 0` (sin copia), `--pares 0`, `--sin-xsa`, `--sin-puerta` y `--ema 0`.

Evaluación oficial:

```bash
cd repo-oficial
python evals/bpb_heldout/tools/evaluar_ejecucion.py ../resultados/r5_s101 --salida ../resultados/eval-r5_s101 \
  --model-args-extra trust_remote_code=True
```

## Comprobado

- La carga con `AutoModelForCausalLM` y `trust_remote_code=True` da las mismas log-probabilidades que la pérdida de entrenamiento. Las diferencias son de 1e-6, y la máscara de flex_attention y la booleana coinciden.
- `evaluar_ejecucion.py` evalúa el checkpoint de una prueba de 40 pasos sin errores.

## Ablaciones (600 pasos, 15 M de tokens, 4060)

| Variante | BPB interno | Δ |
|---|---:|---:|
| R5 con τ 0,5 (como se probó) | 1,4729 | — |
| sin τ (receta final) | 1,4710 | −0,002, ruido: se quita τ |
| sin máscara por documento | 1,4881 | +0,015 |
| sin copia | 1,5868 | +0,114 |
