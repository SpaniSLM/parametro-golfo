# R7

Mezcla de expertos estrecha sobre el prefijo largo del dataset, con las piezas que ganaron en las ablaciones de R6.

| Fichero | Qué es |
|---|---|
| `modeling_r7.py` | Modelo (entrenamiento y transformers con `trust_remote_code=True`, mismo código) |
| `train_r7.py` | Entrenamiento, presupuesto y cortes |
| `comprobar_r7.py` | Causalidad, aislamiento entre documentos, suma 1, entrenamiento = transformers, MoE rápido = bucle |
| `../hacer_cuaderno_r7.py` | Genera `../colab_r7.ipynb` con el código incrustado |

## Por qué

El leaderboard del 30-12-2026 lo encabezan MoE de 20–50 M parámetros activos entrenados con 1–2 B tokens (#131 machado
0,9393, #124 engram 0,9430, #111 picaro-v2 0,9665). Con 3e17 FLOPs, un denso de 98 M con 500 M tokens (R5) ve ~5 tokens
por parámetro. El README oficial limita el cómputo y dice que cada ejecución consume el prefijo que corresponda a su
presupuesto (issue #17 abierto). Informe completo: `reports/Ventajas para MiniGolfo.md`.

## Receta

| | R7 |
|---|---|
| Tronco | 14 capas × 320, atención Q=256 / KV=128 (cabezas de 64, GQA 4/2), RoPE, QK-norm, XSA, puerta por cabeza, máscara por documento |
| FFN | MoE: 1 compartido de 448 + 32 expertos top-2 de 416 (ancho automático hasta 2,99e17), xIELU, enrutador sigmoide |
| Balanceo | sesgo sin pérdida (gamma 0,005, se fija al 90 %) + pérdida Switch 0,005 |
| Memoria léxica | 6 tablas hash de ~262 k filas primas × 48 (bigrama crudo y canónico, trigrama canónico, 4-grama canónico, bigrama con salto, trigrama crudo), signo ±1, suma, entrada con puerta y PLE 32 en cada capa |
| R6 | pieza 1 (rama n-grama), pieza 6 (conv k=4, value residual, U-Net, lag2), pieza 7 (xIELU, z-loss 1e-4, calibración) |
| modded-nanogpt | 2 tablas de value embeddings (primeras y últimas capas), backout desde la capa 9 |
| Salida | softmax + copia (64) + n-grama, mezcla con puertas |
| Optimización | Muon lr 0,015 (NS5 tronco, NS3 expertos) + AdamW, lote 96, 19.791 pasos, bajada 1-sqrt en el 40 % final hasta 0,01, EMA 0,0025 |
| Datos | 1.900.000 primeras filas (shards 0–3), una vez y en orden, contexto 1.000 |
| Parámetros | 20,7 M activos / 217 M totales (85 M en tablas) |
| FLOPs | 2,36e17 por 6·N_activos·D, **2,93e17 contados** (atención 4,2e16, Newton-Schulz 1,4e16) |

## Comprobaciones (`comprobar_r7.py`, todas pasan)

Densa, MoE, MoE + memoria léxica y todo junto: las probabilidades suman 1 (±5e-7), la pérdida de entrenamiento coincide
con las log-probabilidades de transformers (≤3e-6), cambiar un token no altera posiciones anteriores y cambiar un
documento no altera los siguientes. El MoE con `grouped_mm` da lo mismo que un bucle por experto (salida, gradientes y
carga). La memoria léxica no cruza el `<eos>`.

## Velocidad

RTX 4060 (8 GB): ~48.000 tok/s con `--micro 8` y 6,6 GB (R6 iba a ~25.000). Receta completa: ~11 h en la 4060, ~5 h
estimadas en la L4.

## Ablación al 3 % del presupuesto (`--frac 0.03 --micro 8 --val-filas 1000`)

Mismo cómputo (~9e15 FLOPs) y misma validación que las ablaciones de R6 (`resultados/ablaciones_r6.md`):

| Corte | Control (R5) | R6 1+6+7 | R6 1+6+7 + PLE | R7 |
|---|---:|---:|---:|---:|
| ck_010 | 2,1077 | 2,0572 | 2,0477 | 2,0777 |
| ck_025 | 1,8358 | 1,7893 | 1,7816 | 1,7399 |
| ck_050 | 1,6561 | 1,6173 | 1,6126 | 1,5382 |
| ck_075 | 1,5405 | 1,5100 | 1,5076 | 1,4447 |
| ck_100 | 1,4714 | 1,4501 | 1,4485 | **1,3818** (−89,6 mBPB frente al control, −68,3 frente a 1+6+7) |

Examen oficial (`evaluar_ejecucion.py --model-args-extra trust_remote_code=True`) sobre los cinco cortes de la prueba:
pasa sin errores; `ck_100` da **1,3699** ponderado (ES 1,2327 · CA 1,3796 · GL 1,4406 · EU 1,5641) con 57 M tokens.

## Colab

`../colab_r7.ipynb` (generado con `python golfo/hacer_cuaderno_r7.py golfo`). L4: ~6,5–7 h y ~20 unidades estimadas;
H100: ~2–2,5 h (sube `MICRO` a 32–48). La sección 4 mide la velocidad real antes de lanzar.

## Pendiente

- Ablaciones sobre la base MoE: tablas léxicas más grandes, softcap (`--softcap 23`), número de expertos y top-k,
  NorMuon con lr ajustado, mezcla de ramas en log-odds, máscara de tokens no canónicos.
- Varias semillas antes de enviar.

## Créditos

Reimplementado, no copiado. R6 y lo que acredita (Cauce, Tramontana/Pícaro, Brétema, Lexical SplineKAN, N-gram PLE; todos
Apache-2.0). MoE con balanceo dual: DeepSeek-V3 y Switch Transformer, como Cauce-MoE (#108), Pícaro-v2 (#111) y machado
(#131). Tablas hash de tamaño primo y suma de n-gramas: Over-Encoding (Huang et al., 2025). Value embeddings y backout:
modded-nanogpt (MIT).
