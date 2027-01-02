# R8

R7 adaptado a la regla del 30-12-2026 (como máximo las 500.000 primeras filas distintas), con las piezas que ganaron
en las ablaciones al 3 % del presupuesto.

| Fichero | Qué es |
|---|---|
| `modeling_r8.py` | Modelo (entrenamiento y transformers con `trust_remote_code=True`, mismo código) |
| `train_r8.py` | Entrenamiento, épocas sobre las filas distintas, presupuesto y cortes |
| `comprobar_r8.py` | Causalidad, aislamiento entre documentos, suma 1, entrenamiento = transformers, MoE rápido = bucle |

## Datos

`train_r8.py` carga solo las 500.000 primeras filas (shard 0) y las recorre en orden: las 500.000, y después vuelve a la
fila 0. Con `--filas 750000` lee 749.952 filas (7.812 pasos de 96), de las que **249.952 son repetidas** (1,4999
épocas). El programa se niega a arrancar con más de 500.000 filas distintas y deja las cifras en `receta.json`
(`datos`). La validación interna usa las últimas 1.000 filas del shard 3 (fuera del prefijo de minigolfo): solo se
miden, nunca se entrena ni se ajusta nada con ellas, y los cortes se guardan en pasos fijos.

## Receta

| | R8 |
|---|---|
| Tronco | 14 capas × 320, atención Q=256 / KV=128 (cabezas de 64, GQA 4/2), RoPE, QK-norm, XSA, puerta por cabeza, máscara por documento, Scalable-Softmax centrado |
| FFN | MoE: 1 compartido de 448 + 16 expertos top-2 de 2.560 (ancho automático hasta 2,97e17), xIELU, enrutador sigmoide |
| Balanceo | sesgo sin pérdida (gamma 0,005, se fija al 90 %) + pérdida Switch 0,005 |
| Memoria léxica | 8 tablas hash de ~262 k filas primas × 48: las 6 de R7 más sufijo de 3 caracteres (con el del token anterior) y prefijo de palabra + posición en la palabra; ids canónicos sobre el texto UTF-8; signo ±1; entrada con puerta y PLE 32; `lex_dropout` 0,1 (cada tabla se apaga por token al entrenar) |
| Salida | softmax + copia (64) + n-grama con pesos aprendidos y una rama extra de orden ≥ 3; las puertas ven la confianza de cada rama |
| Optimización | Muon lr 0,015 (NS5 tronco, NS3 expertos) + AdamW, lote 96, 7.812 pasos, bajada 1-sqrt en el 40 % final hasta 0,01, EMA 0,0025 |
| Datos | 500.000 primeras filas en orden, 1,5 vueltas (749.952 leídas, 249.952 repetidas), contexto 1.000 |
| Parámetros | 59,1 M activos / 490,3 M totales |
| FLOPs | 2,66e17 por 6·N_activos·D, **2,966e17 contados** |

Las opciones `--ademamix`, `--normuon`, `--router-lengua` y `--latente` existen en el código pero no se usaron en el
envío (perdieron o no se pudieron validar en las ablaciones).

## Comprobaciones (`comprobar_r8.py`, todas pasan)

Densa, MoE, MoE + memoria léxica, todo junto y la configuración del envío: las probabilidades suman 1, la pérdida de
entrenamiento coincide con las log-probabilidades de transformers, cambiar un token no altera posiciones anteriores y
cambiar un documento no altera los siguientes. El MoE con `grouped_mm` da lo mismo que un bucle por experto. La
memoria léxica, con las tablas de afijos, no cruza el `<eos>`.
