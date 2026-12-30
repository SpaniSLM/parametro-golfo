# Contador de FLOPs y presupuesto (`contar_flops.py`)

Herramienta para medir los FLOPs por token de arquitecturas PyTorch basadas en contracciones tensoriales estándar (Transformers densos, modelos con bloques repetidos / RLM, MoE disperso, GQA/MLA y capas convolucionales) y calcular el plan de entrenamiento y checkpoints dentro del presupuesto de Parámetro golfo.

## Cómo mide

Ejecuta un paso completo (`forward` + `backward`) con `torch.utils.flop_counter.FlopCounterMode` bajo `SDPBackend.MATH`, sin mutar los pesos, gradientes, modos `train`/`eval` ni ningún buffer interno (`BatchNorm`, `InstanceNorm`, `spectral_norm`, `Embedding(max_norm)`, etc.) del modelo recibido:

- **Determinista entre dispositivos:** produce exactamente los mismos FLOPs en `cpu`, `meta` y `cuda`, evitando la diferencia de recomputación (`2,5×` vs `2,0×`) entre FlashAttention y atención matemática.
- **Operadores cubiertos:** los operadores ATen registrados en `FlopCounterMode` (`mm`, `addmm`, `bmm`, `convolution` y `scaled_dot_product_attention`, interceptado también si se importó con alias). No hay descuentos por cuantización.
- **Captura arquitecturas no densas:**
  - **Bloques repetidos / RLM:** cuenta cada iteración del bucle tanto en forward como en backward.
  - **MoE:** ejecutado en `cpu`/`cuda` con `--batch-medicion >= 2`, cuenta el router y los expertos activados en el lote medido.
  - **Parámetros congelados y tensores desconectados:** descuenta los términos de backward que no se ejecutan (`requires_grad=False` o `detach()`).
- **Desglose explícito por token:**
  - `sin_atencion`: proyecciones lineales, MLP, convoluciones, bucles y expertos activos. En el baseline de 97,6 M da **585,11 M FLOPs/tok** (99,88 % de `6 × N = 585,83 M`), compatible con los presupuestos publicados de `3 × 10¹⁷` (minigolfo) y `1,2 × 10¹⁸` (golfo).
  - `atencion_bruta`: coste completo de SDPA bajo `SDPBackend.MATH` (sin descuento causal).
  - `atencion_causal`: sobre llamadas `F.scaled_dot_product_attention(..., is_causal=True)` cuadradas sin máscara externa, aplica la convención estándar `0,5` del triángulo causal (aproximación al triángulo exacto `(T + 1) / (2T)`, diferencia del 0,1 % a `T = 1.000`). En el baseline a `T = 1.000` son **55,30 M FLOPs/tok**.
  - `total_causal`: `sin_atencion + atencion_causal` (**640,40 M FLOPs/tok** en el baseline; `3,202 × 10¹⁷` en minigolfo y `1,281 × 10¹⁸` en golfo).

## Regla de presupuesto

El límite principal es el **presupuesto de FLOPs** (`3 × 10¹⁷` en minigolfo y `1,2 × 10¹⁸` en golfo), redondeado hacia abajo al último lote completo:

- **Por defecto (`pasos = pasos_por_flops`):** un modelo más pequeño que 100 M puede consumir más de 500.000 filas en minigolfo (usando los siguientes shards del corpus de 2 M) y volver a empezar en orden si agota los 2 M de filas. El informe indica `shards_necesarios` (de 1 a 4) y `epocas_corpus` sobre el corpus completo.
- **Modo acotado al prefijo (`--limitar-a-datos` / `limitar_a_datos=True`):** aplica además el tope de 500.000 filas en minigolfo / 2.000.000 en golfo sin repeticiones (como referencia fija de 1 shard en minigolfo).
- El contexto del plan debe coincidir con el contexto medido. Por defecto se exige `contexto = 1.000` (1 fila del dataset = 1.000 predicciones); para otro contexto hay que indicar explícitamente `--reempaquetar` (`permitir_reempaquetado=True`) si el entrenador reempaqueta las filas sin pérdida.
- Para cada uno de los cinco checkpoints (`ck_010`..`ck_100`) informa la fracción de la ejecución y la fracción del presupuesto máximo.

## Uso rápido

Desde la raíz del repositorio:

```bash
# Baseline oficial (minigolfo y golfo)
python tools/contar_flops.py --baseline --etapa minigolfo --dispositivo meta
python tools/contar_flops.py --baseline --etapa golfo --dispositivo meta

# Arquitectura propia (clase o función fábrica que devuelva un nn.Module)
python tools/contar_flops.py --modelo mi_arch/model.py:construir_modelo \
  --etapa minigolfo --batch-medicion 2 --json resultados/flops.json

# Incluir la atención causal en el criterio del presupuesto
python tools/contar_flops.py --baseline --etapa minigolfo --criterio total_causal
```

Desde Python (por ejemplo, al inicio de tu `train.py`):

```python
from tools.contar_flops import medir_flops, plan_presupuesto

medida = medir_flops(net, contexto=1000, vocab=16384, batch_size=2)
plan = plan_presupuesto(medida, etapa="minigolfo", lote=128)
total_pasos = plan["pasos"]
```

## Límites a tener en cuenta

- **Operaciones elemento a elemento y recurrencias SSM:** `FlopCounterMode` no contabiliza normas, activaciones, RoPE ni recurrencias elemento a elemento escritas como bucles Python (por ejemplo un scan SSM con multiplicaciones/sumas escalares o vectoriales). Esas arquitecturas deben expresarse con contracciones matriciales o añadir fórmulas explícitas antes de usar esta cifra como presupuesto oficial.
- **Kernels custom de Triton/CUDA:** `FlopCounterMode` no intercepta kernels externos (p. ej. `mamba_ssm` o Triton propio); haz la medición sobre una referencia en PyTorch estándar.
- **Gradient checkpointing:** mide los FLOPs arquitectónicos con el checkpointing desactivado. La herramienta avisa al detectar `CheckpointFunctionBackward` (modo reentrante) o `backward > 2 × forward`; esta última es una comprobación heurística (puede no dispararse en checkpointing no reentrante si alguna capa no propaga `grad_input`, por ejemplo con entradas `one_hot` o capas congeladas).
- **Atención manual:** la herramienta reconoce automáticamente el patrón estándar `(q @ k^T) -> [escala/máscara] -> softmax -> @ v` y le aplica exactamente el mismo descuento de atención que a `F.scaled_dot_product_attention` en el criterio por defecto (`sin_atencion`). Para el criterio `total_causal` (factor causal `0,5`) o patrones no estándar de `bmm`, usa `F.scaled_dot_product_attention(..., is_causal=True)`.
- **MoE y enrutado dinámico:** usa `--dispositivo cpu` o `cuda` con `--batch-medicion >= 2` (`meta` no soporta `topk`/indexación dependiente de datos). Un lote sintético mide una foto del enrutado; en MoE con enrutado variable entre tokens o pasos, conviene verificar el coste medio sobre muestras reales.
