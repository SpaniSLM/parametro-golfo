# `philby` — Paola-Conjunta (`#364`) + Afinidad Léxica (`#371`) + empaquetado 100 % offline deduplicado

Sin reentrenar ningún peso neuronal (`0` parámetros aprendidos nuevos, `0` filas repetidas adicionales). Combina tres aportaciones abiertas (Apache-2.0) en un paquete plano, fragmentado (`≤ 4 GB`/shard) y **100 % autocontenido sin llamadas de red** para la evaluación pública y la pool privada 40/60:

1. **Base (`#364`, `pablosanchezcontento-afk`):** pesos `ck_010..ck_100` de `paola-conjunta` (reentreno de `UltraGolfo-v9` `#347/#348` de `ikergarcia1996` con compuerta `ng_joint` co-entrenada).
2. **Lectura de `ck_100` (`#371`/`#372`, `FranciscoAndreo`):** 5 rutas anchas (`k = 6, 10, 14, 19, 26`, `gain = 1,125/1,25`, mezcla temprana `early=True` antes de las compuertas), calibración causal Ridge sobre errores pasados (`coeff = 1,5, 1,5, 1,5`) y `soporte.safetensors` (`1,095 GB`, conteo determinista sobre las `500.000` filas de `train-00000-of-00004.parquet`, `+64 GFLOPs` reservados).
3. **Mezcla `0,95/0,05` con `ck_075` (`#329` Greg3001 / `#355` Neorichi / `#364`) y penalización única `−ln 256` en `<bos>/<eos>` (`#325`):** aplicada en probabilidad **antes** de `with_lexical`, garantizando que `−ln 256` se aplica exactamente una vez (sin doble penalización).
4. **Empaquetado 100 % offline y deduplicado (`tables__`, `xoelrdgz`):**
   - Verificado bit a bit que los 28 `posthoc_buffers` (`5,539 GB`) + `corpus` (`int16[500500000]`, `1,001 GB`) son idénticos entre `ck_100` y `ck_075`. Se almacenan **una sola vez** en `tables__model-0000{1,2}-of-00002.safetensors`, eliminando por completo `restore_prefix()`, `hf_hub_download`, `cached_file`, `mkdtemp` y `os.symlink`.
   - Reduce el tamaño en disco de `27,04 GB` (sin `corpus` ni `soporte`) a **`23,60 GB` totales** (incluyendo `corpus` y `soporte` offline), ejecuta un único `lookup` por fila y carga tensor a tensor en streaming (`24,32 GB` pico VRAM en A100-40GB; **`17,79 GB` pico** en modo 24 GB con `tables_on_cpu=True`, `cpu_table_diff = 0.0`).

## Resultados oficiales (`ck_100`, `lm-eval 0.4.13`, `transformers 4.57.6`, FP32, `HF_HUB_OFFLINE=1`)

| Variante | Ponderado | ES (40 %) | CA (20 %) | GL (20 %) | EU (20 %) |
|---|---:|---:|---:|---:|---:|
| **`philby` (`pen_especiales = ln 256`)** | **`0,923997`** | **`0,844534`** | **`0,915707`** | **`0,970543`** | **`1,044668`** |
| Control sin `−ln 256` (`pen_especiales = 0.0`) | `0,924149` | `0,844657` | `0,915849` | `0,970727` | `1,044857` |
| Base `#364` (`paola-conjunta`) | `0,925732` | `0,846262` | `0,917345` | `0,972128` | `1,046659` |
| Ref. `#372` (`ultragolfo-v9-afinidad-lexica`) | `0,925172` | `0,845774` | `0,917022` | `0,970917` | `1,046371` |

## Verificaciones ejecutadas (`HF_HUB_OFFLINE=1`, `HF_HOME` vacío)
- `future_diff = 0.0`, `eos_diff = 0.0`, `batch_diff = 0.0`, `logsumexp_err = 2.98e-7`.
- `cpu_table_diff = 0.0` (simulación worker 24 GB: `17,79 GB` VRAM pico).
- `0` llamadas a red ni directorios temporales en `TMPDIR`.
- Parámetros totales exactos en `ck_100/*.safetensors`: **`5.935.926.425`** (`23,5990 GB`, shards `≤ 3,95 GB`).
- FLOPs totales: **`298.534.397.301.560.188`** (`#364` + `64 GFLOPs` de `tema_orden.py`).

## Créditos y licencias
Ver [NOTICE.md](./NOTICE.md) (Apache-2.0; incluye componentes MIT de `nanochat` vía `UltraGolfo-v9`).
