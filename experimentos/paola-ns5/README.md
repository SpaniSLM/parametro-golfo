# paola-ns5: Paola Conjunta con los 5 pasos de Polar Express en los expertos

Este envío reentrena desde cero Paola Conjunta (pablosanchezcontento-afk, #363/#364) con su código y **un solo
cambio**: las matrices de los expertos se ortogonalizan con los **5 pasos** de Polar Express, en espacio de Gram y en
FP64, en lugar de con los 3 primeros. El resto es igual: semilla 101, datos y orden de filas, `flop_target`, memoria
conjunta, ajuste posterior y receta de `ck_100` (mezcla 0,05 con `ck_075` y penalización de `<bos>`/`<eos>`).

El último corte obtiene **0,923596 BPB** (Paola Conjunta: 0,925732; Δ = −2,14 milésimas).

| Corte | ES | CA | GL | EU | Ponderado | Paola Conjunta (#364) | Δ (milésimas) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ck_010` | 1,065282 | 1,201120 | 1,251844 | 1,360238 | 1,188753 | 1,190782 | −2,03 |
| `ck_025` | 0,941120 | 1,038904 | 1,095344 | 1,189897 | 1,041277 | 1,042750 | −1,47 |
| `ck_050` | 0,887293 | 0,971897 | 1,027852 | 1,112037 | 0,977274 | 0,979174 | −1,90 |
| `ck_075` | 0,861124 | 0,937762 | 0,992388 | 1,070595 | 0,944599 | 0,946965 | −2,37 |
| `ck_100` | 0,844384 | 0,915005 | 0,970280 | 1,043926 | **0,923596** | 0,925732 | −2,14 |
| `ck_100` sin mezcla ni penalización (control) | 0,844711 | 0,915360 | 0,970854 | 1,044406 | 0,924009 | 0,926151 | −2,14 |

Pesos: [neorichi/minigolfo-paola-ns5](https://huggingface.co/neorichi/minigolfo-paola-ns5/tree/38fd82de849700ab39675bf9a6799e172c290a14) (revisión `38fd82de849700ab39675bf9a6799e172c290a14`). `ck_100/` incluye
`prev__model.safetensors` (los pesos de `ck_075`) y los módulos de la mezcla.

Examen: el de `examinar.sh` de la #364 (lm-eval 0.4.13, FP32, `prefix_token_id=1`, `max_length=1000`, lote 4,
`HF_HUB_OFFLINE=1`), en una H200 NVL. Cada paquete se examinó una vez. El diseño, los exámenes y la regla de
publicación (se publica sea cual sea el resultado) se fijaron antes de entrenar: [PRERREGISTRO.md](PRERREGISTRO.md).
El control solo se informa.

## El cambio

La #363 ortogonaliza los expertos (768 por capa, matrices de 96 × 576) con `polar_express_coeffs[:3]`, los 3 primeros
coeficientes de un Polar Express calculado para 5 pasos (Amsel et al., arXiv:2505.16932). Los primeros pasos estiran
mucho los valores singulares pequeños y cuentan con que los últimos los devuelvan cerca de 1. Sin ellos, el resultado
depende de cada valor singular de forma errática (el polinomio aplicado a cada σ):

| σ de entrada | 0,001 | 0,01 | 0,055 | 0,089 | 0,18 | 0,5 | 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 pasos (#363) | 0,13 | 1,18 | 0,22 | 1,35 | 1,85 | 0,94 | 1,02 |
| 5 pasos (este envío) | 0,86 | 1,03 | 1,13 | 1,13 | 0,95 | 0,91 | 0,86 |

- `expert_optimizer: muon_gram_ns5` (`pg_trainer/optim.py`): los 5 pasos en espacio de Gram.
- **En FP64.** `train.py` fija `set_float32_matmul_precision("high")`, así que la iteración de Gram de la #363 corre en
  TF32, y la actualización A ← P·A·P arrastra ese redondeo de un paso al siguiente. Para no depender de él con 5
  pasos, la versión nueva corre en FP64. En GPU y con el camino compilado (`prueba_gram.json`), frente al cálculo
  exacto con SVD, los 5 pasos en FP64 dan un error máximo de 2,5e−12 y un σ máximo de salida de 1,141. Los
  3 pasos en TF32 de la #363 dan 2,4e−3–2,4e−2 y 1,875. Cuesta
  31,4 ms por llamada a tamaño real, frente a 9,3 ms.
- `pg_trainer/flops_audit.py` cobra los pasos que se ejecutan (5), en lugar de un 3 fijo: +3,48e11 FLOPs por paso. Con
  el mismo `flop_target`, el plan baja de 12.247 a 12.074 pasos.
- Las líneas cambiadas llevan la marca `[ns5]`: `optim.py` (3), `train.py` (2) y `flops_audit.py` (1). La configuración
  es `config_paola_ns5.json`, idéntica a `config_paola_conjunta.json` salvo `expert_optimizer` y `out`.

## Entreno y cómputo

- 12.074 pasos × 64 filas × 1.000 tokens en una H200 NVL (Vast): 16.306 s,
  47.390 tok/s, VRAM máxima 69,2 GB.
- FLOPs del entreno (`flops_audit.json`, el criterio de la #363): 297.124.349.029.495.758.
- Con el ajuste posterior (`posthoc_audit.json`): total 298.537.681.510.173.069, por debajo de 3e17.
- Filas: 500.000 distintas; 274.784 repetidas (red y calibración). El examen es inferencia y no
  se cuenta.

## Reproducir

```bash
bash vast/job_ns5.sh   # entorno, pruebas, plan, entreno, ajuste, paquetes, receta de ck_100 y exámenes
```

`vast/job_ns5.sh` hace lo mismo que `modal_paola.py`, `ajuste.sh` y `examinar.sh` de la #363 en una sola máquina, con la
prueba propia `vast/prueba_gram_ns5.py` antes de entrenar. `vast/lanzar_ns5.sh` es el lanzador de Vast.

## Material de terceros

- pablosanchezcontento-afk: Paola Conjunta (#363/#364), todo el código de esta carpeta salvo las líneas `[ns5]` y
  `vast/` (Apache-2.0). Su NOTICE se conserva.
- ikergarcia1996: UltraGolfo-v9 y GolfoUltra v8 (#334/#335/#347/#348), con todo su código (Apache-2.0).
  `pg_trainer/LICENSE.nanochat` se conserva.
- Neorichi: `modeling_fin_texto*.py` (#355, Apache-2.0).
- FranciscoAndreo: la penalización de `<bos>`/`<eos>` (#325).
- Greg3001: la mezcla con el corte anterior (#329), con la idea de CalvoSeko (#288/#289).
- La memoria de n-gramas entrenada con la red sigue la idea de #267.
- Coeficientes de Polar Express: Amsel et al., arXiv:2505.16932.

Licencia: Apache-2.0. Véase NOTICE.
