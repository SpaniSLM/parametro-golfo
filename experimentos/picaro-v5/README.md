# Picaro V5 (`picaro-v5-s101`) — Clean-CLB S=2 + Lote B=48/NS-5 + Memoria n-gram extendida + DFA UTF-8

Experimento para **Parámetro Minigolfo** bajo el presupuesto estricto (`≤ 3,0 × 10¹⁷` FLOPs y `≤ 500.000` filas distintas en orden secuencial del primer fichero de `rubenfb23/parametro-golfo-train`, revisión `afaac338583a34e7437504a26f2bfb12f7424285`).

## Resumen de técnicas y resultados

| Etapa / variante (`ck_100`, FP32 `lm_eval==0.4.13`) | ES | CA | GL | EU | **Ponderado** |
|---|:---:|:---:|:---:|:---:|:---:|
| Red neuronal pura (`Clean-CLB S=2 + B=48 + NS-5`, `blend50`) | `0,8632` | `0,9347` | `0,9938` | `1,0691` | **`0,9448`** |
| + Memoria causal extendida (`r3..r8` + `c3..c6`) + posterior bayesiano + DFA UTF-8 | `0,8604` | `0,9326` | `0,9905` | `1,0651` | **`0,9418`** |
| + Interpolación `0,8·W(ck_100) + 0,2·W(ck_075)` (este envío) | **`0,8593`** | **`0,9314`** | **`0,9891`** | **`1,0637`** | **`0,9406`** |

Evolución oficial en los 5 cortes (`ck_010` → `ck_100`):
- `ck_010`: `1,1418` (`ES 1,0264 · CA 1,1466 · GL 1,1982 · EU 1,3113`)
- `ck_025`: `1,0457` (`ES 0,9450 · CA 1,0443 · GL 1,0990 · EU 1,1949`)
- `ck_050`: `0,9901` (`ES 0,8987 · CA 0,9852 · GL 1,0412 · EU 1,1270`)
- `ck_075`: `0,9602` (`ES 0,8748 · CA 0,9530 · GL 1,0098 · EU 1,0886`)
- `ck_100`: **`0,9406`** (`ES 0,8593 · CA 0,9314 · GL 0,9891 · EU 1,0637`)

## Reproducción

```bash
# 1. Entrenamiento neuronal (15.800 pasos x B=48 = 758.400 filas: 500.000 distintas + 258.400 repetidas)
python experimentos/picaro-v5/train_picaro_v5.py \
  --preset picaro_v5_moe128 --use-clean-clb --clb-streams 2 \
  --batch 48 --micro 48 --max-rows 758400 --wrap-rows 500000 \
  --lr-matrix 0.0110 --expert-ns-iters 5 --ema-rate 0.0015 --fast-ema-warmup \
  --cuts 10,25,50,75,100 --ademamix --save-raw-ck100 --seed 101 \
  --cache-dir /tmp/pg_cache --out /tmp/picaro_v5_run

# 2. Tablas exactas de n-gramas por corte (estrictamente disjuntas de las filas de calibración)
python experimentos/picaro-v5/ngram_memory_v5.py build --cache-dir /tmp/pg_cache --rows 0:74400  --out /tmp/ngrams/T_010
python experimentos/picaro-v5/ngram_memory_v5.py build --cache-dir /tmp/pg_cache --rows 0:186600 --out /tmp/ngrams/T_025
python experimentos/picaro-v5/ngram_memory_v5.py build --cache-dir /tmp/pg_cache --rows 0:373600 --out /tmp/ngrams/T_050
python experimentos/picaro-v5/ngram_memory_v5.py build --cache-dir /tmp/pg_cache --rows 0:498800 --out /tmp/ngrams/T_full

# 3. Empaquetado por corte (con interpolación 0,8*ck_100 + 0,2*ck_075 en ck_100) + DFA UTF-8
# Ver ngram_memory_v5.py attach (--cal-start 74400/186600/373600/498800 --cal-rows 480/600/800/800/1200)
```

## Qué no funcionó (resultados negativos)

1. **`B=32 + NS-4` a escala completa (`748,8 M` tokens, `23.400` pasos):** en ablación corta (`38,4 M` tokens) superaba a `B=48` en `−20,41 mBPB`, pero al escalar al presupuesto completo la varianza de gradiente y el paso menos de Newton-Schulz revirtieron la ganancia hasta **`0,9484 BPB`** (`+3,6 mBPB` peor que `B=48 + NS-5` `0,9448`).
2. **Modificaciones combinadas de atención/cabeza (`B1_A1`: OEC + Sinks + SSMax + PLE→V + SGFB + BoV + Memory Mosaic):** `+3,32 mBPB` peor en ablación controlada (`1,1834 → 1,1867`) y normas de gradiente `+30–68 %`.
3. **Polar Express FP16 (`safety=1,04`) + NorMuon solo MLP (`B2_A3`):** `+0,36 mBPB` peor que NorMuon BF16 `NS-5` (`1,1834 → 1,1838`).
4. **CVC + SeeDNorm + Parseval entre expertos (prueba V4 previa):** `+8,8 mBPB` peor que `moe128` en `ck_025` (`1,0629` vs `1,0541`).

## Material de terceros y reconocimientos

Ver `NOTICE` para las atribuciones completas (Apache-2.0) a `@Iznardo` (`#159`, `#165`, `#193`), `@Neorichi` (`#211`, `#212`, `#251`, `#255`), `@pablosanchezcontento-afk` (`#246`, `#267`, `#268`), `@fj-blanco` (`#253`, `#254`, `#264`, `#265`), `@VictorUceda` (`#273`, `#274`), `@rubenfb23` (`#154`), `@hsilvosa` (`#124`), `@FranciscoAndreo` (`#125`), `@Greg3001` (`#186`, `#198`), `@RHerAle` (`#226`, `#263`) y `@Javipercor` (`#269`).
