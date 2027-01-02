"""E7-G sobre Brétema v13a (misma base de FLOPs que declara la #342, la de la #335; la fila tiene 7 rutas, así que
la tarifa sube a 1,17e12). Cuentas de E7 con enteros, y parada si lo añadido por las comprobaciones (C) pasa de 1e14.

La receta no cuesta FLOPs de entreno: no ajusta nada ni lee filas. Las comprobaciones usan tokens sintéticos, y aun
así cada pasada se cobra como una fila completa de 1.000 tokens con 6 rutas, a max(lo medido con FlopCounterMode;
TARIFA). TARIFA = 1,04e12 está por encima de 6 × 166.648.992.922, el coste de ida de una fila y ruta que declara el
autor (posthoc_audit.json, suma de forward_per_row, con su reserva), es decir, 999.893.957.532 por fila de 6 rutas.

Filas cobradas, con las cortas de 128 tokens como completas:
- identidad: publicado dos veces, apagado y e7, cada uno en (2, 1000) y (4, 128): 4 × 6 = 24;
- PR #149: x (4), x[:1] (1) y x_fut (4), en e7 y en el publicado: 2 × 9 = 18;
- medida de FLOPs: calentamiento y medida, en el publicado y en e7: 2 × 2 = 4;
- sonda de memoria: calentamiento (1) y 4 × 1.000 (4) = 5.
Uso: python cuentas_e7.py FLOPS_PUBLICADO.json FLOPS_E7.json
"""
import json
import sys

f_pub, f_e7 = (json.load(open(p))["fila"] for p in sys.argv[1:3])
BASE = 298_396_133_621_036_076  # envío #335: red 296.982.813.270.287.664 + ajuste posterior 1.413.320.350.748.412
PASO = 24_239_537_485_332       # FLOPs por paso de red de la #334 (flops_audit.json: total / 12.252 pasos)
TARIFA = 1_170_000_000_000  # E7-G: 7 rutas (v13a) × 1,666e11 = 1,166e12
CORTES = {"ck_010": (1225, 10), "ck_025": (3063, 25), "ck_050": (6126, 50), "ck_075": (9189, 75)}
filas = {"identidad": 24, "pr149": 18, "medida_flops": 4, "sonda": 5}
fila = max(f_pub, f_e7, TARIFA)
C = sum(filas.values()) * fila
total = BASE + C
pct = {c: 100 * s * PASO / total for c, (s, _) in CORTES.items()}
res = {"fila_medida_publicado": f_pub, "fila_medida_e7": f_e7, "tarifa": TARIFA, "fila_cobrada": fila,
       "filas": filas, "C": C, "flops_total": total, "margen_hasta_3e17": 3 * 10**17 - total,
       "cortes_pct": pct, "tokens": 786_176_000, "filas_repetidas": 286_176,
       "ok": (C <= 10**14 and total <= 3 * 10**17 and pct["ck_075"] >= 74.5
              and all(round(pct[c]) == o for c, (_, o) in CORTES.items()))}
print(json.dumps(res))
sys.exit(0 if res["ok"] else 1)
