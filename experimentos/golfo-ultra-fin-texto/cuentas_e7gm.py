"""Cuentas de E7G+M (enmienda 4) con enteros: los FLOPs de E7' (el cuentas.json de E7-G) más las comprobaciones propias
de E7G+M, cada pasada cobrada como una fila completa de 1.000 tokens a max(lo medido con FlopCounterMode en e7gm;
1,37e12). 1,37e12 cubre una fila de las 7 lecturas del ck_100 de v13a (1,17e12 en cuentas_e7g.py) más una de la ruta
única de ck_075 (≤ 2e11). Parada si lo añadido por E7G+M pasa de 1e14 o si ck_075 baja del 74,5 %.

Filas cobradas, con las cortas de 128 tokens como completas:
- identidad: ck_075 publicado, e7gm0 y e7gm, cada uno en (2, 1000) y (4, 128): 3 × 6 = 18;
- PR #149 sobre e7gm: x (4), x[:1] (1) y x_fut (4) = 9;
- medida de FLOPs de e7gm: calentamiento y medida = 2;
- sonda de memoria de e7gm: calentamiento (1) y 4 × 1.000 (4) = 5.
Uso: python cuentas_e7gm.py CUENTAS_E7G.json FLOPS_E7GM.json
"""
import json
import sys

e7 = json.load(open(sys.argv[1]))
f_m = json.load(open(sys.argv[2]))["fila"]
BASE = 298_396_133_621_036_076
PASO = 24_239_537_485_332
TARIFA_M = 1_370_000_000_000
CORTES = {"ck_010": (1225, 10), "ck_025": (3063, 25), "ck_050": (6126, 50), "ck_075": (9189, 75)}
filas = {"identidad": 18, "pr149": 9, "medida_flops": 2, "sonda": 5}
fila = max(f_m, TARIFA_M)
C_M = sum(filas.values()) * fila
assert e7["flops_total"] == BASE + e7["C"]
total = e7["flops_total"] + C_M
pct = {c: 100 * s * PASO / total for c, (s, _) in CORTES.items()}
res = {"C_e7g": e7["C"], "fila_medida_e7gm": f_m, "tarifa": TARIFA_M, "fila_cobrada": fila, "filas": filas,
       "C_e7gm": C_M, "flops_total": total, "margen_hasta_3e17": 3 * 10**17 - total, "cortes_pct": pct,
       "tokens": 786_176_000, "filas_repetidas": 286_176,
       "ok": (C_M <= 10**14 and total <= 3 * 10**17 and pct["ck_075"] >= 74.5
              and all(round(pct[c]) == o for c, (_, o) in CORTES.items()))}
print(json.dumps(res))
sys.exit(0 if res["ok"] else 1)
