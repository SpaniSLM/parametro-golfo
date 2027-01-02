"""Cuentas de E7V+M (enmienda 5) con enteros: los FLOPs de E7' sobre UltraGolfo-v9 (el cuentas.json de /vol/e7v) más
las comprobaciones propias de E7V+M, cada pasada cobrada como una fila completa de 1.000 tokens a max(lo medido con
FlopCounterMode en e7vm; 1,24e12). 1,24e12 cubre una fila de las 6 rutas del ck_100 de v9 (1,04e12 en cuentas_e7v.py)
más una de la ruta única de su ck_075 (≤ 2e11), como en E7+M. Parada si lo añadido por E7V+M pasa de 1e14 o si ck_075
baja del 74,5 %.

Filas cobradas, con las cortas de 128 tokens como completas:
- identidad: ck_075 publicado, e7vm0 y e7vm, cada uno en (2, 1000) y (4, 128): 3 × 6 = 18;
- PR #149 sobre e7vm: x (4), x[:1] (1) y x_fut (4) = 9;
- medida de FLOPs de e7vm: calentamiento y medida = 2;
- sonda de memoria de e7vm: calentamiento (1) y 4 × 1.000 (4) = 5.
Uso: python cuentas_e7vm.py CUENTAS_E7V.json FLOPS_E7VM.json
"""
import json
import sys

e7 = json.load(open(sys.argv[1]))
f_m = json.load(open(sys.argv[2]))["fila"]
BASE = 298_410_596_479_252_882  # envío #348
RED, PASOS = 296_997_263_998_575_571, 12_247
TARIFA_M = 1_240_000_000_000
CORTES = {"ck_010": (1225, 10), "ck_025": (3062, 25), "ck_050": (6124, 50), "ck_075": (9185, 75)}
filas = {"identidad": 18, "pr149": 9, "medida_flops": 2, "sonda": 5}
fila = max(f_m, TARIFA_M)
C_M = sum(filas.values()) * fila
assert e7["flops_total"] == BASE + e7["C"]
total = e7["flops_total"] + C_M
pct = {c: 100 * s * RED / (PASOS * total) for c, (s, _) in CORTES.items()}
res = {"C_e7v": e7["C"], "fila_medida_e7vm": f_m, "tarifa": TARIFA_M, "fila_cobrada": fila, "filas": filas,
       "C_e7vm": C_M, "flops_total": total, "margen_hasta_3e17": 3 * 10**17 - total, "cortes_pct": pct,
       "tokens": 785_856_000, "filas_repetidas": 285_856,
       "ok": (C_M <= 10**14 and total <= 3 * 10**17 and 1000 * 9185 * RED >= 745 * PASOS * total
              and all(round(pct[c]) == o for c, (_, o) in CORTES.items()))}
print(json.dumps(res))
sys.exit(0 if res["ok"] else 1)
