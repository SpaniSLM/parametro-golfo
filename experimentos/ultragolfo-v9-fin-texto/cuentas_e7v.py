"""Enmienda 5 (E7-G sobre UltraGolfo-v9, ikergarcia1996, #347/#348): cuentas de E7' con enteros, y parada si lo
añadido por las comprobaciones (C) pasa de 1e14. Es cuentas_e7.py con la base de la #348.

La receta no cuesta FLOPs de entreno: no ajusta nada ni lee filas. Las comprobaciones usan tokens sintéticos, y aun
así cada pasada se cobra como una fila completa de 1.000 tokens con 6 rutas, a max(lo medido con FlopCounterMode;
TARIFA). TARIFA = 1,04e12 está por encima de 6 × 166.650.375.322 = 999.902.251.932: 166.650.375.322 es el coste de
una pasada de fila con la red congelada que declara el autor (1.365.199.874.637.824 por 8.192 pasadas, en
como_se_cuentan_los_flops de la #348).

Filas cobradas, con las cortas de 128 tokens como completas (las mismas de E7):
- identidad: publicado dos veces, apagado y e7, cada uno en (2, 1000) y (4, 128): 4 × 6 = 24;
- PR #149: x (4), x[:1] (1) y x_fut (4), en e7 y en el publicado: 2 × 9 = 18;
- medida de FLOPs: calentamiento y medida, en el publicado y en e7: 2 × 2 = 4;
- sonda de memoria: calentamiento (1) y 4 × 1.000 (4) = 5.
Cortes: los pasos de la #348 (1.225, 3.062, 6.124, 9.185 de 12.247) sobre el subtotal de la red, que se reparte por
igual entre pasos; el ajuste posterior solo está en ck_100.
Uso: python cuentas_e7v.py FLOPS_PUBLICADO.json FLOPS_E7.json
"""
import json
import sys

f_pub, f_e7 = (json.load(open(p))["fila"] for p in sys.argv[1:3])
BASE = 298_410_596_479_252_882  # envío #348: red 296.997.263.998.575.571 + ajuste posterior 1.413.332.480.677.311
RED, PASOS = 296_997_263_998_575_571, 12_247
TARIFA = 1_040_000_000_000
CORTES = {"ck_010": (1225, 10), "ck_025": (3062, 25), "ck_050": (6124, 50), "ck_075": (9185, 75)}
filas = {"identidad": 24, "pr149": 18, "medida_flops": 4, "sonda": 5}
assert BASE - RED == 1_413_332_480_677_311
fila = max(f_pub, f_e7, TARIFA)
C = sum(filas.values()) * fila
total = BASE + C
pct = {c: 100 * s * RED / (PASOS * total) for c, (s, _) in CORTES.items()}
res = {"fila_medida_publicado": f_pub, "fila_medida_e7": f_e7, "tarifa": TARIFA, "fila_cobrada": fila,
       "filas": filas, "C": C, "flops_total": total, "margen_hasta_3e17": 3 * 10**17 - total,
       "cortes_pct": pct, "tokens": 785_856_000, "filas_repetidas": 285_856,
       "ok": (C <= 10**14 and total <= 3 * 10**17 and 1000 * 9185 * RED >= 745 * PASOS * total
              and all(round(pct[c]) == o for c, (_, o) in CORTES.items()))}
print(json.dumps(res))
sys.exit(0 if res["ok"] else 1)
