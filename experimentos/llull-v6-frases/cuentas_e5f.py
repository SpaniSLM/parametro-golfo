"""Cuentas de E5F (exactas, con enteros). Base: las de la #329, que son las de Marea F (#326).

Pasadas de las comprobaciones (cada fila se rellena a 1.000 tokens en cada ruta de Marea):
- identidad: la #329 dos veces y el apagado una (el mismo camino que la #329), en las 2 filas de entreno: 6 pasadas;
- pr149.py: x (4), x[:1] (1) y x_fut (4) = 9 filas sintéticas, en E5F y en la #329;
- medida de FLOPs: calentamiento (1 fila sintética) y las 2 filas de entreno, en E5F y en la #329.
Filas de entreno: 6 + 4 = 10 pasadas, que suman 10.000 tokens y 10 filas repetidas.
Parada si lo añadido pasa de 261.819.672.413.664 FLOPs (ck_075 bajaría del 74,5 %) o el total pasa de 3e17.
Uso: python cuentas_e5f.py FLOPS_329.json FLOPS_E5F.json
"""
import json
import sys

a, e = (json.load(open(p)) for p in sys.argv[1:3])
fa = [v for k, v in a.items() if k.startswith("fila_")]
fe = [v for k, v in e.items() if k.startswith("fila_")]
BASE_FLOPS, BASE_TOKENS, BASE_FILAS = 298211452237154574, 745536000, 245536
C = (3 * sum(fa)                                  # identidad: #329 ×2 y apagado ×1, filas de entreno
     + 9 * max(fa) + 9 * max(fe)                  # PR #149, filas sintéticas
     + a["calentamiento_16"] + sum(fa)            # medida de FLOPs de la #329
     + e["calentamiento_16"] + sum(fe))           # medida de FLOPs de E5F
total = BASE_FLOPS + C
res = {"fila_329": fa, "fila_e5f": fe, "C": C, "flops_total": total, "margen_hasta_3e17": 3 * 10**17 - total,
       "tokens": BASE_TOKENS + 10000, "filas_repetidas": BASE_FILAS + 10,
       "ok": C <= 261819672413664 and total <= 3 * 10**17}
print(json.dumps(res))
sys.exit(0 if res["ok"] else 1)
