"""Criterio de la prueba de la PR #149 para E7, referido al ck_100 publicado en la misma prueba (semilla 123, 4×128):
futuro ≤ max(1e-5, 2 × el del publicado), lote ≤ max(5e-5, 2 × el del publicado) y logsumexp < 1e-5.

Uso: python compara_pr149_e7.py PR149_E7.json PR149_PUBLICADO.json
"""
import json
import sys

cand, base = (json.load(open(p)) for p in sys.argv[1:3])
tope_f, tope_l = max(1e-5, 2 * base["future_diff"]), max(5e-5, 2 * base["batch_diff"])
ok = cand["future_diff"] <= tope_f and cand["batch_diff"] <= tope_l and cand["logsumexp_err"] < 1e-5
print(json.dumps({"e7": cand, "publicado": base, "tope_futuro": tope_f, "tope_lote": tope_l, "ok": ok}))
sys.exit(0 if ok else 1)
