# Criterio de la prueba de la PR #149 para E5F (prerregistro_e5f.md), referido a la #329 en la misma prueba
# (semilla 123, 4×128): futuro ≤ max(1e-5, 2 × el de la #329), lote < 5e-5 y logsumexp < 1e-5.
#   python compara_pr149_e5f.py PR149_E5F.json PR149_329.json
import json
import sys

e5f, base = (json.load(open(p)) for p in sys.argv[1:3])
tope = max(1e-5, 2 * base["future_diff"])
ok = e5f["future_diff"] <= tope and e5f["batch_diff"] < 5e-5 and e5f["logsumexp_err"] < 1e-5
print(json.dumps({"e5f": e5f, "llull_v6": base, "tope_futuro": tope, "ok": ok}))
sys.exit(0 if ok else 1)
