"""Puertas 2 y 3 de E7+M, sobre las salidas de identidad_e7.py (tokens sintéticos, semilla 123):
- e7m0 (α = 0) frente a E7: 0,0 exacto; si no, como mucho 4 veces el ruido del publicado contra sí mismo, y ≤ 1e-5
  en log-p y ≤ 1e-6 en p;
- e7m frente a la misma cuenta en float64 sobre las salidas publicadas de ck_100 y ck_075: log(0,95·p100 + 0,05·p075),
  ln 256 a los ids 0 y 1 y renormalización: ≤ 1e-6 en p y ≤ 1e-5 en log-p; |logsumexp| ≤ 1e-5;
- diagnóstico, que no decide nada: cambio medio de log-p en los objetivos sintéticos frente a E7.

Uso: python compara_identidad_e7m.py PUB100.pt PUB100_BIS.pt PUB075.pt E7.pt E7M0.pt E7M.pt
"""
import json
import math
import sys

import torch

pub, pub2, p075, e7, m0, m = (torch.load(p) for p in sys.argv[1:7])
assert pub["clase"] == p075["clase"] == "GolfoUltraForCausalLM" and e7["clase"] == "GolfoUltraFinTexto"
assert m0["clase"] == m["clase"] == "GolfoUltraFinTextoMezcla"
g = torch.Generator().manual_seed(123)
ids = {"a": torch.randint(2, 16384, (2, 1000), generator=g), "b": torch.randint(2, 16384, (4, 128), generator=g)}


def dif(x, y):
    lp = max(float((x[k] - y[k]).abs().max()) for k in ("a", "b"))
    p = max(float((x[k].exp() - y[k].exp()).abs().max()) for k in ("a", "b"))
    return lp, p


ruido, cero = dif(pub, pub2), dif(e7, m0)
exacto = cero == (0.0, 0.0)
ok_cero = exacto or (cero[0] <= min(1e-5, 4 * ruido[0]) and cero[1] <= min(1e-6, 4 * ruido[1]))
rama, cambio = {"p": 0.0, "logp": 0.0, "lse": 0.0}, []
for k in ("a", "b"):
    ref = torch.logaddexp(pub[k].double() + math.log(0.95), p075[k].double() + math.log(0.05))
    ref = ref - ref.logsumexp(-1, keepdim=True)
    ref[..., :2] -= math.log(256)
    ref = ref - ref.logsumexp(-1, keepdim=True)
    rama["p"] = max(rama["p"], float((m[k].double().exp() - ref.exp()).abs().max()))
    rama["logp"] = max(rama["logp"], float((m[k].double() - ref).abs().max()))
    rama["lse"] = max(rama["lse"], float(m[k].logsumexp(-1).abs().max()))
    y = ids[k][:, 1:, None]
    cambio.append((m[k][:, :-1].gather(-1, y) - e7[k][:, :-1].gather(-1, y)).reshape(-1))
ok_rama = rama["p"] <= 1e-6 and rama["logp"] <= 1e-5 and rama["lse"] <= 1e-5
cambio = torch.cat(cambio).double()
res = {"publicado_contra_publicado": {"max_dif_logp": ruido[0], "max_dif_p": ruido[1]},
       "alfa0_contra_e7": {"max_dif_logp": cero[0], "max_dif_p": cero[1], "exacto": exacto},
       "e7m_contra_float64": rama,
       "diagnostico_cambio_logp_objetivos_vs_e7": {"media": float(cambio.mean()), "min": float(cambio.min()),
                                                  "max": float(cambio.max())},
       "ok_alfa0": ok_cero, "ok_rama": ok_rama, "ok": ok_cero and ok_rama}
print(json.dumps(res))
sys.exit(0 if res["ok"] else 1)
