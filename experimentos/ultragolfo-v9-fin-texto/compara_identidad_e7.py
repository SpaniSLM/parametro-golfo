"""Puertas 2 y 3 del prerregistro, sobre las salidas de identidad_e7.py (tokens sintéticos, semilla 123):
- apagado frente al publicado: 0,0 exacto; si no, como mucho 4 veces el ruido del publicado contra sí mismo, y
  ≤ 1e-5 en log-p y ≤ 1e-6 en p;
- e7 frente a ln 256 aplicado en float64 a la salida publicada: ≤ 1e-6 en p y ≤ 1e-5 en log-p; |logsumexp| ≤ 1e-5;
  dominancia en los objetivos sintéticos (todos ≥ 2): lp_e7(y) ≥ lp_pub(y) − 1e-6;
- diagnóstico, que no decide nada: masa q0 + q1 de la salida publicada (media y percentiles).

Uso: python compara_identidad_e7.py PUBLICADO.pt PUBLICADO_BIS.pt APAGADO.pt E7.pt
"""
import json
import math
import sys

import torch

pub, pub2, apa, e7 = (torch.load(p) for p in sys.argv[1:5])
assert pub["clase"] == "GolfoUltraForCausalLM" and apa["clase"] == e7["clase"] == "GolfoUltraFinTexto"
g = torch.Generator().manual_seed(123)
ids = {"a": torch.randint(2, 16384, (2, 1000), generator=g), "b": torch.randint(2, 16384, (4, 128), generator=g)}


def dif(x, y):
    lp = max(float((x[k] - y[k]).abs().max()) for k in ("a", "b"))
    p = max(float((x[k].exp() - y[k].exp()).abs().max()) for k in ("a", "b"))
    return lp, p


ruido, apagado = dif(pub, pub2), dif(pub, apa)
exacto = apagado == (0.0, 0.0)
ok_apagado = exacto or (apagado[0] <= min(1e-5, 4 * ruido[0]) and apagado[1] <= min(1e-6, 4 * ruido[1]))
rama, dom, masa = {"p": 0.0, "logp": 0.0, "lse": 0.0}, math.inf, []
for k in ("a", "b"):
    ref = pub[k].double().clone()
    ref[..., :2] -= math.log(256)
    ref = ref - ref.logsumexp(-1, keepdim=True)
    rama["p"] = max(rama["p"], float((e7[k].double().exp() - ref.exp()).abs().max()))
    rama["logp"] = max(rama["logp"], float((e7[k].double() - ref).abs().max()))
    rama["lse"] = max(rama["lse"], float(e7[k].logsumexp(-1).abs().max()))
    y = ids[k][:, 1:, None]
    gan = e7[k][:, :-1].gather(-1, y) - pub[k][:, :-1].gather(-1, y)
    dom = min(dom, float(gan.min()))
    masa.append(pub[k][..., :2].exp().sum(-1).reshape(-1))
masa = torch.cat(masa).double()
ok_rama = rama["p"] <= 1e-6 and rama["logp"] <= 1e-5 and rama["lse"] <= 1e-5 and dom >= -1e-6
q = lambda t: float(masa.quantile(t))
res = {"publicado_contra_publicado": {"max_dif_logp": ruido[0], "max_dif_p": ruido[1]},
       "apagado_contra_publicado": {"max_dif_logp": apagado[0], "max_dif_p": apagado[1], "exacto": exacto},
       "e7_contra_float64": rama, "dominancia_min_nats": dom,
       "diagnostico_masa_especiales_publicado": {"media": float(masa.mean()), "p50": q(0.5), "p90": q(0.9),
                                                 "p99": q(0.99), "max": float(masa.max())},
       "ok_apagado": ok_apagado, "ok_rama": ok_rama, "ok": ok_apagado and ok_rama}
print(json.dumps(res))
sys.exit(0 if res["ok"] else 1)
