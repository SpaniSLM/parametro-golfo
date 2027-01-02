# Prueba en CPU del bloque de E5F (índice sintético pequeño): identidad con lookup sin especiales, exclusión de las
# continuaciones 0/1, causalidad exacta y normalización de _e5f_mezcla.
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("e5f_mod", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
torch.manual_seed(0)


def indice(arr):
    keys = m.hash4(arr[:, :997], arr[:, 1:998], arr[:, 2:999], arr[:, 3:1000])
    values, order = keys.flatten().sort(stable=True)
    bins = torch.arange((1 << 25) + 1, dtype=torch.int32)
    offset = torch.searchsorted(values, bins, out_int32=True)
    v = order.int()
    pos = v + 4 * (v // 997) + 3
    return dict(corpus=arr.flatten(), offset=offset, position=pos)


V = 40
ok = True
# 1) Sin especiales en el corpus (salvo el 1 en la columna 0, como en el entreno): idéntico a lookup.
arr = torch.randint(2, 12, (60, 1001), dtype=torch.int16)
arr[:, 0] = 1
idx = indice(arr)
ids = torch.randint(2, 12, (2, 300))
ids[:, 0] = 1
a = m.lookup(ids, idx["corpus"], idx["offset"], idx["position"], slots=64, depth=32)
b = m._e5f_lookup(ids, idx["corpus"], idx["offset"], idx["position"], slots=64, depth=32)
same = all(torch.equal(x, y) for x, y in zip(a, b))
print("sin especiales, igual que lookup:", same, "posiciones con coincidencia:", int((a[1] > 0).sum()))
ok &= same
# 2) Con continuaciones especiales (0 y 1 dentro de las filas): ningún token de apoyo es 0 o 1.
arr2 = arr.clone()
sp = torch.rand(arr2.shape) < 0.08
arr2[sp] = torch.randint(0, 2, (int(sp.sum()),), dtype=torch.int16)
arr2[:, 0] = 1
idx2 = indice(arr2)
a = m.lookup(ids, idx2["corpus"], idx2["offset"], idx2["position"], slots=64, depth=32)
b = m._e5f_lookup(ids, idx2["corpus"], idx2["offset"], idx2["position"], slots=64, depth=32)
_, cnt_b, sup_b, tok_b = b
nunca = bool(((tok_b <= 1) & sup_b).sum() == 0)
print("lookup daba masa a 0/1 en", int(((a[3] <= 1) & a[2]).any(-1).sum()), "posiciones; E5F en",
      int(((tok_b <= 1) & sup_b).any(-1).sum()), "; posiciones con coincidencia en E5F:", int((cnt_b > 0).sum()))
ok &= nunca
# 3) Causalidad exacta y normalización de _e5f_mezcla: cambiar ids y lp desde el corte 150 no cambia nada antes.
lp = torch.randn(2, 300, V).log_softmax(-1)
idxm = {k: idx2[k] for k in ("corpus", "offset", "position")}
out = m._e5f_mezcla(ids, lp, idxm, slots=64, depth=32)
ids2, lp2 = ids.clone(), lp.clone()
ids2[:, 150:] = torch.randint(2, 12, (2, 150))
lp2[:, 150:] = torch.randn(2, 150, V).log_softmax(-1)
out2 = m._e5f_mezcla(ids2, lp2, idxm, slots=64, depth=32)
fut = float((out[:, :150] - out2[:, :150]).abs().max())
lse = float(out.logsumexp(-1).abs().max())
cambia = float((out - lp).abs().max())
print("futuro:", fut, "logsumexp:", lse, "cambio máximo frente a lp:", round(cambia, 4))
ok &= fut == 0.0 and lse < 1e-5 and cambia > 0
# 4) Ninguna masa nueva en 0/1: las frases solo los bajan (la renormalización no puede subirlos por encima de la base).
sube = float((out[..., :2].exp() - lp[..., :2].exp()).max())
print("máxima subida de p(0) o p(1) sobre la base:", sube)
ok &= sube <= 1e-6
print("ALL_OK", ok)
