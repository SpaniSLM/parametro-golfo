"""Compara, tensor a tensor (sha256 de los bytes), nuestras tablas de tablas_gpu.py con las que lleva cada corte
de los pesos de la PR #267 en HF. Solo baja por rangos HTTP los bytes de las tablas (ni la red ni la compuerta).
  python -I compara_tablas_267.py DIR_TABLAS
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

import requests
import torch

REPO, REV = "Pablosc528/minigolfo-moe128-memoria-conjunta-s101", "b5e20944bd8478e69000e213cde74d63394693f4"
CORTES = {"ck_010": "S1", "ck_025": "S3", "ck_050": "S6", "ck_100": "R"}
PUERTA = ("ng_g1.", "ng_g2.", "ng_gh.")


def url(c):
    return f"https://huggingface.co/{REPO}/resolve/{REV}/{c}/model.safetensors"


def rango(u, a, b):
    r = requests.get(u, headers={"Range": f"bytes={a}-{b - 1}"}, stream=True, timeout=120)
    assert r.status_code == 206, r.status_code
    return r


def cabecera_remota(u):
    n = struct.unpack("<Q", rango(u, 0, 8).content)[0]
    return 8 + n, json.loads(rango(u, 8, 8 + n).content)


DT = {"I64": torch.int64, "I32": torch.int32}
tab_dir = Path(sys.argv[1])
todo_ok = True
for c, nom in CORTES.items():
    tabs = torch.load(tab_dir / f"{nom}.pt", map_location="cpu", weights_only=True)
    b0, hr = cabecera_remota(url(c))
    kr = sorted(k for k in hr if k.startswith("ng_") and not k.startswith(PUERTA))
    assert kr == sorted(tabs), (c, set(kr) ^ set(tabs))
    dif, total = [], 0
    for k in kr:
        t = tabs[k].contiguous()
        assert (DT[hr[k]["dtype"]], hr[k]["shape"]) == (t.dtype, list(t.shape)), k
        hloc = hashlib.sha256(t.numpy().tobytes()).digest()
        a, b = hr[k]["data_offsets"]
        hrem = hashlib.sha256()
        for x in rango(url(c), b0 + a, b0 + b).iter_content(1 << 22):
            hrem.update(x)
        total += b - a
        if hloc != hrem.digest():
            dif.append(k)
    todo_ok &= not dif
    print(c, nom, "tensores", len(kr), "bytes", total, "IDENTICAS" if not dif else f"DISTINTAS {dif}", flush=True)
print("TABLAS_267_IDENTICAS" if todo_ok else "TABLAS_267_DISTINTAS")
