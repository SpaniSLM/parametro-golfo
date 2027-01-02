"""Prueba propia (GPU) del cambio [ns5] de paola-ns5, antes de entrenar. Sale con código 1 si algo falla.

1) Exactitud de la iteración en espacio de Gram, que es lo que cambia: _gram_polar_express compilado (fullgraph) con
   TF32 activado (como train.py), sobre entradas bf16 ya normalizadas con la forma real de los expertos
   ([E, 96, 576] y [E, 576, 96]) y espectros difíciles (kappa hasta 1e4). Referencia: SVD en FP64 de la misma entrada y
   el polinomio de Polar Express aplicado a cada valor singular. Umbral para 5 pasos (FP64): error relativo < 1e-6.
   Los 3 pasos (FP32 con TF32, lo de la #363) solo se informan.
2) De punta a punta: _polar_express compilado (normaliza en bf16 y devuelve bf16), 5 pasos en Gram frente a los
   5 pasos estándar en bf16 (los de las matrices 2D), y sigma_max de la salida (< 1,3).
3) Coste: tiempo y memoria de pico de una llamada del tamaño real ([16, 768, 96, 576]), ns3 (fp32) frente a ns5 (fp64).
Uso: python prueba_gram_ns5.py DIR_EXPERIMENTO SALIDA.json
"""
import json
import sys
import time

import torch

sys.path.insert(0, sys.argv[1])
from pg_trainer.optim import _gram_polar_express, _polar_express, polar_express_coeffs  # noqa: E402

torch.set_float32_matmul_precision("high")
dev = "cuda"
res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "gram": [], "punta_a_punta": [], "coste": {}}
gram5 = torch.compile(lambda X: _gram_polar_express(X, polar_express_coeffs[:5]), fullgraph=True, dynamic=False)
gram3 = torch.compile(lambda X: _gram_polar_express(X, polar_express_coeffs[:3]), fullgraph=True, dynamic=False)
pe = torch.compile(_polar_express, fullgraph=True, dynamic=False)


def espectro(kind, m):
    i = torch.arange(1, m + 1, dtype=torch.float64)
    return {"pot1.5": i ** -1.5, "pot2": i ** -2.0, "bajo_rango": torch.where(i <= 8, 1.0, 1e-4),
            "plano": torch.ones(m, dtype=torch.float64),
            "log_1e-4": torch.logspace(0, -4, m, dtype=torch.float64)}[kind].to(torch.float64)


def entrada(kind, tall, E=64, m=96, n=576):
    g = torch.Generator(device="cpu").manual_seed(1234)
    Q1, _ = torch.linalg.qr(torch.randn(E, m, m, generator=g, dtype=torch.float64))
    Q2, _ = torch.linalg.qr(torch.randn(E, n, m, generator=g, dtype=torch.float64))
    X = Q1 @ torch.diag_embed(espectro(kind, m).expand(E, m)) @ Q2.mT
    return (X.mT if tall else X).contiguous().to(dev)


def mapa(Xd, steps):
    U, s, Vh = torch.linalg.svd(Xd, full_matrices=False)
    for a, b, c in polar_express_coeffs[:steps]:
        s = a * s + b * s ** 3 + c * s ** 5
    return U @ torch.diag_embed(s) @ Vh


def rel(Y, R):
    return float(((Y.double() - R).norm(dim=(-2, -1)) / R.norm(dim=(-2, -1))).max())


def smax(Y):
    return float(torch.linalg.matrix_norm(Y.double(), ord=2).max())


ok = True
for tall in (False, True):
    for kind in ("pot1.5", "pot2", "bajo_rango", "plano", "log_1e-4"):
        X = entrada(kind, tall)
        Xn = (X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)).bfloat16()   # entrada ya normalizada, bf16
        for steps, f in ((5, gram5), (3, gram3)):
            Y = f(Xn)
            R = mapa(Xn.double(), steps)
            fila = dict(forma=list(Xn.shape[-2:]), espectro=kind, pasos=steps, dtype=str(Y.dtype), err_rel=rel(Y, R),
                        sigma_max=round(smax(Y), 4), sigma_max_ref=round(smax(R), 4))
            res["gram"].append(fila)
            print("gram", fila, flush=True)
            if steps == 5 and (Y.dtype != torch.float64 or fila["err_rel"] > 1e-6):
                ok = False
        Xb = X.bfloat16()
        Yg, Ys = pe(Xb, 5, True), pe(Xb, 5, False)
        fila = dict(forma=list(Xb.shape[-2:]), espectro=kind, dtype=str(Yg.dtype), gram5_vs_estandar5=rel(Yg, Ys.double()),
                    sigma_max_gram5=round(smax(Yg), 4), sigma_max_estandar5=round(smax(Ys), 4))
        res["punta_a_punta"].append(fila)
        print("e2e", fila, flush=True)
        if Yg.dtype != torch.bfloat16 or fila["sigma_max_gram5"] > 1.3 or not torch.isfinite(Yg).all():
            ok = False

for steps in (3, 5):
    X = torch.randn(16, 768, 96, 576, device=dev, dtype=torch.bfloat16)
    for _ in range(2):
        pe(X, steps, True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t0 = time.time()
    for _ in range(5):
        pe(X, steps, True)
    torch.cuda.synchronize()
    res["coste"][f"gram_ns{steps}"] = dict(ms=round((time.time() - t0) / 5 * 1000, 1),
                                           pico_extra_gb=round((torch.cuda.max_memory_allocated() - base) / 1e9, 2))
    print(steps, res["coste"][f"gram_ns{steps}"], flush=True)
    del X
    torch.cuda.empty_cache()

res["ok"] = ok
open(sys.argv[2], "w").write(json.dumps(res, indent=1) + "\n")
print("PRUEBA_GRAM", "OK" if ok else "FALLO", json.dumps(res["coste"]), flush=True)
sys.exit(0 if ok else 1)
