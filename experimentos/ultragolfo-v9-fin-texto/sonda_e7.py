"""Sonda de memoria: e7 sobre 4×1.000 tokens sintéticos (semilla 5). Fija el lote de los dos exámenes (x0 y e7): 4 si
el pico de memoria reservada queda por debajo de 40 GiB, y 1 si no.

Uso: python sonda_e7.py CORTE SALIDA.json
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM

g = torch.Generator().manual_seed(5)
x = torch.randint(2, 16384, (4, 1000), generator=g).cuda()
m = AutoModelForCausalLM.from_pretrained(sys.argv[1], trust_remote_code=True, dtype=torch.float32).cuda().eval()
with torch.no_grad():
    m(x[:1, :16])  # primera llamada: restore_prefix y tablas
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    m(x)
    torch.cuda.synchronize()
pico = torch.cuda.max_memory_reserved() / 2**30
res = {"ck": sys.argv[1], "clase": type(m).__name__, "gpu": torch.cuda.get_device_name(0),
       "memoria_total_GiB": torch.cuda.get_device_properties(0).total_memory / 2**30,
       "pico_reservado_GiB": pico, "pico_asignado_GiB": torch.cuda.max_memory_allocated() / 2**30,
       "lote": 4 if pico < 40 else 1}
open(sys.argv[2], "w").write(json.dumps(res, indent=1) + "\n")
print("SONDA", json.dumps(res), flush=True)
