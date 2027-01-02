"""FLOPs de un corte en las 2 filas de entreno de filas_e5f.py, una a una, con torch.utils.flop_counter.FlopCounterMode
en GPU FP32. Antes, una llamada de calentamiento de 16 tokens sintéticos (Marea rellena cada fila a 1.000 tokens en cada
ruta, así que también cuesta una fila), que en E5F construye el índice de frases: hash, ordenación y comparaciones con
enteros, que no son FLOPs.

Uso: python flops_e5f.py CORTE SALIDA.json
"""
import json
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoModelForCausalLM

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from filas_e5f import FILAS, filas  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
ck, salida = sys.argv[1], sys.argv[2]
x = torch.from_numpy(filas()).cuda()
m = AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True, dtype=torch.float32).cuda().eval()


def flops(inp):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(input_ids=inp)
    return int(fc.get_total_flops())


g = torch.Generator().manual_seed(7)
with torch.no_grad():
    calentamiento = flops(torch.randint(2, 16384, (1, 16), generator=g).cuda())
res = {"ck": ck, "calentamiento_16": calentamiento,
       f"fila_{FILAS[0]}": flops(x[0:1]), f"fila_{FILAS[1]}": flops(x[1:2])}
open(salida, "w").write(json.dumps(res, indent=1) + "\n")
print("FLOPS", json.dumps(res), flush=True)
