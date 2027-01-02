"""FLOPs de una fila de 1.000 tokens de un corte de GolfoUltra, medidos con torch.utils.flop_counter.FlopCounterMode en
GPU FP32, después de una llamada de calentamiento de 16 tokens (que también se cobra como fila completa en las cuentas).
FlopCounterMode solo cuenta las operaciones que conoce (matmul, atención...); por eso las cuentas cobran cada pasada
a max(lo medido; la tarifa de cuentas_e7.py).

Uso: python flops_e7.py CORTE SALIDA.json
"""
import json
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoModelForCausalLM

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
ck, salida = sys.argv[1], sys.argv[2]
g = torch.Generator().manual_seed(7)
x = torch.randint(2, 16384, (1, 1000), generator=g).cuda()
m = AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True, dtype=torch.float32).cuda().eval()
with torch.no_grad():
    m(x[:, :16])
    with FlopCounterMode(display=False) as fc:
        m(x)
res = {"ck": ck, "clase": type(m).__name__, "fila": int(fc.get_total_flops())}
open(salida, "w").write(json.dumps(res, indent=1) + "\n")
print("FLOPS", json.dumps(res), flush=True)
