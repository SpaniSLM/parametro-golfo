# Salida de un corte en las 2 filas de entreno de filas_e5f.py, una a una:
#   python identidad_e5f.py CORTE SALIDA.pt
# Con el parche apagado (sin e5f_frases_slots) la salida debe ser la de la #329.
import sys

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from filas_e5f import filas  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
x = filas()
m = AutoModelForCausalLM.from_pretrained(sys.argv[1], trust_remote_code=True, dtype=torch.float32).cuda().eval()
with torch.no_grad():
    lp = torch.cat([m(torch.from_numpy(x[i:i + 1]).cuda()).logits.float().cpu() for i in range(2)])
torch.save(lp, sys.argv[2])
print("GUARDADO", sys.argv[1], tuple(lp.shape), float(lp.logsumexp(-1).abs().max()))
