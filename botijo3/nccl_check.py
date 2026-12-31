"""Comprueba en segundos que las dos GPUs pueden sumar tensores entre sí (NCCL)."""
import os

import torch
import torch.distributed as dist

dist.init_process_group("nccl")
rank = dist.get_rank()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
x = torch.full((64*2**20,), float(rank + 1), device="cuda")
for _ in range(3):  # 1 + 2 = 3, luego 6 y 12
    dist.all_reduce(x)
torch.cuda.synchronize()
if rank == 0:
    print("NCCL ok" if torch.allclose(x[:10], torch.full((10,), 12.0, device="cuda")) else f"NCCL mal: {x[:3]}")
dist.destroy_process_group()
