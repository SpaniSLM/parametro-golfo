"""Fresh prefix-only runs. No checkpoints, no exam, no abbreviated cooldown."""

import gc
import hashlib
import json
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from kan_v2 import train as anchor

from . import train as candidate
from .train import BATCH, DATA, OUT, SHA, T


def run(rows, module, peak, name, log):
    report = module.audit()
    total = report["steps"]
    torch.manual_seed(101)
    net = module.SplineLM(module.SplineConfig()).cuda()
    assert sum(p.numel() for p in net.parameters()) == report["params"]
    opt = module.Optim(net, peak) if peak else module.Optim(net)
    for block in net.blocks:
        block.compile(dynamic=False)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = mark = time.monotonic()
    history = []
    for i in range(1, 552):
        batch = torch.from_numpy(
            rows[(i - 1) * BATCH : i * BATCH].astype(np.int64)
        ).cuda()
        net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net(batch[:, :-1], targets=batch[:, 1:])
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scale = module.schedule(i, total) if peak else min(1.0, i / 200)
        opt.step(scale, 0.85 + 0.1 * min(1, i / 400))
        history.append(torch.stack([loss.detach(), grad]))
        if i % 50 == 0 or i == 551:
            data = torch.stack(history).cpu().numpy()
            assert np.isfinite(data).all()
            now = time.monotonic()
            line = {
                "name": name,
                "step": i,
                "flops": i * report["cost"],
                "loss": float(data[:, 0].mean()),
                "grad": float(data[:, 1].mean()),
                "max_grad": float(data[:, 1].max()),
                "clipped": int((data[:, 1] > 1).sum()),
                "tok_s": len(history) * BATCH * T / (now - mark),
                "seconds": now - start,
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                "gpu": torch.cuda.get_device_name(),
                "peak": peak,
            }
            print(json.dumps(line), file=log, flush=True)
            print(line, flush=True)
            history.clear()
            mark = now


if __name__ == "__main__":
    with DATA.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    col = next(
        pq.ParquetFile(DATA).iter_batches(batch_size=551 * BATCH, columns=["tokens"])
    ).column(0)
    assert len(col) == 551 * BATCH and np.all(col.value_lengths().to_numpy() == T + 1)
    rows = col.flatten().to_numpy().reshape(-1, T + 1)
    OUT.mkdir(parents=True)
    with (OUT / "log.jsonl").open("w") as log:
        for module, peak, name in [
            (anchor, None, "v2"),
            (candidate, 0.009, "low"),
            (candidate, 0.014, "high"),
        ]:
            run(rows, module, peak, name, log)
            gc.collect()
            torch.cuda.empty_cache()
