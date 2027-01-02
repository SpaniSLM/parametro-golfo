import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import PreTrainedTokenizerFast

from .audit import BATCH, LIMIT, NS, T, audit
from .model import SplineConfig, SplineLM, spline

OUT = Path("resultados/kan_v3/s101")
DATA = Path("datos/train-00000-of-00004.parquet")
SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"


def polar(g):
    x = g.bfloat16()
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    x = x / (x.float().norm(dim=(-2, -1), keepdim=True) + 1e-7).to(x.dtype)
    for _ in range(NS):
        a = x @ x.mT
        b = -4.775 * a + 2.0315 * (a @ a)
        x = 3.4445 * x + b @ x
    return x.mT if transpose else x


PEAK = 0.014


def schedule(i, total):
    return min(1.0, i / 75, 0.015 + 0.985 * (total - i) / (0.6 * total))


class Optim:
    def __init__(self, net, peak=PEAK):
        self.peak = peak
        self.variance = []
        self.groups = []
        for name in ("qkv", "out", "up", "down"):
            params = [getattr(b, name).weight for b in net.blocks]
            self.groups.append((params, torch.zeros_like(torch.stack(params)).detach()))
            rows = params[0].shape[0]
            self.variance.append(params[0].new_zeros(len(params), rows, 1))
        self.adam = torch.optim.AdamW(
            [
                {"params": [net.pairs.weight], "peak": 0.003, "weight_decay": 0.05},
                {
                    "params": [
                        net.lex.weight,
                        net.pointer.weight,
                        *net.gate.parameters(),
                        *net.router.parameters(),
                        net.temp,
                    ],
                    "peak": 0.002,
                    "weight_decay": 0.05,
                },
                {"params": [net.readout.weight], "peak": 0.003, "weight_decay": 0.05},
                {"params": [net.emb.weight], "peak": 0.008, "weight_decay": 0.05},
                {
                    "params": [b.coeff for b in net.blocks],
                    "peak": 0.003,
                    "weight_decay": 0.0,
                },
                {
                    "params": [net.final.weight]
                    + [b.local for b in net.blocks]
                    + [b.skip for b in net.blocks]
                    + [b.mix for b in net.blocks[1:]]
                    + [b.gain for b in net.blocks],
                    "peak": 0.008,
                    "weight_decay": 0.0,
                },
            ],
            betas=(0.9, 0.95),
            fused=True,
        )

    @torch.no_grad()
    def step(self, scale, momentum):
        for j, (params, buf) in enumerate(self.groups):
            grad = torch.stack([p.grad for p in params])
            buf.lerp_(grad, 1 - momentum)
            raw = grad.lerp_(buf, momentum)
            split = raw.reshape(-1, raw.size(-1), raw.size(-1)) if j == 0 else raw
            u = polar(split).float()
            v = self.variance[j].view(*u.shape[:2], 1)
            energy = u.square().mean(-1, keepdim=True)
            v.lerp_(energy, 0.05)
            u.mul_((v + 1e-12).rsqrt())
            u.mul_(
                (
                    energy.sum(-2, keepdim=True)
                    / (u.square().mean(-1, keepdim=True).sum(-2, keepdim=True) + 1e-12)
                ).sqrt()
            )
            lr = self.peak * scale * math.sqrt(max(1, u.size(-2) / u.size(-1)))
            w = torch.stack(params)
            update = u.view_as(w)
            update.add_(torch.where(w * update > 0, w, 0.0), alpha=0.05)
            torch._foreach_add_(params, list(update.unbind()), alpha=-lr)
        for group in self.adam.param_groups:
            group["lr"] = scale * group["peak"]
        self.adam.step()


def save(net, path):
    net.save_pretrained(path)
    PreTrainedTokenizerFast(
        tokenizer_file="tokenizer/spanislm-16k-baseline/tokenizer.json",
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(path)


@torch.no_grad()
def diagnostic(net):
    c = torch.cat([b.coeff.cpu() for b in net.blocks], dim=1)
    grid = torch.linspace(-4, 4, 81)[:, None]
    delta = spline(grid, c) - grid.relu().square()
    return {
        "layer_rmse": delta.reshape(81, len(net.blocks), -1)
        .square()
        .mean((0, 2))
        .sqrt()
        .tolist(),
        "extra_knot_rmse": (
            spline(grid, c) - spline(grid, torch.cat([c[:3], torch.zeros_like(c[3:])]))
        )
        .square()
        .mean()
        .sqrt()
        .item(),
        "mean": c.mean(1).tolist(),
        "std": c.std(1).tolist(),
        "abs_max": c.abs().amax(1).tolist(),
        "curve_rmse": delta.square().mean().sqrt().item(),
        "sample_curves": spline(grid, c[:, :: net.config.hidden]).T.tolist(),
    }


def main():
    report = audit()
    print(report, flush=True)
    with DATA.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    col = pq.read_table(DATA, columns=["tokens"]).column(0).combine_chunks()
    assert len(col) == 500000 and np.all(col.value_lengths().to_numpy() == T + 1)
    rows = col.flatten().to_numpy().reshape(-1, T + 1)
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "audit.json").write_text(json.dumps(report, indent=2))
    torch.manual_seed(101)
    net = SplineLM(SplineConfig()).cuda()
    assert sum(p.numel() for p in net.parameters()) == report["params"]
    opt = Optim(net)
    for block in net.blocks:
        block.compile(dynamic=False)
    total = report["steps"]
    cuts = {v: k for k, v in report["cuts"].items()}
    start = mark = time.monotonic()
    window = torch.zeros((), device="cuda")
    last = 0
    with (OUT / "log.jsonl").open("w") as log:
        for i in range(1, total + 1):
            if i * report["cost"] > LIMIT or i * BATCH > 500000:
                raise RuntimeError("budget")
            batch = torch.from_numpy(
                rows[(i - 1) * BATCH : i * BATCH].astype(np.int64)
            ).cuda()
            net.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = net(batch[:, :-1], targets=batch[:, 1:])
            loss.backward()

            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scale = schedule(i, total)
            opt.step(scale, 0.85 + 0.1 * min(1, i / 400))
            window += loss.detach()
            if i % 50 == 0 or i in cuts or i in (1, 5, 20):
                mean = window.item() / (i - last)
                if not math.isfinite(mean + grad.item()):
                    raise ValueError("nonfinite")
                now = time.monotonic()
                line = {
                    "step": i,
                    "tokens": i * BATCH * T,
                    "loss": mean,
                    "grad": grad.item(),
                    "scale": scale,
                    "tok_s": round((i - last) * BATCH * T / (now - mark)),
                    "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                }
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
                mark, last = now, i
                window.zero_()
            if i in cuts:
                tmp = OUT / ("." + cuts[i])
                save(net, tmp)
                (tmp / "curves.json").write_text(json.dumps(diagnostic(net)))
                tmp.rename(OUT / cuts[i])
    seconds = time.monotonic() - start
    summary = dict(
        **report,
        seconds=seconds,
        gpu_hours=seconds / 3600,
        tok_s=report["tokens"] / seconds,
        gpu=torch.cuda.get_device_name(),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        seed=101,
        torch=torch.__version__,
        dataset="rubenfb23/parametro-golfo-train",
        revision="afaac338583a34e7437504a26f2bfb12f7424285",
        sha256=SHA,
    )
    (OUT / "resumen.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
