"""Frozen-checkpoint interventions. Only the first eight training rows are read."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM

from .train import OUT, SHA


@torch.inference_mode()
def main():
    data = Path("../parametro-golfo/datos/train-00000-of-00004.parquet")
    if not data.exists():
        data = Path("datos") / data.name
    with data.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    rows = torch.tensor(
        next(pq.ParquetFile(data).iter_batches(batch_size=8, columns=["tokens"]))
        .column(0)
        .to_pylist()
    )
    net = AutoModelForCausalLM.from_pretrained(
        OUT / "ck_100", trust_remote_code=True
    ).eval()
    baseline = [b.coeff.clone() for b in net.blocks]
    stats = []
    hooks = []

    def measure(block, args, output):
        z = output.float()
        stats.append(
            {
                "rms": z.square().mean().sqrt().item(),
                "over_inner": (z.abs() > 0.6).float().mean().item(),
                "over_three": (z.abs() > 3).float().mean().item(),
                "over_outer": (z.abs() > 1.5).float().mean().item(),
            }
        )

    for b in net.blocks:
        hooks.append(b.up.register_forward_hook(measure))

    def nll():
        return net(rows[:, :-1], targets=rows[:, 1:]).item()

    result = {"learned": nll()}
    for h in hooks:
        h.remove()
    for b in net.blocks:
        b.coeff[7:].zero_()
    result["remove_pm3"] = nll()
    for b in net.blocks:
        b.coeff[3:].zero_()
    result["remove_outer_six_knots"] = nll()
    for b in net.blocks:
        b.coeff.zero_()
        b.coeff[1].fill_(1)
    result["reset_relu_squared"] = nll()
    for i, b in enumerate(net.blocks):
        b.coeff.copy_(baseline[(i + 1) % len(baseline)])
    result["rotate_layers"] = nll()
    assert len(stats) == len(net.blocks)
    report = {
        "train_rows": [0, 7],
        "nats_per_token": result,
        "ffn_input_by_layer": stats,
    }
    print(report)
    (OUT.parent / "interventions.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
