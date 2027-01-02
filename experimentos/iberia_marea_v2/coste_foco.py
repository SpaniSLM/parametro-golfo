"""Conservative accounting for a single pass through the frozen reader.

The counter sees actual fixed-shape evaluation, including padding in the
expert dispatch, square attention, 160 vocabulary projections into or from
nine classes, comparisons between alternatives, and the backward of Focus.
The integer index construction is reported separately from floating point.
"""
from pathlib import Path
import argparse
import copy
import inspect
import json
import time

import torch
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoModelForCausalLM

from foco import Focus, focus_inputs
from formas import populate
from vocabulario import sha


ROWS = 3456
BATCH = 2
SEED = 103
PER_ROW = 500_000_000_000
CAP = 300_000_000_000_000_000


def load_net(folder):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = AutoModelForCausalLM.from_pretrained(folder.resolve(), local_files_only=True,
                trust_remote_code=True, dtype=torch.float32).eval().requires_grad_(False)
    mod = inspect.getmodule(type(net))
    cfg = net.config
    if (type(net).__name__ != "IberiaMareaLector" or cfg.memory_rows != 500000 or
        cfg.max_position_embeddings != 1000 or cfg.lexical_profile != "low_r0.4"
        or sha(Path(mod.__file__)) != sha(folder/"modeling_marea.py")):
        raise ValueError("Invalid frozen model")
    return net, mod


@torch.no_grad()
def extract(mod, net, focus, x):
    parts = net.row_distribution(x, False)
    lex = {k: getattr(net, k) for k in net.config.lexical_shapes}
    q = mod.read_text(x, parts, lex, net.config.lexical_profile)
    if "older_keys" in lex:
        q = mod.recall_older(x, q, lex, net.config.memory_rows)
    batch = focus_inputs(net, focus, x, parts, q)
    return batch, q[0]


def evaluate(focus, batch, q, y):
    """Use y solely to evaluate a proper likelihood, never to select a candidate."""
    before = q.gather(-1, y[:, None]).squeeze(-1)
    lp = focus(*batch)
    hits = batch[0].eq(y[:, None])
    after = before + torch.where(hits, lp - batch[1], 0.).sum(-1)
    return -before.sum(), -after.sum()


def validate_budget(summary, params, count):
    if count > PER_ROW - 150_000_000_000:
        raise ValueError("Less than 150 GFLOPs per row for all non-counted operations")
    budget = summary["budget_run"]
    nactive = budget["parametros"]["activos"] + params
    total = summary["tokens"] + ROWS * 1000
    blend = 3 * budget["parametros"]["totales"]
    operational = summary["flops"] + blend + ROWS * PER_ROW
    active = 6 * nactive * total
    charge = max(operational, active)
    if charge > CAP or summary["flops"] != budget["flops_reported"]:
        raise ValueError("Invalid computation budget")
    # Earlier checkpoints are evaluated unchanged. Check their percentages
    # after adding the continuation to the declared compute.
    fractions = {ck: 100. * (n * 1000 / summary["tokens"]) * summary["flops"] / charge
                 for ck, n in summary["cortes"].items() if ck != "ck_100"}
    if any(round(z) != int(ck[-3:]) for ck, z in fractions.items()):
        raise ValueError("Checkpoints no longer correspond to the same rounded percentages")
    return dict(training_rows=ROWS, batch=BATCH, parameters=params, per_row_count=count,
                per_row_charged=PER_ROW, per_row_reserve=PER_ROW-count,
                extra=PER_ROW*ROWS, parent_flops=summary["flops"], interpolation=blend, active=nactive,
                total_tokens=total, flops_6nd_active=active,
                operational=operational, flops=charge, rounded_cuts=fractions)


def audit(folder, summary, device):
    start = time.monotonic()
    net, mod = load_net(folder)
    net.to(device)
    torch.manual_seed(SEED)
    focus = populate(Focus(), folder/"tokenizer.json").to(device)
    # No training data. The row is artificial. All 32 candidates and a
    # nontrivial output gradient are exercised inside the counter.
    nn = sum(p.numel() for p in focus.parameters())
    gen = torch.Generator(device=device).manual_seed(7)
    x = torch.randint(2, 16384, (1, 1000), generator=gen, device=device)
    x[:, ::641] = 1
    ema = copy.deepcopy(focus).requires_grad_(False)
    with FlopCounterMode(display=False) as mode:
        args, q = extract(mod, net, focus, x)
        a, estimate = evaluate(ema, args, q, args[0][:, 0])
        _, b = evaluate(focus, args, q, args[0][:, 0])
        b.backward()
    if not torch.equal(a, estimate) or not torch.equal(a, b.detach()) or not torch.isfinite(b).item():
        raise ValueError("Incorrect initialization")
    cost = int(mode.get_total_flops())
    ops = {str(k): int(v) for k,v in mode.get_flop_counts()["Global"].items()}
    report = validate_budget(summary, nn, cost)
    report.update(products=ops, reader_sha=sha(folder/"modeling_marea.py"),
                  control_seconds=round(time.monotonic()-start, 3))
    if device.startswith("cuda"):
        report["peak_bytes"] = int(torch.cuda.max_memory_allocated())
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    result = audit(a.model, json.loads(a.summary.read_text(encoding="utf-8")), a.device)
    print(json.dumps(result, indent=2))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
