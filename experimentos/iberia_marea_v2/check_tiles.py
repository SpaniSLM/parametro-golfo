"""Independent check of the segmented-attention allowance from ordered token rows.

Count live blocks by traversing the key dimension, rather than the queries
as in flops_audit_w7.py. Do not run any model or access the evaluation set.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import hashlib

import numpy as np


FWD = ((128, 128), (128, 64), (64, 128), (64, 256))
BWD = ((128, 128), (64, 128))
LIMIT = 3 * 10**17


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def block_cells(length, q, k):
    """First unmasked query for a key tile is at the tile's left edge."""
    query_blocks = (length + q - 1) // q
    touched = sum(query_blocks - left // q for left in range(0, length, k))
    return touched * q * k


def check(tokens, budget):
    seq = budget["seq_len"]
    rows = budget["tokens"] // seq
    per = budget["micro"]
    ensure(seq == 1000 and tokens.shape == (500000, seq + 1), "expected official packed rows")
    ensure(rows * seq == budget["tokens"] and rows % per == 0, "partial batch")
    hist = np.zeros(seq+1, dtype=np.int64)
    peak = 0
    for start in range(0, rows, per*256):
        count = min(rows - start, per*256)
        ids = np.arange(start, start + count) % len(tokens)
        # Find document starts only at columns 1:1000. Surround every row
        # with two endpoints, producing a zero gap at each row boundary.
        eos = tokens[ids, 1:seq] == 1
        counts = (eos.sum(1)+1).reshape(-1, per).sum(1)
        peak = max(peak, int(max(counts)))
        endpoints = np.ones((count, seq+1), dtype=bool)
        endpoints[:, 1:seq] = eos
        r, c = np.where(endpoints)
        lengths = np.diff(r*seq + c)
        ensure((lengths == 0).sum() == count-1, "wrong boundary count")
        hist += np.bincount(lengths[lengths > 0], minlength=seq+1)
    sizes = {i:int(n) for i,n in enumerate(hist) if n}
    def total(fn):
        return sum(n*fn(i) for i,n in sizes.items())
    def charge(shapes):
        return total(lambda i: max(block_cells(i, q, k) for q,k in shapes))
    stats = dict(segments=sum(sizes.values()), max_per_micro=peak, rows=rows,
                 tokens=total(lambda i:i), pairs=total(lambda i:i*(i+1)//2),
                 pairs_dense=total(lambda i:i*i), pairs_unsplit=rows*seq*seq,
                 pairs_tiled128=charge([(128,128)]), pairs_tiled256=charge([(256,256)]),
                 pairs_fwd_bound=charge(FWD), pairs_bwd_bound=charge(BWD))
    ensure(stats == budget["segments"], "segment counts differ")
    scale = 18 * 6 * 64
    other = budget["flops_extended_square"] - 12 * scale * rows * seq * seq
    charge_total = other + scale*(4*stats["pairs_fwd_bound"] + 10*stats["pairs_bwd_bound"])
    ensure(charge_total == budget["flops_extended_kernel_bound"], "kernel bound differs")
    param = budget["parametros"]
    sixnd = 6 * param["activos"] * stats["tokens"]
    ensure(sixnd == budget["flops_6nd_active"], "different 6ND")
    declared = max(charge_total, sixnd)
    ensure(declared == budget["flops_reported"], "invalid reported FLOPs")
    cost = declared + 3 * param["totales"]
    ensure(cost <= LIMIT, "over budget after final parameter interpolation")
    return dict(segments=sum(sizes.values()), rows=rows, max_per_micro=peak,
                flops_bound=charge_total, total=cost, remaining=LIMIT-cost)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", required=True, type=Path)
    p.add_argument("recipes", type=Path, nargs="+")
    a = p.parse_args()
    with a.tokens.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    tok = np.memmap(a.tokens, mode="r", dtype="<u2").reshape(-1,1001)
    for recipe in a.recipes:
        data = json.loads(recipe.read_text(encoding="utf-8-sig"))
        if "budget_run" in data:
            ensure(digest == data["tokens_sha256"], "training rows do not match")
            cfg = data["config"]
            ensure((cfg["num_hidden_layers"],cfg["attn_dim"],cfg["head_dim"]) == (18,384,64),
                   "invalid model dimensions")
        result = check(tok, data.get("budget_run", data))
        print(recipe.name, json.dumps(result, sort_keys=True), flush=True)
