"""Positive associations inside documents of the ordered training prefix.

Collect distinct-token co-occurrences in windows of up to 200 targets.
Condition the null count on the eight training strata and three bins of
window size. The estimator is symmetric. Keep one triangle in the model.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile

import numpy as np
import torch

V = 16_384
G = 24
SIZE = V * (V+1) // 2
KEY = "topic_strength"
# One conservative allocation for the deployment index. Per ordered pair
# there are two length-24 products (96 FLOPs) and fewer than 32 scalar
# operations, including the logarithm, shrinkage and quantization. Reserve
# 192 per pair and 64 per (stratum, token), rounded up to 64 GFLOPs.
BUDGET = 64_000_000_000
DATA = {
    "shard_0_tokens.uint16": "cad2cfd4540c490ec3bc729b6ffc3702910699b935aad0b147d9c7de1e6eaa47",
    "shard_0_lang.int8": "7d4d1a85d7f5d6c9c879480eda0955067781e834cd6090d14adda8c03c049e7c",
    "shard_0_wiki.uint8": "7c4e89b6ab8cdef6ce2dafd8a9945adcd3ed6337aefb2ffe51f9f71d579c4e58",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(occurrences, windows, cooccurrence):
    """Integer occurrences by stratum and triangular counts in ascending token order."""
    g, v = occurrences.shape
    require(0 < v <= V and g <= G and windows.shape == (g,), "Invalid marginal shape")
    require(cooccurrence.shape == (v,v) and not cooccurrence.diagonal().any(), "Invalid pair shape")
    require(not occurrences[:, :2].any() and not np.any(occurrences > windows[:, None]), "Invalid marginal")
    packed = np.zeros(v*(v+1)//2, dtype="u1")
    a = occurrences.astype(np.float64)
    b = a/windows.astype(np.float64).clip(min=1)[:, None]
    marginals = a.sum(0)
    for i in range(0, v, 128):
        stop = min(v, i+128)
        idx = slice(i, stop)
        count = cooccurrence[idx].astype(np.float64) + cooccurrence[:, idx].T
        require(not np.any(count > np.minimum(marginals[idx, None], marginals[None, :])), "Count bound")
        expected = (a[:, idx].T @ b + b[:, idx].T @ a)*.5
        raw = np.log((3.+count)/(3.+expected))
        score = raw*(count+expected)/(count+expected+9.)
        quant = np.rint(score*24.).clip(0, 120).astype("u1")
        quant[(count < 4) & (expected < 4)] = 0
        for row in range(i, stop):
            off = row*(row+1)//2
            packed[off:off+row] = quant[row-i, :row]
    return packed


def encode(path, rows):
    """Read the exact little-endian arrays written by asociar.cpp."""
    require(rows in (389600, 500000), "Unknown prefix")
    require(V*V*192 + V*G*64 < BUDGET, "Recompute cost bound")
    cut = G*(V+1)
    raw = np.memmap(path, mode="r", dtype="<u4")
    require(len(raw) == cut+V*V, "Length mismatch")
    windows = raw[:G]
    occurrences = raw[G:cut].reshape(G,V)
    counts = raw[cut:].reshape(V,V)
    packed = pack(occurrences, windows, counts)
    require(packed.shape == (SIZE,) and packed.max() <= 120, "Incorrect packing")
    info = dict(prefix=rows, windows=int(windows.sum()), incidences=int(occurrences.sum()),
                pairs=int(counts.sum()), positive=int(np.count_nonzero(packed)), elements=SIZE,
                inputs=DATA, flops=BUDGET, sha256=hashlib.sha256(packed).hexdigest())
    return torch.from_numpy(packed), info


def make(cache, rows):
    require(type(rows) is int and rows in (389600, 500000), "Training prefix")
    require(cache is not None, "Use --cache with the original training shard")
    files = [Path(cache)/k for k in DATA]
    require(all(sha(path) == DATA[path.name] for path in files), "Training corpus mismatch")
    builder = os.environ.get("MAREA_ASSOC_BUILDER")
    require(builder and Path(builder).is_file(), "Set MAREA_ASSOC_BUILDER to your build of asociar.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"counts.bin"
        sp.run([str(Path(builder).resolve()), *map(str, files), str(rows), str(path), "4"], check=True)
        return encode(path, rows)
