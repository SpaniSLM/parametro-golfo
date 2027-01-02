"""Independently rebuild and compare the integer tables inherited from #246/#255.

The training and inference pipeline loads the published tensors directly. This
optional audit detects different rows, hash functions or frequency thresholds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from recipe import (
    CACHE,
    CUTS,
    OUTPUT,
    REVISION,
    SPLITS,
    WINDOW,
    source_files,
    training_file,
)
from safetensors import safe_open

P_U64 = np.uint64(0x9E3779B97F4A7C15)
LOW_U64 = np.uint64((1 << 14) - 1)
SIGN_U64 = np.uint64(1 << 63)
MINC = 2
MAX_DISTINCT_ROWS = 500_000


def _mix64_np(h: np.ndarray) -> np.ndarray:
    h = h ^ (h >> np.uint64(30))
    h = h * np.uint64(0xBF58476D1CE4E5B9)
    h = h ^ (h >> np.uint64(27))
    h = h * np.uint64(0x94D049BB133111EB)
    return h ^ (h >> np.uint64(31))


def _hash_ctx_np(x: np.ndarray, order: int) -> np.ndarray:
    seq_l = x.shape[1]
    h = np.full((x.shape[0], seq_l - order), np.uint64(order), dtype=np.uint64)
    for k in range(order):
        h = h * P_U64 + x[:, k : seq_l - order + k] + np.uint64(1)
    return _mix64_np(h) & ~LOW_U64


def _count_pairs(keys: np.ndarray, chunk_size: int = 2_000_000):
    """Sort once. Count in bounded chunks without cutting any context in half.

    The denominator B counts all its occurrences, including the continuations
    with frequency 1 that do not contribute to retained mass S.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    keys.sort()
    chunks = []
    start = 0
    while start < keys.size:
        last_key = keys[min(start + chunk_size, keys.size) - 1] | LOW_U64
        end = int(keys.searchsorted(last_key, side="right"))
        part = keys[start:end]
        start = end
        starts = np.concatenate(([0], np.flatnonzero(part[1:] != part[:-1]) + 1))
        counts = np.diff(starts, append=len(part))
        keep = counts >= MINC
        if not keep.any():
            continue
        pk = part[starts[keep]]
        pn = counts[keep].astype(np.uint32)
        hi = pk & ~LOW_U64
        first = np.concatenate(([0], np.flatnonzero(hi[1:] != hi[:-1]) + 1))
        ck = hi[first]
        cs = np.add.reduceat(pn, first, dtype=np.uint32)
        cb = part.searchsorted(ck | LOW_U64, side="right") - part.searchsorted(ck)
        chunks.append((ck, cb.astype(np.uint32), cs, pk, pn))
    if not chunks:
        return tuple(np.empty(0, dtype=d) for d in ("uint64", "uint32", "uint32", "uint64", "uint32"))
    return tuple(np.concatenate(cols) for cols in zip(*chunks))


def build_ngram_tables(
    tok_mm: np.ndarray,
    num_rows: int,
    out_dir: Path,
    cmin: int = 3,
    cmax: int = 7,
) -> Path:
    """Build sorted exact count tables for orders [cmin..cmax] on rows [0, num_rows)."""
    if not 0 < num_rows <= min(MAX_DISTINCT_ROWS, len(tok_mm)):
        raise ValueError(f"Invalid table row count: {num_rows}")
    if not 1 <= cmin <= cmax < tok_mm.shape[1]:
        raise ValueError("Invalid n-gram orders for the input row width")
    out_dir.mkdir(parents=True, exist_ok=True)
    orders = list(range(cmin, cmax + 1))
    info = {"num_rows": int(num_rows), "orders": orders, "minc": MINC, "entries": {}}
    t0 = time.monotonic()

    for order in orders:
        seq_l = tok_mm.shape[1]
        n_pos = num_rows * (seq_l - order)
        keys = np.empty(n_pos, dtype=np.uint64)
        offset = 0
        for r0 in range(0, num_rows, 4_096):
            x = np.asarray(tok_mm[r0 : min(num_rows, r0 + 4_096)], dtype=np.uint64)
            if x.max() > LOW_U64:
                raise ValueError("The table format requires 14-bit token IDs")
            h = _hash_ctx_np(x, order)
            h |= x[:, order:]
            keys[offset : offset + h.size] = h.ravel()
            offset += h.size
        del h, x
        fk, fn, fs, pk, pn = _count_pairs(keys)
        del keys
        np.save(out_dir / f"par_{order}.npy", pk)
        np.save(out_dir / f"parn_{order}.npy", pn)
        np.save(out_dir / f"ctxf_{order}.npy", fk)
        np.save(out_dir / f"ctxfn_{order}.npy", fn)
        np.save(out_dir / f"ctxs_{order}.npy", fs)
        info["entries"][str(order)] = [int(fk.size), int(pk.size)]
        print(
            f"  order={order}: ctx={fk.size:,} pairs={pk.size:,} ({time.monotonic() - t0:.1f}s)", flush=True
        )
        del fk, fn, fs, pk, pn

    tmp = out_dir / "info.json.tmp"
    tmp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_dir / "info.json")
    return out_dir


def _load_table_buffers(
    table_dir: Path, orders: list[int]
) -> tuple[dict[str, torch.Tensor], dict[str, list[int]]]:
    bufs: dict[str, torch.Tensor] = {}
    sizes: dict[str, list[int]] = {}
    for o in orders:
        ck = (np.load(table_dir / f"ctxf_{o}.npy") ^ SIGN_U64).view(np.int64)
        cb = np.load(table_dir / f"ctxfn_{o}.npy").astype(np.int32)
        cs = np.load(table_dir / f"ctxs_{o}.npy").astype(np.int32)
        pk = (np.load(table_dir / f"par_{o}.npy") ^ SIGN_U64).view(np.int64)
        pa = np.load(table_dir / f"parn_{o}.npy").astype(np.int32)
        bufs[f"ng_ck{o}"] = torch.from_numpy(ck)
        bufs[f"ng_cb{o}"] = torch.from_numpy(cb)
        bufs[f"ng_cs{o}"] = torch.from_numpy(np.minimum(cs, cb))
        bufs[f"ng_pk{o}"] = torch.from_numpy(pk)
        bufs[f"ng_pa{o}"] = torch.from_numpy(pa)
        sizes[str(o)] = [int(ck.size), int(pk.size)]
    return bufs, sizes


def verify_tables(cut: str, cache: Path) -> dict:
    import pyarrow.parquet as pq

    n_rows = SPLITS[cut][0]
    _, checkpoint = source_files(cache, cut)
    # Stream exactly the prefix needed by this cut.
    source = pq.ParquetFile(training_file(cache))
    tokens = np.empty((n_rows, WINDOW + 1), dtype=np.uint16)
    pos = 0
    for part in source.iter_batches(batch_size=4096, columns=["tokens"], use_threads=False):
        n = min(len(part), n_rows - pos)
        arr = part.column(0).flatten().to_numpy().reshape(len(part), WINDOW + 1)[:n]
        if arr.min() < 0 or arr.max() >= 16_384:
            raise ValueError("Invalid token IDs")
        tokens[pos : pos + n] = arr
        pos += n
        if pos == n_rows:
            break
    if pos != n_rows:
        raise ValueError("Truncated training shard")
    out = cache / "ngram_tables" / f"R{n_rows}"
    build_ngram_tables(tokens, n_rows, out)
    del tokens
    checked = {}
    with safe_open(str(checkpoint), framework="pt", device="cpu") as src:
        for o in range(3, 8):
            tensors, _ = _load_table_buffers(out, [o])
            for name, value in tensors.items():
                reference = src.get_tensor(name)
                if reference.dtype != value.dtype or not torch.equal(reference, value):
                    raise ValueError(f"{cut}: table mismatch for {name}")
                checked[name] = {
                    "n": value.numel(),
                    "sha256": hashlib.sha256(memoryview(value.numpy())).hexdigest(),
                }
            del tensors, reference, value
    return {
        "revision": REVISION,
        "cut": cut,
        "rows": n_rows,
        "numel": sum(item["n"] for item in checked.values()),
        "tensors": checked,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=CUTS, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = verify_tables(args.cut, args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"tables_{args.cut}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['numel']:,} identical entries, {path}")
