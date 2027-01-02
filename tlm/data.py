"""Verified Minigolfo shard and tokenizer, with zero-based half-open row slices."""
import hashlib
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD = "train-00000-of-00004.parquet"
SHARD_SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
CTX, ROWS, VAL_START = 1000, 500_000, 499_968


def verify_file(path, digest):
    with open(path, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if sha != digest:
        raise ValueError(f"Unexpected SHA-256 for {path}: {sha}")
    return Path(path)


def local_shard():
    if "TLM_SHARD" in os.environ:
        return Path(os.environ["TLM_SHARD"])
    # The reference checkout may already hold a copy of the exact same public shard.
    for root in (ROOT, ROOT.parent / "parametro-golfo"):
        for directory in ("datos", "datos/data"):
            path = root / directory / SHARD
            if path.is_file():
                return path
    return None


def get_shard(path=None):
    if path is None:
        path = local_shard()
    if path is None:
        path = hf_hub_download(DATASET, f"data/{SHARD}", repo_type="dataset", revision=REVISION)
    if Path(path).is_dir():
        path = Path(path) / SHARD
    return verify_file(path, SHARD_SHA)


def load_rows(path=None, start=0, stop=ROWS):
    if not 0 <= start < stop <= ROWS:
        raise ValueError("Invalid Minigolfo row range")
    parquet = pq.ParquetFile(get_shard(path))
    if parquet.metadata.num_rows != ROWS:
        raise ValueError("Wrong number of rows in shard")
    rows = np.empty((stop - start, CTX + 1), dtype=np.uint16)
    offset = 0
    for i in range(parquet.num_row_groups):
        end = offset + parquet.metadata.row_group(i).num_rows
        lo, hi = max(start, offset), min(stop, end)
        if lo < hi:
            table = parquet.read_row_group(i, columns=["tokens"]).slice(lo - offset, hi - lo)
            values = table.column("tokens").combine_chunks().flatten().to_numpy()
            rows[lo - start:hi - start] = values.reshape(-1, CTX + 1)
        if end >= stop:
            break
        offset = end
    return rows
