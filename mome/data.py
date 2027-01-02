"""Read the pinned Minigolfo training prefix in physical Parquet order."""

import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD = "data/train-00000-of-00004.parquet"
SHA256 = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
MAX_ROWS, CTX = 500_000, 1000


def get_shard(data_dir=None):
    if data_dir is None:
        path = Path(hf_hub_download(DATASET, SHARD, revision=REVISION, repo_type="dataset"))
    else:
        path = Path(data_dir) / SHARD
        if not path.exists():
            path = Path(data_dir) / Path(SHARD).name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Incorrect training shard digest for {path}")
    return path


def load_rows(data_dir, count):
    if not 1 <= count <= MAX_ROWS:
        raise ValueError("Invalid training prefix")
    source = pq.ParquetFile(get_shard(data_dir))
    if source.metadata.num_rows != MAX_ROWS:
        raise ValueError("Unexpected shard size")
    rows = np.empty((count, CTX + 1), dtype=np.uint16)
    offset = 0
    for batch in source.iter_batches(batch_size=min(count, 4096), columns=["tokens"]):
        n = min(count - offset, len(batch))
        col = batch.column(0).slice(0, n)
        if not np.all(col.value_lengths().to_numpy() == CTX + 1):
            raise ValueError("Incorrect training row length")
        rows[offset : offset + n] = col.flatten().to_numpy().reshape(n, CTX + 1)
        offset += n
        if offset == count:
            return rows
    raise ValueError("Incomplete shard")
