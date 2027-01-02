# SPDX-License-Identifier: Apache-2.0
"""Verified sequential training prefixes. Adapted from the Golfo MoE verified parquet reader."""

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, try_to_load_from_cache

from .budget import ROOT

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
EXTRA_SHAS = (
    "5245348d055dec3adbf7cadacd0bdfcdd2fb10540199445fef756f55de42087a",
    "b98679d00b9703affa381d80e31a738f94112782619ec86282370cdb29259db7",
)
LANGS = ("es", "ca", "gl", "eu")
ROWS = 500_000
WIDTH = 1001


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def shard_path(data_dir=None, index=0):
    name = f"train-{index:05d}-of-00004.parquet"
    relative = f"data/{name}"
    roots = [Path(data_dir)] if data_dir else [ROOT / "datos"]
    roots.extend((ROOT / ".hf", Path.home() / ".hf"))
    for root in roots:
        for path in (root / name, root / relative):
            if path.is_file():
                return path
        for hub in (root, root / "hub", root / ".hf/hub"):
            if hub.is_dir():
                path = try_to_load_from_cache(
                    DATASET, relative, repo_type="dataset", revision=REVISION, cache_dir=hub
                )
                if isinstance(path, str):
                    return Path(path)
    path = try_to_load_from_cache(DATASET, relative, repo_type="dataset", revision=REVISION)
    if isinstance(path, str):
        return Path(path)
    return Path(hf_hub_download(DATASET, relative, repo_type="dataset", revision=REVISION))


def _tokens(batch):
    col = batch.column("tokens")
    if col.null_count or not np.all(col.value_lengths().to_numpy() == WIDTH):
        raise ValueError("Invalid row length")
    flat = col.flatten()
    if flat.null_count:
        raise ValueError("Null token ID")
    values = flat.to_numpy()
    if values.dtype.kind not in "iu" or values.min() < 0 or values.max() >= 16384:
        raise ValueError("Invalid token ID")
    return values.astype("<u2", copy=False)


def _metadata(batch):
    # The pinned shard uses lang={es,ca,gl,eu} and source={web,wiki}.
    lang, source = batch.column("lang"), batch.column("source")
    codes = pc.index_in(lang, value_set=pa.array(LANGS))
    if codes.null_count or source.null_count:
        raise ValueError("Unknown language or missing source")
    wiki = pc.match_substring(source, "wiki", ignore_case=True)
    return np.column_stack((codes.to_numpy(), wiki.to_numpy(zero_copy_only=False))).astype("u1")


def _verified_map(source, target, dtype, width, columns, convert):
    checksum = target.with_suffix(".sha256")
    size = ROWS * width * np.dtype(dtype).itemsize
    if not (target.is_file() and target.stat().st_size == size and checksum.is_file()
            and digest(target).encode() == checksum.read_bytes().strip()):
        parquet = pq.ParquetFile(source)
        if parquet.metadata.num_rows != ROWS or not set(columns) <= set(parquet.schema_arrow.names):
            raise ValueError(f"Expected {ROWS} rows and columns {columns}")
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            raw = Path(tmp) / "rows"
            with raw.open("wb") as stream:
                for batch in parquet.iter_batches(batch_size=8192, columns=columns):
                    convert(batch).tofile(stream)
            if raw.stat().st_size != size:
                raise ValueError("Unexpected shard size")
            stamp = Path(tmp) / "sha"
            stamp.write_text(digest(raw))
            os.replace(raw, target)
            os.replace(stamp, checksum)
    return np.memmap(target, mode="r", dtype=dtype, shape=(ROWS, width))


def mmap_shard(data_dir, cache, index=0, need_meta=False):
    source = shard_path(data_dir, index)
    sha = (SHA, *EXTRA_SHAS)[index]
    if digest(source) != sha:
        raise ValueError(f"SHA-256 mismatch: {source}")
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    tokens = _verified_map(source, cache / f"{sha}.u16", "<u2", WIDTH, ["tokens"], _tokens)
    if not need_meta:
        return tokens
    meta = _verified_map(source, cache / f"{sha}.meta.u8", "u1", 2, ["lang", "source"], _metadata)
    return tokens, meta


class Prefix:
    def __init__(self, rows, data_dir, cache, need_meta=False):
        if not 1 <= rows <= ROWS * (1 + len(EXTRA_SHAS)):
            raise ValueError("Unsupported prefix length")
        self.rows = rows
        self.shards, self.meta = [], []
        for i in range((rows + ROWS - 1) // ROWS):
            shard = mmap_shard(data_dir, cache, i, need_meta)
            if need_meta:
                shard, meta = shard
                self.meta.append(meta)
            self.shards.append(shard)
        self.data = self.shards[0]  # Wave-1 read-only view.

    def _slice(self, shards, start, end):
        if not 0 <= start < end <= self.rows:
            raise IndexError("Batch outside requested prefix")
        parts = []
        while start < end:
            index, offset = divmod(start, ROWS)
            n = min(end - start, ROWS - offset)
            parts.append(shards[index][offset:offset + n])
            start += n
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def batch(self, start, end):
        return self._slice(self.shards, start, end).astype(np.int64)

    def meta_batch(self, start, end):
        if not self.meta:
            raise ValueError("Metadata was not requested")
        return self._slice(self.meta, start, end)


def compute_prefix_weights(meta, ess_floor=0.88, wiki_boost=1.35, target_shares=(0.4, 0.2, 0.2, 0.2)):
    """Normalize on the entire planned prefix, including when stopping early."""
    meta = np.asarray(meta)
    target = np.asarray(target_shares, dtype=np.float64)
    if (meta.ndim != 2 or meta.shape[1] != 2 or not len(meta) or meta.dtype.kind not in "iu"
            or np.any(meta < 0) or meta[:, 0].max() >= 4 or meta[:, 1].max() > 1):
        raise ValueError("Expected (language ID, wiki flag) rows")
    if (not 0 < ess_floor <= 1 or not 0 < wiki_boost < np.inf or target.shape != (4,)
            or not np.isfinite(target).all() or target.min() <= 0):
        raise ValueError("Invalid weighting parameters")
    if ess_floor == 1:
        return np.ones(len(meta))
    lang, wiki = meta.T
    shares = np.bincount(lang.astype(np.intp, copy=False), minlength=4) / len(lang)
    raw = np.sqrt(target[lang] / shares[lang]) * np.where(wiki, wiki_boost, 1.0)
    raw /= raw.mean()
    if 1 / np.mean(raw**2) < ess_floor:
        alpha = np.sqrt((1 / ess_floor - 1) / raw.var())
        # Round toward uniform if the exact boundary falls below the floor in float64.
        delta = raw - 1
        raw = 1 + alpha * delta
        if 1 / np.mean(raw**2) < ess_floor:
            raw = 1 + alpha * (1 - 32 * np.finfo(float).eps) * delta
    return raw
