# SPDX-License-Identifier: Apache-2.0
"""Verified sequential reader adapted from Golfo MoE and MorfMoRE (FranciscoAndreo)."""

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, try_to_load_from_cache

from .budget import ROOT, decode_vocab

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
SHAS = (
    "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766",
    "5245348d055dec3adbf7cadacd0bdfcdd2fb10540199445fef756f55de42087a",
    "b98679d00b9703affa381d80e31a738f94112782619ec86282370cdb29259db7",
    "05645d7d2afe9f467242ebf4f2cdf2cbb3f4788e9776c73b170ffc4c84ef1de9",
)
VALIDATION = (1_960_000, 2_000_000)
SHARD0_VALIDATION = (460_000, 500_000)
SHARES = (.40, .20, .20, .20)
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


def byte_lengths():
    return np.array([0 if i < 2 else len(token.encode("utf-8", "surrogateescape"))
                     for i, token in enumerate(decode_vocab())], dtype=np.uint32)


def mmap_shard(data_dir, cache, index=0):
    source = shard_path(data_dir, index)
    sha = SHAS[index]
    if digest(source) != sha:
        raise ValueError(f"SHA-256 mismatch: {source}")
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    tokens = _verified_map(source, cache / f"{sha}.u16", "<u2", WIDTH, ["tokens"], _tokens)
    meta = _verified_map(source, cache / f"{sha}.meta.u8", "u1", 2, ["lang", "source"], _metadata)
    lengths = byte_lengths()

    def row_bytes(batch):
        values = _tokens(batch).reshape(-1, WIDTH)
        return lengths[values[:, 1:]].sum(axis=1, dtype="<u4")

    sizes = _verified_map(source, cache / f"{sha}.targets.u32", "<u4", 1, ["tokens"], row_bytes)
    return tokens, meta, sizes[:, 0]


class Prefix:
    """Monotonic training cursor over a fixed physical prefix, or a validation slice."""

    def __init__(self, total_rows, data_dir, cache, start=0, *, unique_rows=None):
        rows = total_rows
        unique = rows if unique_rows is None else unique_rows
        if not 0 <= start < unique <= min(rows, len(SHAS)*ROWS) or (start and unique != rows):
            raise ValueError("Invalid data slice")
        self.start, self.rows, self.unique_rows = start, rows, unique
        self.total_rows = rows
        self.filas_repetidas = max(0, rows - unique)
        self.shards = {i: mmap_shard(data_dir, cache, i)
                       for i in range(start // ROWS, (unique - 1) // ROWS + 1)}

    def position(self, global_row):
        if not self.start <= global_row < self.rows:
            raise IndexError("Cursor outside requested slice")
        epoch_idx, phys_row = divmod(global_row, self.unique_rows)
        return phys_row, epoch_idx

    @classmethod
    def validation(cls, data_dir, cache, max_rows=None, *, val_split=None, val_start=None, train_rows=0):
        if val_split is None:
            val_split = "shard0" if val_start is not None and val_start < ROWS else "legacy"
        if val_split not in ("shard0", "legacy"):
            raise ValueError("Invalid validation split")
        lower, end = SHARD0_VALIDATION if val_split == "shard0" else VALIDATION
        start = lower if val_start is None else val_start
        if not max(lower, train_rows) <= start < end:
            raise ValueError("Validation overlaps training or falls outside the reserved split")
        if max_rows is not None:
            if not 1 <= max_rows <= end - start:
                raise ValueError("Invalid proxy size")
            end = start + max_rows
        return cls(end, data_dir, cache, start=start)

    def _slice(self, column, start, end):
        if not self.start <= start < end <= self.rows:
            raise IndexError("Batch outside requested slice")
        parts = []
        while start < end:
            physical, _ = self.position(start)
            index, offset = divmod(physical, ROWS)
            n = min(end - start, ROWS - offset, self.unique_rows - physical)
            parts.append(self.shards[index][column][offset:offset + n])
            start += n
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def batch(self, start, end):
        return self._slice(0, start, end).astype(np.int64)

    def meta_batch(self, start, end):
        return self._slice(1, start, end)

    def bytes_batch(self, start, end):
        return self._slice(2, start, end)


def contract(raw, floor):
    r = raw / raw.mean()
    variance = r.var()
    factor = min(1., np.sqrt((1 / floor - 1) / variance)) if variance else 1.
    weights = 1 + factor * (r - 1)
    # Round towards uniform if the last FP64 reduction crossed the ESS boundary.
    if weights.mean()**2 / np.mean(weights**2) < floor:
        factor *= 1 - 32*np.finfo(np.float64).eps
        weights = 1 + factor * (r - 1)
    return weights, float(factor)


def compute_prefix_weights(meta, sizes, batch=100, return_stats=False, *, weighting="legacy",
                           unique_rows=None, frozen_prefix=None):
    """The entire planned prefix determines every weight, including on resume."""
    meta, sizes = np.asarray(meta), np.asarray(sizes)
    if (meta.ndim != 2 or meta.shape[1] != 2 or not len(meta) or meta.dtype.kind not in "iu"
            or np.any(meta < 0) or meta[:, 0].max() >= 4 or meta[:, 1].max() > 1
            or sizes.shape != (len(meta),) or not np.isfinite(sizes).all() or sizes.min() < 0
            or batch <= 0 or len(meta) % batch):
        raise ValueError("Invalid metadata, byte counts or batch size")
    lang, wiki = meta.T
    counts = np.bincount(lang, minlength=4)
    byte_counts = np.bincount(lang, weights=sizes, minlength=4)
    if np.any(byte_counts <= 0):
        raise ValueError("The training prefix must contain content in all four languages")
    means = byte_counts / counts
    shares = counts / len(meta)
    ratio = (np.array(SHARES) / shares)[lang]
    byte_ratio = (means[0] / means)[lang]
    target = ratio**.60 * byte_ratio**.50 * 1.60**wiki
    if weighting == "multiepoch_ess":
        unique = len(lang) if unique_rows is None else unique_rows
        if not 0 < unique <= len(lang):
            raise ValueError("Invalid weighting prefix")
        index = np.arange(len(lang))
        ramp = np.minimum(1., (index // batch) / (.40 * (len(lang) // batch)))
        ramp[index >= unique] *= .80
        # Center with the ramp itself so the first batch is exactly uniform
        # and the full trajectory has unit mean, even for partial repeats.
        target, contraction = contract(target, .88)
        center = np.average(target, weights=ramp) if ramp.any() else 1.
        w, factor = contract(1 + ramp * (target / center - 1), .88)
        factor *= contraction
        if frozen_prefix is not None:
            # A fresh branch inherits an already-trained prefix. Only the new
            # rows may be rescaled to preserve the original global normalization.
            n = len(frozen_prefix)
            if not 0 < n < len(w) or not np.isfinite(frozen_prefix).all() or np.min(frozen_prefix) <= 0:
                raise ValueError("Invalid inherited weights")
            w[:n] = frozen_prefix
            w[n:] *= (len(w) - w[:n].sum()) / w[n:].sum()
            if w.min() <= 0 or w.mean()**2 / np.mean(w*w) < .88:
                raise ValueError("Fresh continuation violates the ESS floor")
    elif weighting == "legacy":
        first, _ = contract(target, .86)
        last, _ = contract(ratio**.85 * byte_ratio**.70 * 2.80**wiki, .70)
        f = (np.arange(len(lang)) // batch + 1) / (len(lang) // batch)
        trajectory = np.where(f <= .6, 1 + f/.6 * (first-1), first + (f-.6)/.4 * (last-first))
        w, factor = contract(trajectory, .88)
    else:
        raise ValueError("Invalid weighting schedule")
    if not return_stats:
        return w
    return w, {"rows": counts.tolist(), "bytes": byte_counts.astype(np.int64).tolist(),
               "ess": float(w.mean()**2 / np.mean(w*w)), "contraction": factor,
               "weights_sha256": hashlib.sha256(w.astype("<f8").tobytes()).hexdigest()}
