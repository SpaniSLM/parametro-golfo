"""Rebuild non-neural support from the exact first shard of the competition."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import tempfile

import numpy as np
from safetensors.numpy import save_file
from safetensors import safe_open
from tema_orden import DATA, V, sha, require, make as themes

REV = "afaac338583a34e7437504a26f2bfb12f7424285"
DATASET = "rubenfb23/parametro-golfo-train"
SHARD = "data/train-00000-of-00004.parquet"


def prepare(cache):
    """Use a separate local cache and reject any mismatch, including row order."""
    files = [cache / name for name in DATA]
    if not all(p.is_file() for p in files):
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        cache.mkdir(exist_ok=True, parents=True)
        parquet = hf_hub_download(DATASET, SHARD, revision=REV, repo_type="dataset")
        data = pq.read_table(parquet, columns=["tokens", "lang", "source"])
        require(len(data) == 500000, "Shard length")
        tokens = data.column("tokens").combine_chunks().flatten().to_numpy().reshape(500000, 1001)
        lang = {"es": 0, "ca": 1, "gl": 2, "eu": 3}
        languages = np.array([lang[s.lower()] for s in data.column("lang").to_pylist()], dtype="i1")
        wiki = np.array(["wiki" in s.lower() for s in data.column("source").to_pylist()], dtype="u1")
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            for a, path in zip((tokens.astype("<u2"), languages, wiki), files, strict=True):
                if path.exists():
                    continue
                work = Path(tmp) / path.name
                a.tofile(work)
                require(sha(work) == DATA[path.name], "Wrong data or byte order")
                work.rename(path)
    require(all(sha(p) == DATA[p.name] for p in files), "Training data mismatch")
    return (np.memmap(files[0], mode="r", dtype="<u2", shape=(500000, 1001)),
            np.fromfile(files[1], dtype="i1"), np.fromfile(files[2], dtype="u1"))


def pack(rows, vocabulary=V):
    require(rows.ndim == 2 and rows.shape[1] > 1 and rows.dtype == np.dtype("<u2"), "Token matrix")
    require(8 <= vocabulary <= V and vocabulary % 8 == 0, "Vocabulary")
    packed = np.zeros((vocabulary, vocabulary // 8), dtype="u1")
    total = 0
    mask = np.array([1 << k for k in range(8)], dtype="u1")
    for start in range(0, len(rows), 2048):
        x = rows[start:start+2048]
        require(x.max() < vocabulary, "Token outside the vocabulary")
        a, b = x[:, :-1], x[:, 1:]
        valid = (a > 1) & (b > 1)
        prev, nxt = a[valid], b[valid]
        np.bitwise_or.at(packed, (prev, nxt >> 3), mask[nxt & 7])
        total += len(prev)
    require(not packed[:2].any() and not (packed[:, 0] & 3).any(), "Special token present")
    return packed, total


def domain_counts(src, language, wiki, rows):
    """Target counts per training language and source, without learned weights."""
    hist = np.zeros(8*16384, dtype=np.int64)
    if not (0 < rows <= min(len(src), len(language), len(wiki))):
        raise ValueError("Invalid training prefix")
    for i in range(0, rows, 2048):
        j = min(i+2048, rows)
        cell = 2*language[i:j].astype(np.int32) + wiki[i:j].astype(np.int32)
        if cell.min()<0 or cell.max()>=8:
            raise ValueError("Invalid domain")
        code = (cell[:,None] << 14) + src[i:j,1:]
        hist += np.bincount(code.reshape(-1), minlength=len(hist))
    if hist.sum() != rows*(src.shape[1]-1):
        raise ValueError("Incomplete histogram")
    return hist.reshape(8, 16384)


def triple_keys(rows):
    """The last token is the high part. Only contexts with a possible successor count.

    Sorting the derived keys is for lookup only. No training row is reordered.
    A key never straddles the end of a packed row or an EOS marker.
    """
    cap = len(rows) * (rows.shape[1] - 3)
    out = np.empty(cap, dtype="<i8")
    n = 0
    for start in range(0, len(rows), 2048):
        x = rows[start:start+2048]
        a, b, c = x[:, :-3], x[:, 1:-2], x[:, 2:-1]
        ok = (a > 1) & (b > 1) & (c > 1)
        z = (c[ok].astype("<i8") << 28) | (b[ok].astype("<i8") << 14) | a[ok]
        out[n:n+z.size] = z
        n += z.size
    valid = out[:n]
    valid.sort()
    keep = np.empty(n, dtype=bool)
    if n:
        keep[0] = True
        np.not_equal(valid[1:], valid[:-1], out=keep[1:])
    return valid[keep]


def fingerprint(arrays):
    return {k: {"shape": list(v.shape), "dtype": v.dtype.str,
                "sha256": hashlib.sha256(np.ascontiguousarray(v)).hexdigest()}
            for k, v in arrays.items()}


def build(cache, n, path):
    require(n in (389600, 500000), "Unknown prefix")
    source, lang, wiki = prepare(cache)
    rows = source[:n]
    hist = domain_counts(rows, lang, wiki, n)
    flags, count = pack(rows)
    print("Pairs", count, "prefix", n, flush=True)
    keys = triple_keys(rows)
    print("Distinct triples", len(keys), flush=True)
    topic, info = themes(cache, n)
    arrays = dict(keys=keys, hist=hist, flags=flags, topics=topic.numpy())
    require(info["prefix"] == n and info["sha256"] == fingerprint({"topics": arrays["topics"]})["topics"]["sha256"],
            "Topic index")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / path.name
            save_file(arrays, str(stage), metadata={"rows": str(n)})
            stage.rename(path)
    with safe_open(path, framework="np") as f:
        require(set(f.keys()) == set(arrays) and f.metadata() == {"rows": str(n)}, "Wrong archive")
        for key, value in arrays.items():
            stored = f.get_tensor(key)
            require(stored.dtype == value.dtype and np.array_equal(stored, value), "Wrong tensor " + key)
    print("Checked", path.name, sum(a.size for a in arrays.values()), sha(path), flush=True)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--cache", type=Path, required=True)
    cmd.add_argument("--rows", type=int, choices=(389600, 500000), default=500000)
    cmd.add_argument("--out", type=Path, required=True)
    args = cmd.parse_args()
    build(args.cache, args.rows, args.out)
