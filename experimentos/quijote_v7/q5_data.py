"""Read official IDs in order. Lexical features never change the token stream.

Loss weights adapted from Pícaro (ArthurOstapenko, b42cb26, Apache-2.0).
The lexical keys and GPU-resident document offsets are specific to Quijote.
"""
import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np
import torch

from protocol import (BATCH, CTX, DATASET, FIRST_BATCH_SHA, IDS_SHA, LANGS, REVISION,
                      SHA, SHARD, TOKENIZER, VOCAB, sha256)

TOKEN_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
LIMIT = 500_000
DEV_START = LIMIT - 20_000


def row_counts(n):
    return dict(distinct_rows=min(n, LIMIT), repeated_rows=max(0, n-LIMIT))


def byte_pieces(path=TOKENIZER):
    """Invert ByteLevel symbols directly, including incomplete UTF-8 sequences."""
    if sha256(path) != TOKEN_SHA:
        raise ValueError("Official tokenizer checksum mismatch")
    vocab = json.loads(path.read_bytes())["model"]["vocab"]
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    decode = {chr(i): i for i in visible}
    decode.update({chr(256+i): b for i, b in enumerate(sorted(set(range(256))-visible))})
    pieces = [b""] * VOCAB
    for symbol, tid in vocab.items():
        if tid >= 2:
            pieces[tid] = bytes(decode[c] for c in symbol)
    if not all(pieces[2:]):
        raise ValueError("Missing vocabulary entry")
    return pieces


def vocabulary(path=TOKENIZER):
    """Canonical ID, four-character suffix and three-character prefix.

    ByteLevel inversion inspired by Machado (Iznardo, PR 131). NFC keeps
    'nº' distinct from 'no'. Incomplete UTF-8 fragments retain unique keys.
    """
    keys, sizes = np.zeros((VOCAB, 3), dtype=np.int32), np.zeros(VOCAB, dtype=np.int32)
    keys[1] = 1
    tables = [{0: 0, 1: 1} for _ in range(3)]
    for tid, raw in enumerate(byte_pieces(path)[2:], start=2):
        sizes[tid] = len(raw)
        try:
            text = unicodedata.normalize("NFC", raw.decode("utf-8").casefold())
            text = text.strip() or text
            parts = (text, text[-4:], text[:3])
        except UnicodeDecodeError:
            parts = (tid, tid, tid)
        for i, (part, table) in enumerate(zip(parts, tables)):
            keys[tid, i] = table.setdefault(part, len(table))
    return torch.from_numpy(keys), sizes


def read_shard():
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(DATASET, SHARD, repo_type="dataset", revision=REVISION))
    if sha256(path) != SHA:
        raise ValueError("First Parquet shard checksum mismatch")
    pqfile = pq.ParquetFile(path)
    if pqfile.metadata.num_rows != LIMIT:
        raise ValueError("Unexpected row count")
    for batch in pqfile.iter_batches(batch_size=8192, columns=["tokens", "lang", "source"]):
        col = batch.column("tokens")
        if col.null_count or not pc.all(pc.equal(pc.list_value_length(col), CTX+1)).as_py():
            raise ValueError("Unexpected row length")
        flat = col.flatten()
        if flat.null_count or not 1 <= pc.min(flat).as_py() <= pc.max(flat).as_py() < VOCAB:
            raise ValueError("Invalid training token ID")
        yield (flat.to_numpy().reshape(-1, CTX+1).astype("<u2", copy=False),
               np.asarray([LANGS.index(x) for x in batch.column("lang").to_pylist()], dtype=np.int8),
               np.asarray(["wiki" in x.lower() for x in batch.column("source").to_pylist()]))


def load_rows(n):
    """Read the requested prefix, cycling within the first shard if needed."""
    if n < BATCH:
        raise ValueError("Expected at least one full batch")
    rows = np.empty((n, CTX+1), dtype="<u2")
    lang = np.empty(n, dtype=np.int8)
    wiki = np.empty(n, dtype=bool)
    distinct = min(n, LIMIT)
    pos = 0
    for ids, lids, sources in read_shard():
        used = min(len(ids), distinct-pos)
        end = pos+used
        rows[pos:end], lang[pos:end], wiki[pos:end] = ids[:used], lids[:used], sources[:used]
        pos = end
        if pos == distinct:
            break
    if pos != distinct:
        raise ValueError("Truncated Parquet file")
    if hashlib.sha256(rows[:BATCH]).hexdigest() != FIRST_BATCH_SHA:
        raise ValueError("First batch differs from the official prefix")
    if distinct == LIMIT and hashlib.sha256(rows[:LIMIT]).hexdigest() != IDS_SHA:
        raise ValueError("First shard token ID checksum mismatch")
    # 500,000 % 64 = 32. Wrap inside a batch, preserving the last 32 rows.
    for start in range(LIMIT, n, LIMIT):
        count = min(LIMIT, n-start)
        for array in (rows, lang, wiki):
            array[start:start+count] = array[:count]
    return rows, lang, wiki


def boundaries(rows, micro):
    """Pack each row start and EOS exactly once, excluding the last target."""
    n, width = rows.shape
    if n % micro:
        raise ValueError("Incomplete microbatch")
    t = width - 1
    start = rows[:, :t] == 1
    start[:, 0] = True
    indices = np.flatnonzero(start).astype(np.int32)
    stride = micro*t
    split = np.searchsorted(indices, np.arange(0, n*t, stride))
    for ix in np.split(indices, split[1:]):
        cu = np.empty(len(ix)+1, dtype=np.int32)
        cu[:-1], cu[-1] = ix-ix[0], stride
        yield cu


class Resident:
    """Transfer the prefix, document offsets and loss metadata to the device once."""
    def __init__(self, rows, lang, wiki, sizes, micro, device):
        self.micro = micro
        # Keep little-endian uint16 storage and widen only the current microbatch.
        self.rows = torch.from_numpy(rows).to(device=device)
        byte_counts, offsets = [], []
        for start in range(0, len(rows), 8192):
            chunk = rows[start:start+8192]
            byte_counts.append(sizes[chunk[:, 1:]].sum(axis=1, dtype=np.int32))
            offsets.extend(boundaries(chunk, micro))
        packed = torch.from_numpy(np.concatenate(offsets)).to(device)
        self.cu = packed.split([len(o) for o in offsets])
        self.sizes = np.concatenate(byte_counts)
        # Normalize over the global batch before splitting it into microbatches.
        prior = np.array([.7, .1, .1, .1])
        ratios = (np.array([.4, .2, .2, .2])/prior)**.45
        ratios *= (4.347/np.array([4.347, 3.452, 4.014, 3.567]))**.35
        ratios /= (prior @ ratios)*1.06
        rw = ratios[lang] * np.where(wiki, 1.3, 1.)
        self.weights = torch.as_tensor(rw, device=device, dtype=torch.float32)
        # The bias update, unlike the physical dispatch, uses 2:7:7:7.
        self.factor = torch.as_tensor(np.where(lang == 0, 2, 7), device=device, dtype=torch.int32)
