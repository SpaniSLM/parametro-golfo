"""Ordered official training prefix and a separate, fixed internal diagnostic set."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
DATASET = 'rubenfb23/parametro-golfo-train'
REVISION = 'afaac338583a34e7437504a26f2bfb12f7424285'
TOKENIZER = ROOT / 'tokenizer/spanislm-16k-baseline/tokenizer.json'
CONTEXT, VOCAB = 1000, 16384
LANG_WEIGHTS = {'es': 0.4, 'ca': 0.2, 'gl': 0.2, 'eu': 0.2}


def parquet(shard):
    path = hf_hub_download(DATASET, f'data/train-{shard:05d}-of-00004.parquet', repo_type='dataset',
                           revision=REVISION, local_files_only=True)
    return pq.ParquetFile(path)


def matrix(column):
    return column.flatten().to_numpy().reshape(-1, CONTEXT + 1)


def training_prefix(rows):
    parts = []
    for batch in parquet(0).iter_batches(batch_size=8192, columns=['tokens']):
        block = matrix(batch.column(0).slice(0, rows))
        parts.append(block)
        rows -= len(block)
        if not rows:
            return np.concatenate(parts)
    raise ValueError('The run must fit in the first official shard')


def validation_rows(per_language):
    # This shard is never used for training by this experiment. Not the official exam.
    data = parquet(1).read_row_group(35, columns=['tokens', 'lang'])
    langs = np.array(data['lang'].to_pylist())
    rows = matrix(data['tokens'].combine_chunks())
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    rng = np.random.default_rng(42)
    output = {}
    for lang in LANG_WEIGHTS:
        idx = np.sort(rng.choice(np.flatnonzero(langs == lang), per_language, replace=False))
        blocks = rows[idx]
        text = tokenizer.decode_batch(blocks[:, 1:].tolist(), skip_special_tokens=True)
        output[lang] = blocks, sum(len(t.encode('utf-8')) for t in text)
    return output
