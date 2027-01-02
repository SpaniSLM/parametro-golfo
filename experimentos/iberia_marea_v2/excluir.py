"""Rebuild every lookup after removing the contiguous post-training panel.

The corpus was already seen in full on the first pass. Do not retain any
self-match from that pass during the final, single continuation. No token
from a row is joined with a token from another row by these builders.
"""
from pathlib import Path
import argparse
import json

import numpy as np
from safetensors.torch import load_file

from coste_foco import ROWS
from package import create_index, read_index
from train import TOKENS_SHA, LANG_SHA, WIKI_SHA, TOKENIZER_SHA256
from vocabulario import build, domain_counts, sha


def read_data(cache):
    names = ("shard_0_tokens.uint16", "shard_0_lang.int8", "shard_0_wiki.uint8", "tokenizer.json")
    for p, expected in zip(names, (TOKENS_SHA, LANG_SHA, WIKI_SHA, TOKENIZER_SHA256)):
        if sha(cache/p) != expected:
            raise ValueError(f"Unverified data file {p}")
    return (np.memmap(cache/names[0], dtype="<u2", mode="r", shape=(500000, 1001)),
            np.fromfile(cache/names[1], dtype="i1"), np.fromfile(cache/names[2], dtype="u1"))


def interval(summary):
    start = int(summary["filas_repetidas"])
    if (summary["tokens"] != (500000 + start)*1000 or summary["distinct_rows"] != 500000
            or summary["cortes"]["ck_100"] != 500000 + start or not 0 <= start <= 500000-ROWS):
        raise ValueError("The continuation does not follow the trained prefix")
    return start, start + ROWS


def remove_panel(root, cache, summary, builder, long_builder=None, short_builder=None):
    if short_builder and not long_builder:
        raise ValueError("Backoff requires the longer archive")
    rows = 500000 - ROWS
    start, stop = interval(summary)
    src, lang, wiki = read_data(cache)
    root.mkdir(exist_ok=False, parents=True)
    file = root/"filtered.u16"
    folder = root/str(rows)
    with file.open("xb") as f:
        src[:start].tofile(f)
        src[stop:].tofile(f)
    filtered = np.memmap(file, dtype="<u2", mode="r").reshape(-1, 1001)
    if (len(filtered) != rows or not np.array_equal(filtered[:start], src[:start]) or
            not np.array_equal(filtered[start:], src[stop:])):
        raise ValueError("The excluded panel was not removed cleanly")
    hist = domain_counts(filtered, np.delete(lang, np.s_[start:stop]),
                         np.delete(wiki, np.s_[start:stop]), rows)
    primary, tensors = create_index(builder, file, folder, rows)
    del tensors
    print("primary", primary, flush=True)
    graph = "text.safetensors"
    build(filtered, cache/"tokenizer.json", rows, folder/graph, hist)
    if long_builder:
        import archivo
        archivo.make(rows, root, file, long_builder)
        details = json.loads((folder/"archivo"/"archive.json").read_text())
        if details["primary"] != primary["stored"] or details["groups"] != primary["groups"]:
            raise ValueError("Long archive and primary index disagree")
        graph = "extended.safetensors"
    if short_builder:
        import completar
        completar.make(rows, root, file, short_builder)
        graph = "plus.safetensors"
    hashes = {p: sha(folder/p) for p in (graph, "keys.i64", "ends.i32", "values.i64")}
    proof = dict(start=start, stop=stop, rows=rows, tokens_sha256=sha(file), graph=graph, hashes=hashes)
    (root/"exclusion.json").write_text(json.dumps(proof, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(proof), flush=True)


def replace_index(net, root, summary):
    proof = json.loads((root/"exclusion.json").read_text(encoding="utf-8"))
    rows = 500000-ROWS
    start, stop = interval(summary)
    if (proof["start"], proof["stop"], proof["rows"]) != (start, stop, rows):
        raise ValueError("Incorrect exclusion panel")
    path = root/str(rows)
    graph = ("plus" if hasattr(net, "short_keys") else "extended" if hasattr(net, "older_keys")
             else "text") + ".safetensors"
    if proof["graph"] != graph or set(proof["hashes"]) != {graph, "keys.i64", "ends.i32", "values.i64"}:
        raise ValueError("Missing or incorrect index variant")
    for name, digest in proof["hashes"].items():
        if sha(path/name) != digest:
            raise ValueError("Modified index")
    meta, memory = read_index(path, rows)
    for k, buf in memory.items():
        setattr(net.memory, k.split(".")[-1], buf)
    net.config.memory_rows = rows
    net.config.memory_values = meta["stored"]
    net.config.memory_groups = meta["groups"]
    data = load_file(str(path/graph))
    if set(data) != set(net.config.lexical_shapes) or data["hist"].sum().item() != rows*1000:
        raise ValueError("Wrong set of lexical tables")
    for k, buf in data.items():
        setattr(net, k, buf)
        net.config.lexical_shapes[k] = list(buf.shape)
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for z in ("out", "cache", "summary", "builder", "long-builder", "short-builder"):
        p.add_argument("--"+z, type=Path, required="-" not in z)
    a = p.parse_args()
    remove_panel(a.out, a.cache, json.loads(a.summary.read_text(encoding="utf-8")),
                 a.builder, a.long_builder, a.short_builder)
