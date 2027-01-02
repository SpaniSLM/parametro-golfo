"""Datos del minigolfo, validación propia fuera del prefijo de entrenamiento y BPB por lengua."""
import functools
import hashlib
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
TOKENIZER = ROOT / "repo-oficial/tokenizer/spanislm-16k-baseline/tokenizer.json"
CTX, ROWS_PER_SHARD, EOS = 1000, 500_000, 1
LANGS = ("es", "ca", "gl", "eu")
WEIGHTS = np.array([0.4, 0.2, 0.2, 0.2])  # pesos del BPB ponderado
SHARE = np.array([0.7, 0.1, 0.1, 0.1])  # reparto de filas en el entrenamiento


def load_shard(i):
    path = hf_hub_download(DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION)
    t = pq.read_table(path, columns=["tokens", "lang", "source"])
    tokens = t.column("tokens").combine_chunks().flatten().to_numpy().reshape(-1, CTX + 1)
    lang = np.array([LANGS.index(x) for x in t.column("lang").to_pylist()], np.int8)
    wiki = np.array([x == "wiki" for x in t.column("source").to_pylist()], np.bool_)
    return tokens, lang, wiki


def load_train(n_rows):
    shards = [load_shard(i) for i in range(math.ceil(n_rows / ROWS_PER_SHARD))]
    cat = lambda k: np.concatenate([s[k] for s in shards])[:n_rows] if len(shards) > 1 else shards[0][k][:n_rows]
    return cat(0), cat(1), cat(2)


def load_val(n_rows=2000):
    """Las últimas filas del golfo (shard 3): nadie del minigolfo entrena con ellas."""
    tokens, lang, wiki = load_shard(3)
    return tokens[-n_rows:], lang[-n_rows:], wiki[-n_rows:]


# ------------------------------------------------------------ empalme de filas (contexto largo)
def _stable_hash(*parts):
    return int.from_bytes(hashlib.blake2b("\x1f".join(map(str, parts)).encode(), digest_size=8).digest(), "big")


@functools.cache
def stream_of_rows(n_blocks=4 * ROWS_PER_SHARD):
    """Flujo de cada fila del dataset, copiado de block_plan() de datos-ref/build.py (ORDER_SEED=101).

    Hay 16 flujos (lengua, fuente, nivel) y no 8: las columnas lang/source no bastan para empalmar.
    Dentro de un flujo, la fila siguiente empieza en el último token de la anterior (comprobado: 100 %).
    """
    slots, share = ["es", "ca", "gl", "eu", "R", "X0", "X1", "X2"], [60, 9, 9, 9, 10, 1, 1, 1]
    base = [s for s, c in zip(slots, share) for _ in range(c)]
    index, seen, ids, i = {}, {}, np.empty(n_blocks, np.int16), 0
    for g in range(n_blocks // 100):
        for k in np.random.default_rng(_stable_hash("group", 101, g)).permutation(100):
            content, tier = {"R": ("es", "R"), "X0": ("ca", "X"), "X1": ("gl", "X"), "X2": ("eu", "X")}.get(
                base[k], (base[k], "shared"))
            j = seen.get((content, tier), 0)
            seen[content, tier] = j + 1
            wiki = int((j + 1) * 0.2 + 1e-9) > int(j * 0.2 + 1e-9)
            ids[i] = index.setdefault((content, wiki, tier), len(index))
            i += 1
    return ids


def join_rows(tokens, lang, wiki, first_row, k):
    """Empalma k filas seguidas del mismo flujo en secuencias de k·CTX+1 tokens.

    first_row: índice global (en el dataset) de tokens[0]. Las secuencias salen ordenadas por la fila
    con la que se completan, así que se consumen casi en el orden oficial. Los restos (<k filas por flujo) se tiran.
    """
    if k == 1:
        return tokens, lang, wiki
    sid = stream_of_rows()[first_row : first_row + len(tokens)]
    groups = []
    for s in np.unique(sid):
        idx = np.flatnonzero(sid == s)
        groups.append(idx[: len(idx) // k * k].reshape(-1, k))
    g = np.concatenate(groups)
    g = g[np.argsort(g[:, -1], kind="stable")]
    seq = np.empty((len(g), k * CTX + 1), tokens.dtype)
    for j in range(k):  # el token compartido entre filas se escribe dos veces con el mismo valor
        seq[:, j * CTX : (j + 1) * CTX + 1] = tokens[g[:, j]]
    return seq, lang[g[:, 0]], wiki[g[:, 0]]


def load_val_long(n_rows=2000, k=4):
    """Validación en secuencias largas: sirve igual para modelos de contexto 1.000 y 4.000 (mismos tokens)."""
    tokens, lang, wiki = load_val(n_rows)
    return join_rows(tokens, lang, wiki, 4 * ROWS_PER_SHARD - n_rows, k)


def bytes_per_token_table():
    """Bytes UTF-8 que aporta cada token (BPE ByteLevel). Los especiales valen 0."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOKENIZER))
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    inv = {chr(c): b for b, c in zip(bs, cs)}
    table = np.zeros(tok.get_vocab_size(), np.int64)
    for i in range(tok.get_vocab_size()):
        s = tok.id_to_token(i)
        if i in (0, 1) or s is None:
            continue
        table[i] = sum(1 for ch in s if ch in inv)
    return table


def lang_multipliers(bpt, tau):
    """m_l ∝ (w_l / (bytes_por_token_l · cuota_l))^tau, con media 1 por token de entrenamiento."""
    m = (WEIGHTS / (np.asarray(bpt) * SHARE)) ** tau
    return m / (SHARE * m).sum()


@torch.no_grad()
def evaluate(fwd, val, table, ctx, mask_fn=None, micro_tokens=16_000):
    """BPB por lengua (sin contar las predicciones de <eos>), en ventanas no solapadas de ctx tokens.

    Como el examen: ventanas del tamaño del contexto del modelo y, con mask_fn, cada documento sin ver el anterior.
    Todas las secuencias de val miden un múltiplo de ctx, así que dos modelos de distinto contexto ven los mismos tokens.
    """
    seq, lang, wiki = val
    n, length = seq.shape[0], seq.shape[1] - 1
    assert length % ctx == 0, (length, ctx)
    per = length // ctx
    xs, ys = seq[:, :-1].reshape(n * per, ctx), seq[:, 1:].reshape(n * per, ctx)
    cell = np.repeat(lang.astype(np.int64) * 2 + wiki, per)
    table = torch.as_tensor(table, device="cuda")
    nats, nbytes = np.zeros(8), np.zeros(8)
    micro = max(1, micro_tokens // ctx)
    for a in range(0, len(xs), micro):
        x = torch.from_numpy(xs[a : a + micro].astype(np.int64)).cuda()
        y = torch.from_numpy(ys[a : a + micro].astype(np.int64)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = fwd(x, mask_fn(x)) if mask_fn else fwd(x)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="none").view_as(y)
        rn = (loss * (y != EOS)).sum(1).cpu().numpy()
        rb = table[y].sum(1).cpu().numpy()
        np.add.at(nats, cell[a : a + micro], rn)
        np.add.at(nbytes, cell[a : a + micro], rb)
    bpb = (nats.reshape(4, 2).sum(1) / nbytes.reshape(4, 2).sum(1)) / math.log(2)
    wiki_bpb = nats[1::2] / nbytes[1::2] / math.log(2)
    out = {f"bpb_{l}": round(float(v), 4) for l, v in zip(LANGS, bpb)}
    out["bpb_ponderado"] = round(float((WEIGHTS * bpb).sum()), 4)
    out["bpb_wiki_ponderado"] = round(float((WEIGHTS * wiki_bpb).sum()), 4)
    return out
