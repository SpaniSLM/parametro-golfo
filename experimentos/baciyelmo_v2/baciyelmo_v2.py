"""Baciyelmo v2 · memoria de frases con protección bayesiana sobre la PR 255.

Desde la raíz, ejecutar python experimentos/baciyelmo_v2/baciyelmo_v2.py test
o evaluar. Los artefactos se guardan en resultados/baciyelmo-v2.
"""

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from modeling_baciyelmo_real import (
    LENS,
    VOCAB,
    BaciyelmoRealForCausalLM,
    Continuations,
    Gen27W7Config,
    Gen27W7ForCausalLM,
    V,
    bayes,
    context_key,
    marks,
    match,
    ng_full,
    ng_gate,
    real_probs,
    tracker,
)
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

OFFICIAL = "432399651af685cd0a3fef36b2c112b7a786bd9f"
OFFICIAL_REPO = "https://github.com/cervanteslabs/parametro-golfo.git"
TOKEN_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
ROOT = Path("resultados/baciyelmo-v2").resolve()
HF = ROOT / "hf"
RESULTS = ROOT / "evaluacion"
PACKAGE = ROOT / "examen_baciyelmo_v2_101.json"


FIRST_SHA = "cad2cfd4540c490ec3bc729b6ffc3702910699b935aad0b147d9c7de1e6eaa47"
DATA_REV = "afaac338583a34e7437504a26f2bfb12f7424285"
TRAIN_URL = (
    "https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/resolve/"
    + DATA_REV
    + "/data/train-00000-of-00004.parquet"
)
PARQUET_SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"


NG_REPO = "neorichi/minigolfo-moe128g-ns5-memoria-s101"
NG_REV = "d4a569d746a5d0ca694b0e073b584227821d7e72"


PREFIX_SHA = {
    76480: "7c3982a15b979a03de55cc808c9dc42a982c510857bab948722467175e3e2061",
    191232: "d7ee35456bfc815935273582a96df15e89c0c7483df7c86c1824de1167d2d7cb",
    382464: "dc2c657621579b473a01505251e25b696968c3f2c6414e27e64cb8fdeeb0ea00",
    500000: "cad2cfd4540c490ec3bc729b6ffc3702910699b935aad0b147d9c7de1e6eaa47",
}


CUTS = {
    "10": [
        3221439124,
        "0ed9a2601d1c6e76e3852de6aa6893aa951641b8f1efdd88f228accb7aa33a7e",
        {
            "3": [3339001, 5789683],
            "4": [2946810, 3744231],
            "5": [2131665, 2378977],
            "6": [1592159, 1685924],
            "7": [1280014, 1328058],
        },
        [76230, 76480],
    ],
    "25": [
        4037068760,
        "5a372625304c28c30b439004689a54c038e6ab6c21c09a628059a759cbf4dfcf",
        {
            "3": [9060369, 18195812],
            "4": [9437880, 13048710],
            "5": [7292276, 8528740],
            "6": [5503998, 5961341],
            "7": [4402236, 4618577],
        },
        [190932, 191232],
    ],
    "50": [
        5351535816,
        "7db7c47ebb1ad139bc2619890ff364af5d4927c3f9ac7971af522f92429e0c44",
        {
            "3": [16672421, 36722919],
            "4": [19470296, 28437237],
            "5": [15944286, 19260784],
            "6": [12302119, 13549652],
            "7": [9897449, 10468410],
        },
        [382164, 382464],
    ],
    "75": [
        6260675204,
        "45bf74d8ab8c790eecafe3b6c60ddb7a0b21348e29b8674756e51e236b444efb",
        {
            "3": [21384042, 48898843],
            "4": [26211741, 39156945],
            "5": [22045557, 26992476],
            "6": [17210096, 19096047],
            "7": [13905424, 14762588],
        },
        [499600, 500000],
    ],
    "100": [
        6260675204,
        "7323cc6acd740d8066d4589e7ddb544ace6907188aa1b3f83577ba3e2e421bd2",
        {
            "3": [21384042, 48898843],
            "4": [26211741, 39156945],
            "5": [22045557, 26992476],
            "6": [17210096, 19096047],
            "7": [13905424, 14762588],
        },
        [499200, 500000],
    ],
}


TOKEN_SETTINGS = {
    "tokenizer_class": "PreTrainedTokenizerFast",
    "bos_token": "<bos>",
    "eos_token": "<eos>",
    "clean_up_tokenization_spaces": False,
}
CONFIG = json.loads(r"""{
  "architectures": [
    "Gen27W7ForCausalLM"
  ],
  "attn_dim": 384,
  "auto_map": {
    "AutoConfig": "modeling_w7.Gen27W7Config",
    "AutoModelForCausalLM": "modeling_w7.Gen27W7ForCausalLM"
  },
  "backout_layer": 12,
  "bos_token_id": 0,
  "canon_kernel": 8,
  "delta_dim": 128,
  "delta_heads": 2,
  "delta_write_gate": true,
  "dtype": "float32",
  "engram_buckets": 65536,
  "engram_dim": 32,
  "engram_layers": [
    5,
    12
  ],
  "engram_post": true,
  "engram_signed": true,
  "engram_tables": 6,
  "eos_token_id": 1,
  "gated_attn": true,
  "head_dim": 64,
  "hidden_size": 512,
  "intra_doc_mask": true,
  "lex_buckets": 262144,
  "lex_dim": 96,
  "lex_mid_inject": true,
  "lex_ple_rank": 48,
  "lex_tables": 10,
  "logit_calib": true,
  "loss_chunks": 4,
  "max_position_embeddings": 1000,
  "model_type": "gen27_w7_golfo",
  "moe_aux_weight": 0.005,
  "moe_expert_dim": 160,
  "moe_experts": 128,
  "moe_shared_dim": 576,
  "moe_topk": 6,
  "moe_weighted_balance": true,
  "morph_dim": 48,
  "morph_nnz": 249261,
  "morph_vocab_size": 20334,
  "mos_rank": 48,
  "num_attention_heads": 6,
  "num_hidden_layers": 18,
  "num_key_value_heads": 2,
  "num_kv_heads": 2,
  "pointer_dim": 128,
  "pointer_dist_buckets": 32,
  "pointer_heads": 4,
  "pointer_scale": 1.65,
  "readout_layers": [
    5,
    8
  ],
  "rosa_layer0": true,
  "rosa_mid_canon": true,
  "soft_xsa": true,
  "suffix_max_order": 16,
  "suffix_recency_decay": 0.5,
  "tie_word_embeddings": false,
  "transformers_version": "4.57.6",
  "unet_per_channel": true,
  "use_cache": false,
  "value_embeds": 2,
  "value_residual": true,
  "vocab_size": 16384,
  "z_loss_weight": 0.0001
}
""")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


MODEL_SHA = "9cffa14b14dbd00f9f1467a19425f8704700f24f438b550f0ddd213f94f806f1"


def hf_source():
    module = Path(__file__).with_name("modeling_baciyelmo_real.py")
    verified(module, MODEL_SHA)
    return module.read_text(encoding="utf-8")


def byte_words(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKEN_SHA:
        raise ValueError("Se necesita el tokenizador común")
    model = json.loads(raw)["model"]
    v = model["vocab"]
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    inv = {chr(i): i for i in visible}
    inv.update(
        {
            chr(256 + i): b
            for i, b in enumerate(b for b in range(256) if b not in visible)
        }
    )
    words = [b""] * len(v)
    for token, j in v.items():
        if j > 1:
            words[j] = bytes(inv[c] for c in token)
    return words, [(v[a], v[b], v[a + b]) for a, b in model["merges"]]


def category(token, leading):
    try:
        s = token.decode("utf8")
    except UnicodeDecodeError:
        return 0
    if leading:
        s = s.removeprefix(" ")
    chars = {unicodedata.category(c)[0] for c in s}
    if chars == {"L"}:
        return 1
    return 2 if chars == {"N"} else 0


def edges(merges, index):
    # Unidades que tocan un borde. Cada unidad desaparece al crearse su padre.
    users = [[] for _ in range(V)]
    for i in range(2, V):
        node = i
        death = V
        while True:
            users[node].append((i, death))
            if node < 258:
                break
            death = node
            node = merges[node - 258][index]
    return users


def conflicts(merges, tokens):
    ends = edges(merges, 1)
    starts = edges(merges, 0)
    # 1 indica cruce en el BPE sin segmentación, 2 indica además segmento seguro.
    out = np.zeros((V, V), dtype=np.uint8)
    lhs = np.array([category(tok, True) for tok in tokens], dtype=np.int8)
    rhs = np.array([category(tok, False) for tok in tokens], dtype=np.int8)
    for k, (a, b) in enumerate(merges, 258):
        # Si la misma regla compite a ambos lados, se resuelve de izquierda a derecha.
        ii = np.array([i for i, death in ends[a] if k < death], dtype=np.int32)
        jj = np.array([j for j, death in starts[b] if k <= death], dtype=np.int32)
        for offset in range(0, len(ii), 256):
            I = ii[offset : offset + 256, None]
            certified = (lhs[I] != 0) & (lhs[I] == rhs[jj])
            out[I, jj] = 1 + certified
    return out


def first_file():
    path = ROOT / "data/train.bin"
    check(not path.is_symlink(), "No se admiten enlaces al corpus")
    if not path.exists():
        import subprocess
        import tempfile

        import pyarrow.parquet as pq

        path.parent.mkdir(exist_ok=True)
        parquet = path.with_suffix(".parquet")
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            if not parquet.exists():
                print(
                    "Falta data/train.bin. Descargando solo el primer fichero oficial (790 MiB)."
                )
                parquet = Path(temp) / "first.parquet"
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "3",
                        "--max-filesize",
                        "900000000",
                        TRAIN_URL,
                        "-o",
                        str(parquet),
                    ],
                    check=True,
                )
            check(parquet.stat().st_size == 828073693, "Tamaño de parquet incorrecto")
            data = pq.ParquetFile(verified(parquet, PARQUET_SHA))
            check(data.metadata.num_rows == 500000, "Fichero de tamaño inesperado")
            stage = Path(temp) / "first.bin"
            with stage.open("wb") as f:
                for batch in data.iter_batches(batch_size=4096, columns=["tokens"]):
                    col = batch.column(0)
                    check(
                        np.all(col.value_lengths().to_numpy() == 1001),
                        "Anchura inválida",
                    )
                    col.flatten().to_numpy().astype("<u2").tofile(f)
            verified(stage, FIRST_SHA)
            os.link(stage, path)
    check(
        path.stat().st_size == 500000 * 1001 * 2,
        "data/train.bin debe contener exactamente el primer fichero",
    )
    return np.memmap(
        verified(path, FIRST_SHA), mode="r", dtype="<u2", shape=(500000, 1001)
    )


def sorted_unique(a):
    a.sort()
    if not len(a):
        return a
    return a[np.r_[True, a[1:] != a[:-1]]]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def header(stream):
    length = stream.read(8)
    size = int.from_bytes(length, "little")
    check(0 < size <= 1024**2, "Cabecera inesperada")
    raw = stream.read(size)
    return length + raw, json.loads(raw)


def module_files(folder, cfg, token=None):
    (folder / "modeling_baciyelmo_real.py").write_bytes(hf_source().encode("utf-8"))
    save(folder / "config.json", cfg)
    if token is not None:
        shutil.copyfile(token, folder / "tokenizer.json")
        save(folder / "tokenizer_config.json", TOKEN_SETTINGS)


def load_hf(path, device):
    model, issues = AutoModelForCausalLM.from_pretrained(
        str(path),
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.float32,
        output_loading_info=True,
    )
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        check(not issues.get(k), f"Error al cargar {k} {issues.get(k)}")
    return model.eval().to(device)


NETWORK = "model-00001-of-00002.safetensors"
MEMORY = "model-00002-of-00002.safetensors"
INDEX_NAME = "model.safetensors.index.json"
CAPS = {"10": 76480, "25": 191232, "50": 382464, "75": 500000, "100": 500000}
CACHE = ROOT / "fuentes"
RECIPE = {
    "odds": 1.65,
    "bpe_penalty": 1 / 256,
    "persistence": 0.94,
    "prior": [0.5, 0.5],
    "suffixes": list(LENS),
    "max_hits": 128,
}


def verified(path, sha):
    check(
        path.is_file() and not path.is_symlink() and digest(path) == sha,
        f"Huella incorrecta en {path}. No se usa un sustituto.",
    )
    return path


def configuration(cut, info):
    return dict(
        CONFIG,
        model_type="baciyelmo_real",
        architectures=["BaciyelmoRealForCausalLM"],
        auto_map={
            "AutoConfig": "modeling_baciyelmo_real.Gen27W7Config",
            "AutoModelForCausalLM": "modeling_baciyelmo_real.BaciyelmoRealForCausalLM",
        },
        ngram_sizes=CUTS[cut][2],
        ngram_calibration=CUTS[cut][3],
        ck_percent=int(cut),
        source_repo=NG_REPO,
        source_revision=NG_REV,
        source_sha256=CUTS[cut][1],
        train_revision=DATA_REV,
        train_rows=CAPS[cut],
        prefix_sha256=PREFIX_SHA[CAPS[cut]],
        br_records=info["records"],
        br_edges=info["edges"],
        br_recipe=RECIPE,
    )


def metadata(path):
    with path.open("rb") as f:
        head, spec = header(f)
    spec.pop("__metadata__", None)
    size = max(x["data_offsets"][1] for x in spec.values())
    check(path.stat().st_size == size + len(head), "Truncamiento en " + path.name)
    return spec, size


def validate_spec(spec, cfg, source=False):
    with torch.device("meta"):
        module = BaciyelmoRealForCausalLM(Gen27W7Config(**cfg))
    state = {
        k: t
        for k, t in module.state_dict().items()
        if not (source and k.startswith("br_"))
    }
    types = {
        torch.float32: "F32",
        torch.int64: "I64",
        torch.int32: "I32",
        torch.uint8: "U8",
    }
    check(
        set(state) == set(spec) - {"__metadata__"},
        "Hay tensores ausentes o adicionales",
    )
    for k, t in state.items():
        check(
            list(t.shape) == spec[k]["shape"] and types[t.dtype] == spec[k]["dtype"],
            "Forma o tipo incorrecto en " + k,
        )
    params = sum(p.numel() for p in module.parameters())
    if cfg["vocab_size"] == VOCAB and cfg["hidden_size"] == CONFIG["hidden_size"]:
        check(params == 714229534, "Red inesperada")
    return params


def write_index(folder, cfg):
    first, n = metadata(folder / NETWORK)
    other, m = metadata(folder / MEMORY)
    check(not first.keys() & other.keys(), "Tensores duplicados")
    check(
        set(other) == {"br_bpe", "br_flags", "br_index", "br_edges"},
        "Memoria incorrecta",
    )
    spec = first | other
    params = validate_spec(spec, cfg)
    weight_map = {k: NETWORK if k in first else MEMORY for k in sorted(spec)}
    save(
        folder / INDEX_NAME,
        {"metadata": {"total_size": n + m}, "weight_map": weight_map},
    )
    return {
        "trainable_parameters": params,
        "elements_in_safetensors": sum(math.prod(v["shape"]) for v in spec.values()),
        "br_integer_elements": sum(math.prod(v["shape"]) for v in other.values()),
        "tensor_bytes": n + m,
    }


def network(cut):
    size, sha = CUTS[cut][:2]
    ck = f"ck_{int(cut):03d}"
    path = CACHE / (ck + ".safetensors")
    if path.exists():
        return verified(path, sha)
    part = path.with_suffix(".part")
    check(not part.is_symlink(), "Descarga no segura")
    have = part.stat().st_size if part.exists() else 0
    check(have <= size, f"Aparta la descarga parcial incorrecta {part}")
    if have < size:
        check(
            shutil.disk_usage(ROOT).free > size - have + 250000000,
            "Falta espacio para " + ck,
        )
        print(
            "Descarga PR 255",
            ck,
            round((size - have) / 1e9, 2),
            "GB restantes",
            flush=True,
        )
        url = (
            f"https://huggingface.co/{NG_REPO}/resolve/{NG_REV}/{ck}/model.safetensors"
        )
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--retry",
                "4",
                "--max-filesize",
                str(size),
                "--connect-timeout",
                "40",
                "--speed-limit",
                "1024",
                "--speed-time",
                "180",
                "-C",
                "-",
                "-o",
                str(part),
                url,
            ],
            check=True,
        )
    verified(part, sha)
    part.rename(path)
    return path


def pack_rules(words, mask):
    flags = Continuations(words)
    apostrophe = np.array([b"'" in word for word in words])
    return {
        "br_flags": torch.from_numpy(
            np.stack([apostrophe, flags.letters, flags.more]).astype(np.uint8)
        ),
        "br_bpe": torch.from_numpy(np.packbits(mask, axis=1)),
    }


def frozen_index(rows, caps, lexicon, expected, emit):
    """Una pasada en orden. El callback recibe solo lo visto hasta cada frontera."""
    check(
        sorted(set(caps)) == list(caps)
        and 0 < caps[0] <= caps[-1] <= len(rows) <= 500000,
        "Límites de memoria inválidos",
    )
    table = np.empty(caps[-1] * (rows.shape[1] - 1), dtype=np.uint64)
    h = hashlib.sha256()
    ptr = 0
    levels = {}
    lo = 0
    start = time.monotonic()
    for stop in caps:
        while lo < stop:
            hi = min(lo + 512, stop)
            block = rows[lo:hi]
            h.update(block)
            x, y = block[:, :-1], block[:, 1:]
            key, age = marks(x)
            active = (age >= 4) & (y > 1)
            packed = (key | y.astype(np.uint64))[active]
            table[ptr : ptr + packed.size] = packed
            ptr += packed.size
            prefix = lexicon.keys(x)
            edges = prefix * V + np.where(lexicon.more[y], y, 0)
            pool = sorted_unique(edges[prefix > 0])
            level = 0
            while level in levels:
                pool = sorted_unique(np.concatenate([pool, levels.pop(level)]))
                level += 1
            levels[level] = pool
            if (hi // 32768) > (lo // 32768) or hi == stop:
                print(
                    "Indexadas",
                    hi,
                    "filas, prefijo objetivo",
                    stop,
                    "·",
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )
            lo = hi
        check(h.hexdigest() == expected[stop], f"Prefijo incorrecto de {stop} filas")
        table[:ptr].sort()
        edges = sorted_unique(np.concatenate(list(levels.values())))
        emit(stop, table[:ptr], edges)
        del edges


def memories(token):
    check(
        tuple(sorted(set(CAPS.values()))) == tuple(sorted(PREFIX_SHA)),
        "Plan de datos incorrecto",
    )
    todo = []
    records = {}

    def files(n):
        base = CACHE / f"prefijo_{n}"
        return base.with_suffix(".safetensors"), base.with_suffix(".json")

    for n in sorted(PREFIX_SHA):
        path, side = files(n)
        if side.exists():
            rec = read(side)
            check(
                rec["prefix"] == PREFIX_SHA[n] and rec["rows"] == n,
                "Memoria de otro prefijo",
            )
            verified(path, rec["sha256"])
            records[n] = rec
        else:
            todo.append(n)
    if todo:
        rows = first_file()
        words, merges = byte_words(token)
        raw = conflicts([(i, j) for i, j, _ in merges], words)
        safe = np.equal(raw, 2, out=raw.view(bool))
        rules = pack_rules(words, safe)
        check(
            safe.sum() == 8840096 and int(rules["br_flags"][0].sum()) == 6,
            "Tokenización inesperada",
        )
        del safe, raw

        def emit(n, table, edges):
            path, side = files(n)
            print(
                "Guardando prefijo verificado",
                n,
                "filas",
                len(table),
                "entradas",
                flush=True,
            )
            check(
                shutil.disk_usage(CACHE).free
                > table.nbytes + edges.nbytes + 100_000_000,
                "Falta espacio para el índice",
            )
            with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
                tmp_path = Path(tmp) / "memory.safetensors"
                # I64 conserva todos los bits de las claves ordenadas como U64.
                tensors = dict(
                    rules,
                    br_index=torch.from_numpy(table.view(np.int64)),
                    br_edges=torch.from_numpy(edges),
                )
                save_file(tensors, str(tmp_path), metadata={"format": "pt"})
                rec = {
                    "rows": n,
                    "prefix": PREFIX_SHA[n],
                    "records": len(table),
                    "edges": len(edges),
                    "sha256": digest(tmp_path),
                    "bytes": tmp_path.stat().st_size,
                }
                if path.exists():
                    verified(path, rec["sha256"])
                else:
                    tmp_path.rename(path)
            save(side, rec)
            records[n] = rec

        frozen_index(rows, todo, Continuations(words), PREFIX_SHA, emit)
    return {n: (files(n)[0], rec) for n, rec in records.items()}


def export(cut, token, entries):
    ck = f"ck_{int(cut):03d}"
    n = CAPS[cut]
    check(n == CUTS[cut][3][1] and n <= 500000, "Prefijo fuera de la PR 255")
    memory, rec = entries[n]
    dest = HF / ck
    manifest = ROOT / (ck + ".json")
    cfg = configuration(cut, rec)
    if manifest.exists():
        saved = read(manifest)
        check(
            saved["memory"] == rec
            and saved["files"][NETWORK] == CUTS[cut][1]
            and saved["files"][MEMORY] == rec["sha256"]
            and saved["files"]["tokenizer.json"] == TOKEN_SHA
            and saved["files"]["modeling_baciyelmo_real.py"]
            == hashlib.sha256(hf_source().encode("utf-8")).hexdigest()
            and read(dest / "config.json") == cfg,
            "Identidad de corte incorrecta",
        )
        check(
            set(saved["files"]) == {p.name for p in dest.iterdir()},
            "Han cambiado los archivos de " + ck,
        )
        for name, sha in saved["files"].items():
            verified(dest / name, sha)
        print("Corte recuperado", ck, flush=True)
        return saved
    path = network(cut)
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        work = Path(temp) / ck
        work.mkdir()
        module_files(work, cfg, token)
        for source, name in [(path, NETWORK), (memory, MEMORY)]:
            if source.stat().st_dev == work.stat().st_dev:
                os.link(source, work / name)
            else:
                shutil.copyfile(source, work / name)
        spec = write_index(work, cfg)
        saved = {
            "memory": rec,
            **spec,
            "files": {f.name: digest(f) for f in work.iterdir()},
        }
        check(
            saved["files"][NETWORK] == CUTS[cut][1]
            and saved["files"][MEMORY] == rec["sha256"],
            "Error al exportar los pesos",
        )
        if dest.exists():
            check(
                not dest.is_symlink()
                and set(saved["files"]) == {f.name for f in dest.iterdir()},
                "Exportación ajena en " + ck,
            )
            for name, sha in saved["files"].items():
                verified(dest / name, sha)
        else:
            work.rename(dest)
        save(manifest, saved)
    print("Corte sellado", ck, "filas", n, "SHA-256", rec["prefix"], flush=True)
    return saved


def miniature_cfg():
    return dict(
        configuration("100", {"records": 1, "edges": 1}),
        hidden_size=64,
        num_hidden_layers=4,
        attn_dim=64,
        head_dim=16,
        num_kv_heads=2,
        vocab_size=256,
        max_position_embeddings=64,
        moe_experts=8,
        moe_expert_dim=32,
        moe_shared_dim=48,
        lex_buckets=257,
        lex_dim=8,
        lex_ple_rank=8,
        engram_layers=[1, 2],
        engram_buckets=127,
        engram_dim=8,
        morph_dim=16,
        morph_vocab_size=256,
        morph_nnz=256,
        mos_rank=16,
        readout_layers=[1, 2],
        backout_layer=2,
        delta_dim=32,
        pointer_dim=32,
        ngram_sizes={str(i): [1, 2] for i in range(3, 8)},
    )


def observed(p, x):
    return np.take_along_axis(p[:, :-1], x[:, 1:, None], axis=-1)[:, :, 0].astype(
        np.float64
    )


def witnesses(x, p, table):
    """p tiene forma [lote, tiempo, vocabulario]. Devuelve dos mezclas y los índices."""
    depth, n, where, ids = match(table, x)
    actual = observed(p, x)
    y = np.pad(x[:, 1:], ((0, 0), (0, 1))).ravel()
    hits = np.bincount(where, weights=(ids == y[where]).astype(float), minlength=x.size)
    follow = (hits.reshape(x.shape) / np.maximum(n, 1))[:, :-1]
    result = {}
    for name, stay in (("independiente", 0.0), ("testigos", 0.94)):
        w = tracker(x, depth, n, actual, follow, stay)
        if stay:
            prior = [0.5, 0.5]
            mix = actual + w[:, :-1] * (follow - actual)
            w *= bayes(x, np.stack([actual, mix], -1), prior)[:, :, 1]
        result[name] = w
    return result, (depth, n, where, ids)


def apply_witnesses(p, w, details):
    _, n, where, ids = details
    q = p * (1.0 - w[:, :, None].astype(p.dtype))
    a = (w / np.maximum(n, 1)).ravel()[where]
    np.add.at(q.reshape(-1, q.shape[-1]), (where, ids), a)
    return q


def support(x, lex):
    safe, apostrophe, lexicon = lex
    ok = np.zeros_like(x, dtype=bool)
    ok[:, 2:] = ~(
        apostrophe[x[:, :-2]]
        | apostrophe[x[:, 1:-1]]
        | (x[:, :-2] <= 1)
        | (x[:, 1:-1] <= 1)
    )
    invalid = safe[x] & ok[:, :, None]
    stops, row, col = lexicon.locations(x)
    seen = stops[:, None] & ~lexicon.more[None, :]
    seen[row, col] = True
    return invalid, seen.reshape(invalid.shape)


def project(p, invalid, seen, odds):
    q = p.copy()
    if invalid is not None:
        q[invalid] *= 1.0 / 256
    if seen is not None:
        q[seen] *= odds
    q /= q.sum(-1, keepdims=True)
    return q


@torch.inference_mode()
def parity(net, ids):
    # Reconstrucción independiente con aritmética NumPy. Solo texto de prueba.
    lp, state, mix = Gen27W7ForCausalLM.forward(net, ids, details=True)
    tab = net.tables()
    c, terms = ng_gate(tab, ids, lp, state, mix)
    p = ng_full(tab, lp, c, terms).cpu().numpy()
    x = ids.cpu().numpy()
    table, (mask, apo, lex) = net.memory()
    invalid, seen = support(x, (mask.cpu().numpy(), apo, lex))
    q = project(p, invalid, seen, 1.65)
    weights, details = witnesses(x, q, table)
    ref = apply_witnesses(q, weights["testigos"], details)
    log = net(ids).logits
    check(
        torch.isfinite(log).all() and log.logsumexp(-1).abs().max() < 1e-5,
        "Salida no normalizada",
    )
    pred = log.exp()
    err = float(np.abs(pred.cpu().numpy() - ref).sum(-1).max())
    check(err < 1e-4, f"Salida distinta de la referencia {err}")
    t = ids.shape[1] // 2
    altered = ids.clone()
    altered[:, t:] = altered[:, t:].flip(-1)
    drift = (pred[:, :t] - net(altered).logits[:, :t].exp()).abs().sum(-1).max().item()
    check(drift < 1e-3, "Deriva de prefijo")
    # El orden de consultas no puede modificar la memoria ni las predicciones.
    repeat = (pred - net(ids).logits.exp()).abs().sum(-1).max().item()
    check(repeat < 1e-4, "Deriva entre ventanas")
    return {
        "max_l1_reference": err,
        "max_l1_future": drift,
        "max_l1_repeat": repeat,
        "hits": int((details[1] > 0).sum()),
    }


@torch.no_grad()
def test_hf(device):
    torch.manual_seed(101)
    cfg = miniature_cfg()
    batch = torch.tensor(
        [
            [1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] * 3,
            [1, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17] * 3,
        ]
    )
    small = batch.numpy().astype("<u2")
    words = [b"", b""] + [b"a" if i % 2 else b" b" for i in range(2, 256)]
    rules = np.zeros((256, 256), dtype=bool)
    rules[7, 77:99] = True
    lex = Continuations(words)
    hashes = {n: hashlib.sha256(small[:n]).hexdigest() for n in (1, 2)}
    snapshots = {}

    def emit(n, table, edges):
        snapshots[n] = (table.copy(), edges.copy())

    frozen_index(small, [1, 2], lex, hashes, emit)
    # La fila 2 cambia la continuación, pero no puede alterar el primer corte.
    alone = {}
    frozen_index(
        small[:1],
        [1],
        lex,
        hashes,
        lambda n, k, v: alone.update(table=k.copy(), edges=v.copy()),
    )
    np.testing.assert_array_equal(alone["table"], snapshots[1][0])
    np.testing.assert_array_equal(alone["edges"], snapshots[1][1])
    check(
        match(snapshots[1][0], batch[:1, :8].numpy())[1][0, 7] == 3,
        "Prefijo contaminado",
    )
    try:
        frozen_index(small[::-1].copy(), [1], lex, hashes, emit)
    except ValueError as e:
        check("Prefijo incorrecto" in str(e), "Fallo de prueba de orden")
    else:
        raise AssertionError("Aceptó otro orden de filas")
    table, edges = snapshots[2]
    cfg.update(br_records=len(table), br_edges=len(edges))
    model = BaciyelmoRealForCausalLM(Gen27W7Config(**cfg)).eval()
    model.reset_parameters()
    model.morph_indices.copy_(torch.arange(256))
    model.morph_offsets.copy_(torch.arange(257))
    tab = model.tables()
    for i in range(3, 8):
        k = str(i)
        h = context_key(batch[:1], i)[0, 7]
        tab["ng_ck" + k].fill_(h)
        tab["ng_pk" + k].copy_(h | torch.tensor([11, 12]))
        tab["ng_cs" + k].fill_(8)
        tab["ng_cb" + k].fill_(10)
        tab["ng_pa" + k].copy_(torch.tensor([3, 5]))
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d) / "ck_test"
        folder.mkdir()
        module_files(folder, cfg)
        save_file(
            {k: t for k, t in model.state_dict().items() if not k.startswith("br_")},
            str(folder / NETWORK),
            metadata={"format": "pt"},
        )
        tensors = dict(
            pack_rules(words, rules),
            br_index=torch.from_numpy(table.view(np.int64)),
            br_edges=torch.from_numpy(edges),
        )
        save_file(tensors, str(folder / MEMORY), metadata={"format": "pt"})
        write_index(folder, cfg)
        loaded = load_hf(folder, device)
        x = batch.to(device)
        result = parity(loaded, x)
        check(result["hits"] >= 4, "La memoria de prueba no actuó")
        a = loaded(x[:1]).logits
        torch.testing.assert_close(a, loaded(x).logits[:1], rtol=1e-5, atol=5e-5)
        for t in (1, 2, 9, 15, 30):
            torch.testing.assert_close(
                a[:, t - 1].exp(),
                loaded(x[:1, :t]).logits[:, -1].exp(),
                rtol=2e-4,
                atol=3e-6,
            )
        np.testing.assert_array_equal(loaded.memory()[0], table)
        np.testing.assert_array_equal(loaded.memory()[1][0].cpu().numpy(), rules)
        # Comprobar el reinicio del filtro incluso cuando hay una cita en curso.
        base = torch.randn(2, x.size(1), 256, device=device).softmax(-1)
        full = real_probs(base, x, *loaded.memory())
        reset = real_probs(base[:, 14:], x[:, 14:], *loaded.memory())
        torch.testing.assert_close(full[:, 14:], reset, atol=2e-6, rtol=3e-5)
        print(
            "OK",
            device,
            "· prefijos, orden, carga HF, causalidad, reinicio, masa, lote y paridad",
            result,
            flush=True,
        )


def upstream():
    repo = ROOT / "parametro-golfo"

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True
        ).strip()

    if not repo.exists():
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            clone = Path(temp) / "project"
            subprocess.run(["git", "init", "-q", str(clone)], check=True)
            for cmd in (
                ["fetch", "--depth=1", "--no-tags", OFFICIAL_REPO, OFFICIAL],
                ["checkout", "--detach", "-q", OFFICIAL],
            ):
                subprocess.run(["git", "-C", str(clone), *cmd], check=True)
            clone.rename(repo)
    check(
        git("rev-parse", "HEAD") == OFFICIAL and not git("status", "--porcelain"),
        "El evaluador local no corresponde a la revisión fijada",
    )
    token = repo / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    check(digest(token) == TOKEN_SHA, "Tokenizador distinto")
    for path in (
        "tokenizer/spanislm-16k-baseline/verify.py",
        "evals/bpb_heldout/tools/verify_bpb_heldout.py",
    ):
        subprocess.run([sys.executable, str(repo / path)], cwd=repo, check=True)
    return repo, token


def versions():
    from packaging.version import Version

    names = ["torch", "numpy", "transformers", "safetensors", "lm_eval", "datasets"]
    libs = {n: version(n) for n in names}
    check(
        libs["lm_eval"] == "0.4.13"
        and Version("4.57") <= Version(libs["transformers"]) < Version("5")
        and Version(libs["datasets"]) < Version("4.5"),
        "Se requiere lm_eval[hf]==0.4.13, transformers>=4.57,<5 y datasets<4.5",
    )
    return libs


def evaluate(repo, only_final=False):
    cmd = [
        sys.executable,
        str(repo / "evals/bpb_heldout/tools/evaluar_ejecucion.py"),
        str(HF),
        "--salida",
        str(RESULTS),
        "--batch-size",
        "1",
        "--device",
        "cuda",
        "--model-args-extra",
        "dtype=float32,trust_remote_code=True",
    ]
    if only_final:
        cmd += ["--cortes", "ck_100"]
    subprocess.run(cmd, cwd=repo, check=True)
    return read(RESULTS / "evolucion_bpb.json")


def package(repo, summary, meta):
    check(
        summary["completo"] and summary["examen_version"] == "v1.2-2026-12-28",
        "Examen incompleto o versión incorrecta",
    )
    verify_results(summary)
    scores = {}
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        dst = Path(temp) / "baciyelmo-v2-s101"
        subprocess.run(
            [
                sys.executable,
                str(repo / "leaderboard/preparar_envio.py"),
                "--nombre",
                dst.name,
                "--run",
                str(HF),
                "--eval",
                str(RESULTS),
                "--salida",
                str(dst),
            ],
            cwd=repo,
            stdout=subprocess.PIPE,
            check=True,
        )
        for row in summary["cortes"]:
            ck = row["corte"]
            result = read(dst / "bpb" / (ck + ".json"))
            for lang in ("es", "ca", "gl", "eu"):
                name = "spanislm_bpb_" + lang
                check(
                    float(row[lang])
                    == float(result["results"][name]["bits_per_byte,none"]),
                    "Resultado filtrado incompatible",
                )
            scores[ck] = {
                "results": result,
                "bpb": {k: row[k] for k in ("es", "ca", "gl", "eu", "ponderado")},
            }
    check(set(scores) == {f"ck_{int(n):03d}" for n in CUTS}, "Faltan cortes")
    report = dict(
        meta,
        status="complete",
        exam="v1.2",
        scores=scores,
        weighted=scores["ck_100"]["bpb"]["ponderado"],
    )
    content = json.dumps(report, ensure_ascii=False)
    check(
        not any(s in content for s in ("/home/", "/root/", "/Users/", "hf_token")),
        "El paquete contiene una ruta privada",
    )
    save(PACKAGE, report)
    print("Informe listo", PACKAGE, "· BPB final", report["weighted"], flush=True)


def verify_results(summary):
    expected = [f"ck_{int(c):03d}" for c in CAPS]
    check(
        [r["corte"] for r in summary["cortes"]] == expected,
        "Faltan cortes o se ha alterado el orden",
    )
    weights = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
    check(summary.get("pesos") == weights, "Ponderación diferente")
    for row in summary["cortes"]:
        value = sum(float(row[k]) * v for k, v in weights.items())
        check(
            math.isfinite(value)
            and value >= 0
            and abs(float(row["ponderado"]) - value) < 1e-12,
            "Descuadre en " + row["corte"],
        )


def smoke(cut):
    folder = HF / f"ck_{int(cut):03d}"
    tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
    check(
        len(tok) == VOCAB and tok.eos_token_id == 1 and tok.bos_token_id == 0,
        "Tokenizador inesperado",
    )
    x = tok(
        "El molino junto al río. Una tarde, el molino junto al río giró con el viento. "
        * 3,
        return_tensors="pt",
    ).input_ids.to("cuda")
    model = load_hf(folder, "cuda")
    check(
        model.config.max_position_embeddings == 1000
        and model.config.train_rows == CAPS[cut],
        "Contexto o prefijo incorrecto",
    )
    result = parity(model, x)
    result["allocated_peak_GiB"] = torch.cuda.max_memory_allocated() / 2**30
    print("Paridad HF", cut, result, flush=True)
    return result


def run():
    check(torch.cuda.is_available(), "Se requiere CUDA para evaluar")
    check(shutil.which("curl") and shutil.which("git"), "Faltan curl o git")
    libs = versions()
    HF.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    ident = {
        "script": digest(Path(__file__)),
        "official": OFFICIAL,
        "versions": libs,
        "device": torch.cuda.get_device_name(),
        "batch": 1,
        "precision": "float32",
        "context": 1000,
        "sources": {
            "repo": NG_REPO,
            "revision": NG_REV,
            "hashes": {k: v[1] for k, v in CUTS.items()},
        },
        "recipe": RECIPE,
        "training_set": {
            "revision": DATA_REV,
            "parquet_sha256": PARQUET_SHA,
            "binary_sha256": FIRST_SHA,
            "file": "data/train-00000-of-00004.parquet",
            "prefix_rows": CAPS,
            "prefix_sha256": {str(k): v for k, v in PREFIX_SHA.items()},
        },
        "seed_inherited": 101,
        "new_training_steps": 0,
        "inherited_training_flops_declared": 299411000000000000,
        "inherited_training_tokens_declared": 767042000,
        "inherited_repeated_rows_declared": 267042,
        "description": "PR 255 congelada, con reglas BPE, diccionario, testigos y protección bayesiana. Índice de enteros del primer fichero en orden. La construcción en CPU y la inferencia son costes adicionales.",
    }
    print("Examen Baciyelmo v2", ident, flush=True)
    manifest = ROOT / "serie.json"
    if manifest.exists():
        check(
            ident == read(manifest),
            "Serie incompatible. Conserva la carpeta de la serie anterior aparte.",
        )
    else:
        check(
            not PACKAGE.exists()
            and not RESULTS.exists()
            and not any(HF.iterdir())
            and not any(CACHE.iterdir()),
            "Hay resultados o pesos sin manifiesto. Consérvalos aparte.",
        )
        print(
            "Espacio disponible",
            round(shutil.disk_usage(ROOT).free / 1e9, 1),
            "GB. Prevé unos 40 GB libres.",
            flush=True,
        )
        save(manifest, ident)
    repo, token = upstream()
    out = {**ident, "exports": {}, "smoke": {}}
    t0 = time.monotonic()
    entries = memories(token)
    out["memory_session_s"] = time.monotonic() - t0
    gc.collect()
    # La receta y los cinco modelos quedan cerrados antes de puntuar el primero.
    for cut in CAPS:
        ck = f"ck_{int(cut):03d}"
        out["exports"][ck] = export(cut, token, entries)
    out["preparation_session_s"] = time.monotonic() - start
    for cut in ("100", "10", "25", "50", "75"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        out["smoke"][cut] = smoke(cut)
        gc.collect()
        torch.cuda.empty_cache()
    save(ROOT / "prefijos_y_pesos.json", out)
    print("Cinco cortes verificados. Examen v1.2, primero ck_100", flush=True)
    t0 = time.monotonic()
    final = evaluate(repo, True)
    check(
        len(final["cortes"]) == 1 and final["cortes"][0]["corte"] == "ck_100",
        "Resultado final ausente",
    )
    print("BPB oficial ck_100", final["cortes"][0]["ponderado"], flush=True)
    print(
        "Continuando con los demás cortes mediante la reanudación oficial", flush=True
    )
    summary = evaluate(repo)
    check(
        summary["final"]["ponderado"] == final["cortes"][0]["ponderado"],
        "El resultado de ck_100 cambió",
    )
    out["evaluation_session_s"] = time.monotonic() - t0
    out["session_s"] = time.monotonic() - start
    package(repo, summary, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("test", "evaluar"))
    args = parser.parse_args()
    os.environ.update(
        WANDB_MODE="disabled",
        HF_HUB_DISABLE_TELEMETRY="1",
        GIT_TERMINAL_PROMPT="0",
        TOKENIZERS_PARALLELISM="false",
    )
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(
        sys.byteorder == "little" and sys.version_info >= (3, 11),
        "Se necesita Python 3.11+ en una máquina little endian",
    )
    if args.command == "test":
        test_hf("cpu")
        if torch.cuda.is_available():
            test_hf("cuda")
        return
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "examen.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Ya hay un examen de Baciyelmo v2 en marcha.") from None
        check(torch.cuda.is_available(), "Se requiere CUDA para evaluar")
        versions()
        test_hf("cpu")
        test_hf("cuda")
        run()


if __name__ == "__main__":
    main()
