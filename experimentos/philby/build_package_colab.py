"""Build the 100% offline, sharded, deduplicated ck_100 package directly on Colab.

Combines:
- Base weights & co-trained ng_joint from #364 (Pablosc528/minigolfo-paola-conjunta)
- Wide routes (k=6,10,14,19,26), causal Ridge calibration & soporte.safetensors (#371, FranciscoAndreo)
- 0.95/0.05 ck_075 blend (#329/#355/#364) with shared 29-tensor tables__ (including corpus int16)
- Single special-token penalty (ln 256), zero network calls, shards <= 4.00 GB.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

from patch_golfo_ultra import patch_modeling_golfo_ultra

PAOLA_REPO = "Pablosc528/minigolfo-paola-conjunta"
PAOLA_REV = "2dbe8fe389a50f97dfce761d52dae6567e0e2ddf"
EXPECTED_TOK_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
EXPECTED_PREFIX_LEN = 500_500_000
EXPECTED_PREFIX_SHA256 = "cad2cfd4540c490ec3bc729b6ffc3702910699b935aad0b147d9c7de1e6eaa47"

SHARED_TABLE_KEYS = frozenset(
    [f"ng_{name}{c}" for c in range(3, 8) for name in ("ck", "cb", "cs", "pk", "pa")]
    + ["offset", "position", "bpe_pairs"]
)
NG_TABLE_KEYS = frozenset(
    f"ng_{name}{c}" for c in range(3, 8) for name in ("ck", "cb", "cs", "pk", "pa")
)

HERE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_soporte(work_dir: Path, out_soporte: Path) -> torch.Tensor:
    print("[1/5] Compiling asociar.cpp + building soporte.safetensors + extracting corpus from <=500,000 rows ...", flush=True)
    ref = HERE / "ref_371"
    assoc_bin = work_dir / "asociar"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-pthread", str(ref / "asociar.cpp"), "-o", str(assoc_bin)],
        check=True,
    )
    idx_cache = work_dir / "soporte_cache"
    idx_cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["MAREA_ASSOC_BUILDER"] = str(assoc_bin)
    cmd = [
        sys.executable,
        str(ref / "indices.py"),
        "--cache",
        str(idx_cache),
        "--rows",
        "500000",
        "--out",
        str(out_soporte),
    ]
    subprocess.run(cmd, env=env, check=True)

    # Verify exact SHA-256 of all 4 tensors against ref_371/indices.json
    fp = json.loads((ref / "indices.json").read_text(encoding="utf-8"))
    with safe_open(str(out_soporte), framework="np") as f:
        if set(f.keys()) != set(fp) or f.metadata() != {"rows": "500000"}:
            raise ValueError(f"Unexpected soporte keys/metadata: {f.keys()}, {f.metadata()}")
        for k, rec in fp.items():
            arr = f.get_tensor(k)
            got_sha = hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()
            if rec["dtype"] != arr.dtype.str or rec["shape"] != list(arr.shape) or rec["sha256"] != got_sha:
                raise ValueError(f"soporte tensor mismatch on {k}: {got_sha} != {rec['sha256']}")

    # Extract exact corpus int16[500500000] from verified shard_0_tokens.uint16
    tok_bin = idx_cache / "shard_0_tokens.uint16"
    raw_u16 = np.fromfile(str(tok_bin), dtype="<u2")
    if raw_u16.size != EXPECTED_PREFIX_LEN:
        raise ValueError(f"Unexpected shard_0_tokens length: {raw_u16.size}")
    corpus_np = raw_u16.astype(np.int16, copy=True)
    digest = hashlib.sha256(corpus_np).hexdigest()
    if digest != EXPECTED_PREFIX_SHA256:
        raise ValueError(f"Corpus SHA-256 mismatch: {digest} != {EXPECTED_PREFIX_SHA256}")
    shutil.rmtree(idx_cache, ignore_errors=True)
    print(f"      Verified soporte.safetensors ({out_soporte.stat().st_size:,} B) + corpus SHA-256={digest[:16]}...", flush=True)
    return torch.from_numpy(corpus_np)


def save_sharded_subset(
    src_path: Path,
    keys: list[str],
    out_dir: Path,
    prefix: str,
    max_shard_bytes: int = 4_000_000_000,
) -> tuple[int, int]:
    """Stream tensors from src_path into flat shards <= max_shard_bytes."""
    shards: list[list[str]] = []
    cur: list[str] = []
    cur_bytes = 0
    total_elems = 0
    total_bytes = 0

    with safe_open(str(src_path), framework="pt", device="cpu") as f:
        for k in keys:
            s = f.get_slice(k)
            shape = s.get_shape()
            elems = math.prod(shape) if shape else 1
            # Peek dtype size from tensor
            t = f.get_tensor(k)
            nbytes = t.numel() * t.element_size()
            del t
            if cur and cur_bytes + nbytes > max_shard_bytes:
                shards.append(cur)
                cur = []
                cur_bytes = 0
            cur.append(k)
            cur_bytes += nbytes
            total_elems += elems
            total_bytes += nbytes
        if cur:
            shards.append(cur)

        n_shards = len(shards)
        weight_map: dict[str, str] = {}
        for idx, shard_keys in enumerate(shards, 1):
            base_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            full_name = f"{prefix}{base_name}"
            tensors = {k: f.get_tensor(k) for k in shard_keys}
            save_file(tensors, str(out_dir / full_name))
            del tensors
            for k in shard_keys:
                weight_map[k] = base_name
            sz = (out_dir / full_name).stat().st_size
            print(f"      Wrote {full_name}: {sz:,} B ({len(shard_keys)} tensors)", flush=True)

    index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": weight_map,
    }
    (out_dir / f"{prefix}model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return total_elems, total_bytes


def verify_shared_tables_identical(final_sf: Path, prev_sf: Path) -> None:
    print("[3/6] Verifying all 28 posthoc_buffers are byte-identical between ck_100 and prev__ ...", flush=True)
    with safe_open(str(final_sf), framework="pt", device="cpu") as f1, safe_open(
        str(prev_sf), framework="pt", device="cpu"
    ) as f2:
        for k in sorted(SHARED_TABLE_KEYS):
            t1 = f1.get_tensor(k)
            t2 = f2.get_tensor(k)
            if t1.dtype != t2.dtype or t1.shape != t2.shape or not torch.equal(t1, t2):
                raise ValueError(f"Shared table {k!r} differs between ck_100 and prev__!")
            del t1, t2
    print("      Confirmed: all 28 posthoc_buffers are 100% bit-identical!", flush=True)


def save_shared_tables(final_sf: Path, corpus: torch.Tensor, out_dir: Path, prefix: str = "tables__") -> tuple[int, int]:
    print("[4/6] Writing deduplicated tables__ shards (25 ng_* in shard 1, phrase+bpe+corpus in shard 2) ...", flush=True)
    weight_map: dict[str, str] = {}
    total_elems = 0
    total_bytes = 0

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"

    with safe_open(str(final_sf), framework="pt", device="cpu") as f:
        s1 = {k: f.get_tensor(k) for k in sorted(NG_TABLE_KEYS)}
        for k, v in s1.items():
            weight_map[k] = s1_name
            total_elems += v.numel()
            total_bytes += v.numel() * v.element_size()
        save_file(s1, str(out_dir / f"{prefix}{s1_name}"))
        del s1
        print(f"      Wrote {prefix}{s1_name}: {(out_dir / f'{prefix}{s1_name}').stat().st_size:,} B", flush=True)

        s2 = {k: f.get_tensor(k) for k in ("offset", "position", "bpe_pairs")}
        s2["corpus"] = corpus
        for k, v in s2.items():
            weight_map[k] = s2_name
            total_elems += v.numel()
            total_bytes += v.numel() * v.element_size()
        save_file(s2, str(out_dir / f"{prefix}{s2_name}"))
        del s2
        print(f"      Wrote {prefix}{s2_name}: {(out_dir / f'{prefix}{s2_name}').stat().st_size:,} B", flush=True)

    index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": weight_map,
    }
    (out_dir / f"{prefix}model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return total_elems, total_bytes


def count_all_safetensors_params(ck_dir: Path) -> tuple[int, int]:
    elems = 0
    nbytes = 0
    for sf in sorted(ck_dir.glob("*.safetensors")):
        nbytes += sf.stat().st_size
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                shape = f.get_slice(k).get_shape()
                elems += math.prod(shape) if shape else 1
    return elems, nbytes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True, help="Temporary work directory on Colab disk")
    ap.add_argument("--out", type=Path, required=True, help="Output root directory (creates out/ck_100/)")
    ap.add_argument("--keep-raw", action="store_true", help="Do not delete downloaded raw #364 ck_100 files")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--pen-especiales", type=float, default=math.log(256.0))
    args = ap.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    out_ck = args.out / "ck_100"
    if out_ck.exists():
        raise FileExistsError(f"Destination {out_ck} already exists; remove it first.")
    out_ck.mkdir(parents=True)

    # 0. Download #364 ck_100 files
    print("[0/5] Downloading #364 ck_100 files ...", flush=True)
    raw_dir = args.work / "raw_364_ck100"
    raw_dir.mkdir(parents=True, exist_ok=True)

    paola_files = [
        "config.json",
        "configuration_golfo_ultra.py",
        "modeling_golfo_ultra.py",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "model.safetensors",
        "prev__model.safetensors",
    ]
    for fname in paola_files:
        hf_hub_download(
            PAOLA_REPO,
            f"ck_100/{fname}",
            revision=PAOLA_REV,
            local_dir=str(raw_dir),
        )
    raw_ck = raw_dir / "ck_100"

    # Verify tokenizer SHA-256
    tok_sha = sha256_file(raw_ck / "tokenizer.json")
    if tok_sha != EXPECTED_TOK_SHA256:
        raise ValueError(f"Tokenizer SHA-256 mismatch: {tok_sha}")

    # 1. Build soporte.safetensors strictly from <=500k rows + extract verified corpus int16
    soporte_out = out_ck / "soporte.safetensors"
    corpus = build_soporte(args.work, soporte_out)

    # 3. Verify 28 shared tables identical
    final_sf = raw_ck / "model.safetensors"
    prev_sf = raw_ck / "prev__model.safetensors"
    verify_shared_tables_identical(final_sf, prev_sf)

    # 4. Write shared tables__ shards (including corpus)
    save_shared_tables(final_sf, corpus, out_ck, prefix="tables__")
    del corpus

    # 5. Write sharded final__ and prev__ (neural + gates ONLY, excluding SHARED_TABLE_KEYS)
    print("[5/6] Writing sharded final__ and prev__ (neural+gates only, <=4.00 GB/shard) ...", flush=True)
    with safe_open(str(final_sf), framework="pt", device="cpu") as f:
        final_keys = sorted(k for k in f.keys() if k not in SHARED_TABLE_KEYS)
    with safe_open(str(prev_sf), framework="pt", device="cpu") as f:
        prev_keys = sorted(k for k in f.keys() if k not in SHARED_TABLE_KEYS)
    if final_keys != prev_keys:
        raise ValueError("final__ and prev__ neural+gates key sets differ!")

    save_sharded_subset(final_sf, final_keys, out_ck, prefix="final__")
    save_sharded_subset(prev_sf, prev_keys, out_ck, prefix="prev__")

    # 6. Write patched Python modules, config.json, and official tokenizer files
    print("[6/6] Writing patched Python modules, config.json, tokenizer, and freeing raw #364 disk ...", flush=True)
    patched_gu = patch_modeling_golfo_ultra((raw_ck / "modeling_golfo_ultra.py").read_bytes(), verify_sha=True)
    (out_ck / "modeling_golfo_ultra.py").write_bytes(patched_gu)
    shutil.copyfile(raw_ck / "configuration_golfo_ultra.py", out_ck / "configuration_golfo_ultra.py")
    shutil.copyfile(HERE / "modeling_paola_afinidad_offline.py", out_ck / "modeling_paola_afinidad_offline.py")
    for tok_file in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copyfile(raw_ck / tok_file, out_ck / tok_file)

    raw_cfg = json.loads((raw_ck / "config.json").read_text(encoding="utf-8"))
    prev_cfg = dict(raw_cfg["e7_prev_config"])
    final_cfg = {
        k: v
        for k, v in raw_cfg.items()
        if not k.startswith("e7_")
        and k not in ("posthoc_buffers", "prefix_length", "prefix_sha256", "architectures", "auto_map")
    }
    final_cfg["architectures"] = ["GolfoUltraForCausalLM"]
    final_cfg["auto_map"] = {
        "AutoConfig": "configuration_golfo_ultra.GolfoUltraConfig",
        "AutoModelForCausalLM": "modeling_golfo_ultra.GolfoUltraForCausalLM",
    }
    for drop_k in ("posthoc_buffers", "prefix_length", "prefix_sha256"):
        prev_cfg.pop(drop_k, None)

    root_cfg = {
        "architectures": ["PaolaAfinidadOfflineForCausalLM"],
        "auto_map": {
            "AutoConfig": "modeling_paola_afinidad_offline.PaolaAfinidadOfflineConfig",
            "AutoModelForCausalLM": "modeling_paola_afinidad_offline.PaolaAfinidadOfflineForCausalLM",
        },
        "model_type": "paola_afinidad_offline",
        "vocab_size": 16384,
        "max_position_embeddings": 1000,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "use_cache": False,
        "torch_dtype": "float32",
        "alpha": float(args.alpha),
        "pen_especiales": float(args.pen_especiales),
        "affinity": {"routes": "w_gain", "early": True, "coeff": [1.5, 1.5, 1.5]},
        "lexical_rule": "tema-ptv",
        "final_prefix": "final__",
        "prev_prefix": "prev__",
        "tables_prefix": "tables__",
        "soporte_file": "soporte.safetensors",
        "posthoc_table_device": "auto",
        "soporte_device": "auto",
        "posthoc_width": 1001,
        "prefix_length": EXPECTED_PREFIX_LEN,
        "prefix_sha256": EXPECTED_PREFIX_SHA256,
        "final_config": final_cfg,
        "prev_config": prev_cfg,
    }
    (out_ck / "config.json").write_text(
        json.dumps(root_cfg, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    total_elems, total_bytes = count_all_safetensors_params(out_ck)
    summary = {
        "parametros_totales": total_elems,
        "safetensors_bytes": total_bytes,
        "alpha": args.alpha,
        "pen_especiales": args.pen_especiales,
        "tokenizer_sha256": tok_sha,
        "prefix_sha256": EXPECTED_PREFIX_SHA256,
        "soporte_sha256": sha256_file(soporte_out),
    }
    (args.work / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE! ck_100 built at {out_ck}", flush=True)
    print(f"  parametros.totales = {total_elems:,}", flush=True)
    print(f"  safetensors bytes  = {total_bytes:,} ({total_bytes / 1e9:.4f} GB)", flush=True)

    if not args.keep_raw:
        print("Cleaning raw #364 ck_100 download to reclaim ~27 GB disk ...", flush=True)
        shutil.rmtree(raw_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
