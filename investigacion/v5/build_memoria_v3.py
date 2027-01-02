"""Construye y empaqueta los 5 cortes de Golfo-Titán v5 + Memoria Exacta v3 en la Spark GB10 (0 €).

Usa enlaces duros (hardlinks) para `model-00001-of-00002.safetensors` (base v2.1) y comparte el shard
`model-00002-of-00002.safetensors` de 500.000 filas entre `ck_075` y `ck_100` para ahorrar ~28 GB de disco.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from memoria_v3 import (
    build_v3_prefix_indices,
    byte_words_and_merges,
    compute_bpe_safe_conflicts,
    inject_memv3_into_modeling_file,
    pack_bpe_and_flags,
)

# Filas vistas exactas de golfo-titan-v5-s102 (11.888 pasos × 64, wrap=500.000)
DEFAULT_CAPS = {
    "ck_010": 76_032,
    "ck_025": 190_208,
    "ck_050": 380_416,
    "ck_075": 500_000,
    "ck_100": 500_000,
}


def _safetensors_meta(path: Path) -> tuple[list[str], int, int]:
    keys = []
    numel = 0
    with safe_open(str(path), framework="pt") as f:
        for k in f.keys():
            keys.append(k)
            n = 1
            for d in f.get_slice(k).get_shape():
                n *= d
            numel += n
    return keys, numel, path.stat().st_size


def package_v3_cut(
    base_ck: Path,
    dst_ck: Path,
    shard2_path: Path,
    n_records: int,
    n_edges: int,
    utf8_states: int = 12,
    utf8_unknown: int = 11,
    interp_ck075: Path | None = None,
    interp_alpha: float = 0.8,
) -> dict:
    if dst_ck.exists():
        shutil.rmtree(dst_ck)
    dst_ck.mkdir(parents=True, exist_ok=True)

    # 1) Código autocontenido modeling_v5_memv3.py + tokenizador oficial
    src_mod = base_ck / "modeling_v5_memv2.py"
    assert src_mod.is_file(), f"Falta {src_mod}"
    inject_memv3_into_modeling_file(src_mod, dst_ck / "modeling_v5_memv3.py")
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (base_ck / fn).is_file():
            shutil.copyfile(base_ck / fn, dst_ck / fn)

    # 2) Shard 1 (base o interpolado 0.8*ck_100 + 0.2*ck_075 en pesos neuronales flotantes) y Shard 2 (hardlink)
    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    if interp_ck075 is not None:
        sd100 = load_file(str(base_ck / "model.safetensors"))
        sd075 = load_file(str(interp_ck075 / "model.safetensors"))
        n_interp = 0
        for k, v in sd100.items():
            if (not k.startswith(("mv2_", "mv3_"))) and v.is_floating_point() and k in sd075:
                sd100[k] = (interp_alpha * v.float() + (1.0 - interp_alpha) * sd075[k].float()).to(v.dtype)
                n_interp += 1
        del sd075
        save_file(sd100, str(dst_ck / s1_name))
        del sd100
        print(f"[INTERP {dst_ck.name}] Interpolados {n_interp} tensores neuronales ({interp_alpha:.2f}/{1.0-interp_alpha:.2f})", flush=True)
    else:
        os.link(base_ck / "model.safetensors", dst_ck / s1_name)
    os.link(shard2_path, dst_ck / s2_name)

    # 3) Índice estándar HF model.safetensors.index.json
    k1, n1, b1 = _safetensors_meta(dst_ck / s1_name)
    k2, n2, b2 = _safetensors_meta(dst_ck / s2_name)
    wmap = {k: s1_name for k in k1}
    wmap.update({k: s2_name for k in k2})
    index_obj = {"metadata": {"total_size": int(b1 + b2)}, "weight_map": wmap}
    (dst_ck / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")

    # 4) config.json actualizado a GolfoTitanV5ConfigMemV3
    cfg = json.loads((base_ck / "config.json").read_text(encoding="utf-8"))
    cfg["model_type"] = "golfo_titan_v5_memv3"
    cfg["mv3_records"] = int(n_records)
    cfg["mv3_edges"] = int(n_edges)
    cfg["mv3_bpe_pen"] = 1.0 / 256.0
    cfg["mv3_lex_boost"] = 1.65
    cfg["mv3_stay"] = 0.94
    cfg["mv3_utf8_states"] = int(utf8_states)
    cfg["mv3_utf8_unknown"] = int(utf8_unknown)
    cfg["auto_map"] = {
        "AutoConfig": "modeling_v5_memv3.GolfoTitanV5ConfigMemV3",
        "AutoModelForCausalLM": "modeling_v5_memv3.GolfoTitanV5ForCausalLMMemV3",
    }
    (dst_ck / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return {
        "safetensors_numel": int(n1 + n2),
        "base_numel": int(n1),
        "v3_numel": int(n2),
        "mv3_records": int(n_records),
        "mv3_edges": int(n_edges),
        "interp_alpha": interp_alpha if interp_ck075 is not None else 1.0,
        "total_gb": round((b1 + b2) / 1e9, 3),
    }


def main():
    ap = argparse.ArgumentParser(description="Construye los 5 cortes Golfo-Titán v5 + Memoria Exacta v3 en CPU")
    ap.add_argument("--base-dir", type=Path, required=True, help="Carpeta con ck_010..ck_100 de v2.1")
    ap.add_argument("--out-dir", type=Path, required=True, help="Carpeta destino con ck_010..ck_100 de v3")
    ap.add_argument("--cache-dir", type=Path, default=Path("resultados/frontera/cache"))
    ap.add_argument("--tok", type=Path, default=Path("tokenizer/spanislm-16k-baseline/tokenizer.json"))
    ap.add_argument("--shards-only", action="store_true", help="Solo construye _v3_shards sin empaquetar aún")
    ap.add_argument("--package-only", action="store_true", help="Empaqueta los 5 cortes desde _v3_shards existentes (inyecta DFA UTF-8 si falta)")
    ap.add_argument("--interp-ck100", type=float, default=0.8, help="Peso de ck_100 en 0.8*ck_100+0.2*ck_075 (1.0=sin interpolar)")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = args.out_dir / "_v3_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    cap_to_cuts: dict[int, list[str]] = {}
    for ck, cap in DEFAULT_CAPS.items():
        cap_to_cuts.setdefault(cap, []).append(ck)
    unique_caps = sorted(cap_to_cuts.keys())
    report: dict = {"base_dir": str(args.base_dir), "caps": DEFAULT_CAPS, "interp_ck100": args.interp_ck100, "cuts": {}}

    print("[1/3] Calculando máscara BPE y DFA UTF-8 RFC 3629 del tokenizador oficial...", flush=True)
    words, merges = byte_words_and_merges(args.tok)
    safe_mask = compute_bpe_safe_conflicts(merges, words)
    rules = pack_bpe_and_flags(words, safe_mask)
    u_states = int(rules["utf8_n_states"])
    u_unk = int(rules["utf8_unknown_idx"])
    print(f"  Conflictos BPE seguros: {int(safe_mask.sum()):,} | DFA UTF-8: {u_states} estados (u0={u_unk}) ({time.monotonic()-t0:.1f}s)", flush=True)

    if args.package_only:
        for stop in unique_caps:
            s2_path = shards_dir / f"v3_cap_{stop}.safetensors"
            with safe_open(str(s2_path), framework="pt") as f:
                keys_s2 = set(f.keys())
                n_rec = int(f.get_slice("mv3_index").get_shape()[0])
                n_edg = int(f.get_slice("mv3_edges").get_shape()[0])
            if "mv3_utf8_next" not in keys_s2:
                sd2 = load_file(str(s2_path))
                sd2["mv3_utf8_next"] = rules["mv3_utf8_next"]
                sd2["mv3_utf8_allowed"] = rules["mv3_utf8_allowed"]
                tmp_s2 = s2_path.with_suffix(".safetensors.tmp")
                save_file(sd2, str(tmp_s2))
                del sd2
                os.replace(tmp_s2, s2_path)
            for ck in cap_to_cuts[stop]:
                use_interp = (ck == "ck_100") and (args.interp_ck100 < 0.9999)
                info = package_v3_cut(
                    args.base_dir / ck,
                    args.out_dir / ck,
                    s2_path,
                    n_rec,
                    n_edg,
                    utf8_states=u_states,
                    utf8_unknown=u_unk,
                    interp_ck075=(args.base_dir / "ck_075") if use_interp else None,
                    interp_alpha=args.interp_ck100,
                )
                report["cuts"][ck] = info
                print(f"[PACKAGED {ck}] numel={info['safetensors_numel']:,} ({info['total_gb']} GB)", flush=True)
        report["elapsed_s"] = round(time.monotonic() - t0, 1)
        (args.out_dir / "memoria_v3_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("[3/3] MEMORIA_V3_BUILD_DONE:", json.dumps(report, indent=2), flush=True)
        return

    meta_s0 = json.loads((args.cache_dir / "shard_0.json").read_text(encoding="utf-8"))
    n_s0 = int(meta_s0["num_rows"])
    tok_mm = np.memmap(args.cache_dir / "shard_0_tokens.uint16", dtype=np.uint16, mode="r", shape=(n_s0, 1001))

    def on_emit(stop: int, idx_u64: np.ndarray, edges_i64: np.ndarray):
        s2_path = shards_dir / f"v3_cap_{stop}.safetensors"
        sd = {
            "mv3_index": torch.from_numpy(idx_u64.view(np.int64)),
            "mv3_edges": torch.from_numpy(edges_i64.astype(np.int64, copy=False)),
            "mv3_bpe": rules["mv3_bpe"],
            "mv3_flags": rules["mv3_flags"],
            "mv3_utf8_next": rules["mv3_utf8_next"],
            "mv3_utf8_allowed": rules["mv3_utf8_allowed"],
        }
        save_file(sd, str(s2_path))
        if not args.shards_only:
            for ck in cap_to_cuts[stop]:
                use_interp = (ck == "ck_100") and (args.interp_ck100 < 0.9999)
                info = package_v3_cut(
                    args.base_dir / ck,
                    args.out_dir / ck,
                    s2_path,
                    n_records=int(idx_u64.size),
                    n_edges=int(edges_i64.size),
                    utf8_states=u_states,
                    utf8_unknown=u_unk,
                    interp_ck075=(args.base_dir / "ck_075") if use_interp else None,
                    interp_alpha=args.interp_ck100,
                )
                report["cuts"][ck] = info
                print(f"[PACKAGED {ck}] numel={info['safetensors_numel']:,} ({info['total_gb']} GB)", flush=True)

    print("[2/3] Indexando prefijo oficial de shard 0 (<= 500.000 filas) en una pasada...", flush=True)
    build_v3_prefix_indices(tok_mm, unique_caps, words, on_emit)

    report["elapsed_s"] = round(time.monotonic() - t0, 1)
    (args.out_dir / "memoria_v3_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("[3/3] MEMORIA_V3_BUILD_DONE:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
