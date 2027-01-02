"""Evaluate one complete checkpoint using the four official BPB tasks."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from recipe import (
    BASE,
    CORE_FILE,
    CUTS,
    HERE,
    OUTPUT,
    PHRASE_FILE,
    PHRASE_REVISION,
    PHRASE_SHA,
    PHRASES,
    REVISION,
    ROOT,
    SPLITS,
    TOKENIZER_SHA,
    WINDOW,
    sha256,
    verify,
)

EXAM = ROOT / "evals/bpb_heldout"
MANIFEST_SHA = "cf394a23c34a9208946d5ddb951392390805021fc378e54538f35bc8cb8d99d4"
sys.path.insert(0, str(EXAM / "tools"))
from bpb_ponderado import PESOS, validar_bpb


def verify_checkpoint(checkpoint: Path) -> dict:
    verify(checkpoint / "modeling_megafusion.py", sha256(HERE / "modeling_megafusion.py"))
    verify(checkpoint / "tokenizer.json", TOKENIZER_SHA)
    cfg = json.loads((checkpoint / "config.json").read_text())
    tokenizer = json.loads((checkpoint / "tokenizer_config.json").read_text())
    if not (
        cfg["ns5_cut"] in CUTS
        and cfg["ns5_source"] == f"{BASE}@{REVISION}"
        and cfg["br_source"] == f"{PHRASES}@{PHRASE_REVISION}"
        and cfg["br_rows"] == SPLITS[cfg["ns5_cut"]][-1]
        and 0 < cfg["br_pivot"] < cfg["br_records"]
        and cfg["br_sha256"] == PHRASE_SHA[cfg["ns5_cut"]]
        and cfg["model_type"] == "megafusion_ns5"
        and cfg["max_position_embeddings"] == WINDOW
        and cfg["vocab_size"] == 16_384
        and cfg["eos_token_id"] == 1
        and cfg["bos_token_id"] == 0
        and cfg["auto_map"]
        == {
            "AutoConfig": "modeling_megafusion.MegaFusionConfig",
            "AutoModelForCausalLM": "modeling_megafusion.MegaFusionForCausalLM",
        }
        and tokenizer.get("tokenizer_class") == "PreTrainedTokenizerFast"
        and tokenizer.get("model_max_length") == WINDOW
        and "auto_map" not in tokenizer
    ):
        raise ValueError(f"Unexpected checkpoint metadata: {checkpoint}")
    from safetensors import safe_open

    manifest = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    mapping = {}
    for shard in (CORE_FILE, PHRASE_FILE):
        with safe_open(checkpoint / shard, framework="np") as src:
            names = src.keys()
            for name in names:
                if name in mapping or name.startswith("br_") != (shard == PHRASE_FILE):
                    raise ValueError(f"Unexpected tensor in {shard}: {name}")
                mapping[name] = shard
    if mapping != manifest["weight_map"] or (checkpoint / "model.safetensors").exists():
        raise ValueError("Inconsistent safetensors index")
    verify(checkpoint / PHRASE_FILE, cfg["br_sha256"])
    return cfg


def read_score(results: Path) -> dict:
    files = list(results.rglob("results_*.json")) if results.is_dir() else [results]
    if len(files) != 1:
        raise ValueError(f"Expected one lm-eval result in {results}, got {len(files)}")
    frozen = json.loads(verify(EXAM / "data/manifest.json", MANIFEST_SHA).read_text())
    run = json.loads(files[0].read_text())
    bpb = validar_bpb(run, frozen)
    return {
        "exam": frozen["version"],
        "bpb": bpb,
        "weighted_bpb": sum(PESOS[k] * bpb[k] for k in PESOS),
        "n_docs": sum(run["n-samples"][f"spanislm_bpb_{k}"]["effective"] for k in PESOS),
        "result_sha256": sha256(files[0]),
    }


def evaluate(checkpoint: Path, out: Path, device: str) -> dict:
    for package, version in (("lm_eval", "0.4.13"), ("transformers", "4.57.6"), ("datasets", "4.4.2")):
        if importlib.metadata.version(package) != version:
            raise RuntimeError(f"Expected {package}=={version}")
    cfg = verify_checkpoint(checkpoint)
    verify(EXAM / "data/manifest.json", MANIFEST_SHA)
    subprocess.run([sys.executable, str(EXAM / "tools/verify_bpb_heldout.py")], check=True)
    dest = out / "eval" / cfg["ns5_cut"]
    dest.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    if "," in str(checkpoint):
        raise ValueError("lm-eval model paths cannot contain commas")
    start = time.monotonic()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lm_eval",
            "--model",
            "hf",
            "--model_args",
            f"pretrained={checkpoint},prefix_token_id=1,trust_remote_code=True,dtype=float32",
            "--tasks",
            "spanislm_bpb_heldout",
            "--include_path",
            str(EXAM / "tasks"),
            "--batch_size",
            "1",
            "--device",
            device,
            "--output_path",
            str(dest),
            "--log_samples",
        ],
        check=True,
        env=env,
    )
    score = read_score(dest)
    score.update(cut=cfg["ns5_cut"], elapsed_seconds=time.monotonic() - start)
    score["weights_sha256"] = sha256(checkpoint / CORE_FILE)
    score["phrase_sha256"] = cfg["br_sha256"]
    score["config_sha256"] = sha256(checkpoint / "config.json")
    score["code_sha256"] = sha256(checkpoint / "modeling_megafusion.py")
    (dest / "score.json").write_text(json.dumps(score, indent=2) + "\n")
    print(json.dumps(score, ensure_ascii=False), flush=True)
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    evaluate(args.checkpoint.resolve(), args.out.resolve(), args.device)


if __name__ == "__main__":
    main()
