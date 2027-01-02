"""Audit all five fits and recompute BPB from the per-document lm-eval records."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

from evaluate import EXAM, read_score, verify_checkpoint
from flops_audit_megafusion import ledger
from recipe import (
    BATCH,
    CORE_FILE,
    CUTS,
    EPOCHS,
    HERE,
    OUTPUT,
    PHRASE_FILE,
    PHRASE_REVISION,
    PHRASE_SHA,
    REVISION,
    ROOT,
    SEED,
    SPLITS,
    TRAIN_REVISION,
    WEIGHTS_SHA,
    sha256,
    verify,
)
from safetensors import safe_open
from train_megafusion import recipe_id, write_json

sys.path.insert(0, str(EXAM / "tools"))
from contexto_core import bpb_por_grupo, cargar_manifiesto, cargar_run, validar_run


def audit_documents(folder: Path, frozen: dict) -> dict:
    score = read_score(folder)
    run = cargar_run(folder)
    errors, warnings = validar_run(run, frozen)
    if errors or warnings:
        raise ValueError(f"{folder.name}: {(errors + warnings)[:5]}")
    if run["model_args"].get("dtype") != "float32":
        raise ValueError(f"{folder.name}: missing FP32 evaluation")
    grouped = bpb_por_grupo(run["docs"], lambda doc: doc["lang"])
    for lang, spec in frozen["languages"].items():
        hashes = Counter(
            hashlib.sha256(doc["text"].encode()).hexdigest() for doc in run["docs"] if doc["lang"] == lang
        )
        if hashes != Counter(spec["doc_sha256"]) or grouped[lang]["bytes"] != spec["bytes"]:
            raise ValueError(f"Different documents for {lang}")
        if abs(grouped[lang]["bpb"] - score["bpb"][lang]) > 1e-10:
            raise ValueError(f"Per-document totals differ for {lang}")
    return score


def audit_fit(out: Path, cut: str) -> dict:
    folder = out / "fit" / cut
    fit = json.loads((folder / "fit.json").read_text())
    expected = {
        "cut": cut,
        "seed": SEED,
        "recipe_id": recipe_id(cut),
        "revision": REVISION,
        "train_revision": TRAIN_REVISION,
        "split": list(SPLITS[cut]),
        "source_sha256": WEIGHTS_SHA[cut],
        "phrase_revision": PHRASE_REVISION,
        "phrase_sha256": PHRASE_SHA[cut],
        "ledger": ledger(),
        "epochs": EPOCHS,
        "batch": BATCH,
        "rows": SPLITS[cut][2] - SPLITS[cut][1],
        "average": [0.8, 0.2] if cut == "ck_100" else None,
    }
    for k, v in expected.items():
        if fit.get(k) != v:
            raise ValueError(f"{cut}: wrong fit metadata for {k}")
    verify(folder / "confidence.safetensors", fit["confidence_sha256"])
    checks = fit["checks"]
    if set(checks) != {"batch", "future", "prefix", "eos", "normalization"} or not all(
        0 <= value < 1e-5 for value in checks.values()
    ):
        raise ValueError(f"{cut}: failed causal checks")
    if len(fit["train_nll"]) != EPOCHS or not all(math.isfinite(x) for x in fit["train_nll"]):
        raise ValueError(f"{cut}: incomplete training")
    return fit


def verify_run(out: Path, check_weights: bool, reference: Path | None = None) -> dict:
    frozen = cargar_manifiesto(ROOT)
    budget = ledger()
    cuts = {}
    local_code = sha256(HERE / "modeling_megafusion.py")
    report_file = out / "run.json"
    job = json.loads(report_file.read_text()) if report_file.is_file() else None
    if job is not None and (not job["complete"] or set(job["scores"]) != set(CUTS) or job["errors"]):
        raise ValueError("Incomplete Kaggle job")
    for cut in CUTS:
        fit = audit_fit(out, cut)
        folder = out / "eval" / cut
        data = audit_documents(folder, frozen)
        saved = json.loads((folder / "score.json").read_text())
        if job is not None and saved != job["scores"][cut]:
            raise ValueError(f"{cut}: consolidated report disagrees with score.json")
        if (
            saved["cut"] != cut
            or saved["code_sha256"] != local_code
            or saved["phrase_sha256"] != PHRASE_SHA[cut]
            or any(saved[k] != v for k, v in data.items())
        ):
            raise ValueError(f"{cut}: unverified score or model code")
        if check_weights:
            cfg = verify_checkpoint(out / cut)
            if cfg["ns5_cut"] != cut:
                raise ValueError("Wrong checkpoint directory")
            verify(out / cut / "config.json", saved["config_sha256"])
            verify(out / cut / CORE_FILE, saved["weights_sha256"])
            elements = 0
            for shard in (CORE_FILE, PHRASE_FILE):
                with safe_open(out / cut / shard, framework="pt", device="cpu") as src:
                    names = src.keys()
                    elements += sum(math.prod(src.get_slice(k).get_shape()) for k in names)
            if cut == "ck_100" and elements != budget["safetensors_elements_final"]:
                raise ValueError(f"Final safetensors element count mismatch: {elements}")
            data["safetensors_elements"] = elements
        data.update(
            weights_sha256=saved["weights_sha256"],
            phrase_sha256=saved["phrase_sha256"],
            config_sha256=saved["config_sha256"],
            confidence_sha256=fit["confidence_sha256"],
            numerical_checks=fit["checks"],
            device=fit["device"],
            peak_reserved_bytes=fit["peak_reserved_bytes"],
            extraction_seconds=fit["extraction_seconds"],
            fit_seconds=fit["fit_seconds"],
            evaluation_seconds=saved["elapsed_seconds"],
        )
        if reference is not None:
            base = read_score(reference / f"{cut}.json")
            data["reference_bpb"] = base["weighted_bpb"]
            data["delta_bpb"] = data["weighted_bpb"] - base["weighted_bpb"]
        cuts[cut] = data
        print(f"{cut} verified, BPB {data['weighted_bpb']:.8f}", flush=True)
    return {
        "model": "Mega-Fusion NS5",
        "base_revision": REVISION,
        "phrase_revision": PHRASE_REVISION,
        "code_sha256": local_code,
        "seed": SEED,
        "ledger": budget,
        "weights_verified": check_weights,
        "cuts": cuts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--check-weights", action="store_true")
    parser.add_argument("--reference", type=Path, help="Directory of five public ck_*.json BPB files")
    args = parser.parse_args()
    result = verify_run(args.out, args.check_weights, args.reference)
    write_json(args.out / "verified.json", result)
