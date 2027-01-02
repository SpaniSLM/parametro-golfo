"""Fit only the causal memory correction of Mega-Fusion NS5, or replay a saved fit."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import torch
from flops_audit_megafusion import (
    CONFIDENCE_PARAMETERS,
    GATE_PARAMETERS,
    NEURAL_PARAMETERS,
    ledger,
)
from modeling_megafusion import (
    MegaFusionConfig,
    MegaFusionForCausalLM,
    MemoryConfidence,
    corrected_mass,
)
from recipe import (
    BASE,
    BATCH,
    CACHE,
    CORE_FILE,
    CUTS,
    EPOCHS,
    HERE,
    LR,
    OUTPUT,
    PHRASE_FILE,
    PHRASE_REVISION,
    PHRASE_SHA,
    PHRASES,
    REVISION,
    SEED,
    SPLITS,
    TOKENIZER,
    TOKENIZER_SHA,
    TRAIN_REVISION,
    WEIGHT_DECAY,
    WEIGHTS_SHA,
    phrase_file,
    read_calibration,
    sha256,
    source_files,
    verify,
)
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def configure_runtime() -> None:
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def model_config(raw: dict, cut: str) -> MegaFusionConfig:
    # Preserve the numeric shape fields. The HF dispatcher must point only to
    # the local module. Do not import the upstream repository's Python files.
    unused = {"_name_or_path", "model_type", "auto_map", "architectures", "transformers_version"}
    fields = {k: v for k, v in raw.items() if k not in unused}
    cfg = MegaFusionConfig(**fields)
    cfg.architectures = ["MegaFusionForCausalLM"]
    cfg.auto_map = {
        "AutoConfig": "modeling_megafusion.MegaFusionConfig",
        "AutoModelForCausalLM": "modeling_megafusion.MegaFusionForCausalLM",
    }
    cfg.ns5_source = f"{BASE}@{REVISION}"
    cfg.ns5_cut = cut
    cfg.final_weight_average = [0.8, 0.2] if cut == "ck_100" else None
    return cfg


@torch.no_grad()
def interpolate_final(model, state: dict, previous: Path) -> int:
    """Blend only neural parameters. Never blend count tables, buffers or either gate."""
    count = 0
    with safe_open(str(previous), framework="pt", device="cpu") as src:
        for name, _ in model.named_parameters():
            if name.startswith(("ng_", "confidence.")):
                continue
            cur = state[name]
            old = src.get_tensor(name)
            if old.shape != cur.shape or old.dtype != torch.float32 or cur.dtype != old.dtype:
                raise ValueError(f"Unexpected neural parameter {name}")
            state[name] = (0.8 * cur) + (0.2 * old)
            count += cur.numel()
    return count


def load_frozen(cache: Path, cut: str, device: str) -> MegaFusionForCausalLM:
    cfg_dict, path = source_files(cache, cut)
    cfg = model_config(cfg_dict, cut)
    index = phrase_file(cache, cut)
    memory = load_file(index, device="cpu")
    if set(memory) != {"br_index", "br_edges", "br_flags", "br_bpe"}:
        raise ValueError(f"Unexpected phrase buffers in {index}")
    cfg.br_source = f"{PHRASES}@{PHRASE_REVISION}"
    cfg.br_sha256 = PHRASE_SHA[cut]
    cfg.br_records = memory["br_index"].numel()
    cfg.br_edges = memory["br_edges"].numel()
    cfg.br_rows = SPLITS[cut][-1]
    # This shard stores an unsigned sorted array represented by signed int64.
    unsigned = memory["br_index"].numpy().view("uint64")
    cfg.br_pivot = int(unsigned.searchsorted(1 << 63))
    if not 0 < cfg.br_pivot < cfg.br_records:
        raise ValueError(f"Invalid phase boundary in {index}")
    with torch.device("meta"):
        model = MegaFusionForCausalLM(cfg)
    model._phrase_source = index
    state = load_file(path, device="cpu")
    state.update(memory)
    if cut == "ck_100":
        _, previous = source_files(cache, "ck_075")
        count = interpolate_final(model, state, previous)
        if count != NEURAL_PARAMETERS:
            raise ValueError(f"Unexpected number of interpolated elements: {count}")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        head = MemoryConfidence(cfg.vocab_size, cfg.eos_token_id)
    for k, v in head.state_dict().items():
        state["confidence." + k] = v
    model.load_state_dict(state, strict=True, assign=True)
    model.reset_position_buffers()
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if (frozen, trainable) != (NEURAL_PARAMETERS + GATE_PARAMETERS, CONFIDENCE_PARAMETERS):
        raise ValueError(f"Parameter ledger mismatch: {frozen}, {trainable}")
    return model.eval().to(device)


def write_json(path: Path, doc: dict):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def export_checkpoint(model, out: Path, tokenizer: Path = TOKENIZER):
    """Atomically materialize a single full-size HF checkpoint for lm-eval."""
    verify(tokenizer, TOKENIZER_SHA)
    if out.exists():
        raise FileExistsError(f"Choose an empty checkpoint destination: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmpdir:
        tmp = Path(tmpdir) / "model"
        tmp.mkdir()
        state = model.state_dict()
        core = {k: v.cpu() for k, v in state.items() if not k.startswith("br_")}
        save_file(core, tmp / CORE_FILE, metadata={"format": "pt"})
        source = getattr(model, "_phrase_source", None)
        if source is not None:
            # The frozen buffers are identical to the published #265 shard.
            # Two cuts with 500k rows can share the same bytes on disk.
            try:
                os.link(source, tmp / PHRASE_FILE)
            except OSError:
                shutil.copyfile(source, tmp / PHRASE_FILE)
        else:
            save_file({k: v.cpu() for k, v in state.items() if k.startswith("br_")}, tmp / PHRASE_FILE)
        write_json(
            tmp / "model.safetensors.index.json",
            {
                "metadata": {"total_size": sum(x.numel() * x.element_size() for x in state.values())},
                "weight_map": {k: CORE_FILE if k in core else PHRASE_FILE for k in sorted(state)},
            },
        )
        model.config.to_json_file(tmp / "config.json", use_diff=False)
        shutil.copyfile(tokenizer, tmp / "tokenizer.json")
        write_json(
            tmp / "tokenizer_config.json",
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "model_max_length": model.config.max_position_embeddings,
                "clean_up_tokenization_spaces": False,
            },
        )
        for fn in (
            "modeling_megafusion.py",
            "NOTICE",
            "NOTICE-ns5",
            "NOTICE-moe128-memoria",
            "NOTICE-baciyelmo-v2",
        ):
            shutil.copyfile(HERE / fn, tmp / fn)
        shutil.copyfile(HERE.parents[1] / "LICENSE", tmp / "LICENSE")
        tmp.rename(out)


def recipe_id(cut: str) -> str:
    import hashlib

    digest = hashlib.sha256(f"{REVISION}/{cut}".encode())
    for name in ("modeling_megafusion.py", "recipe.py", "train_megafusion.py", "flops_audit_megafusion.py"):
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()


@torch.no_grad()
def calibration_row(model, row: torch.Tensor) -> dict[str, torch.Tensor]:
    """The last token is a target only. The history is constructed without labels."""
    ids, targets = row[:, :-1].contiguous(), row[:, 1:].contiguous()
    logp, hidden, mix = model.forward_with_state(ids)
    ctxs, features, base, retained, _, _ = model.confidence_inputs(ids, logp, hidden, mix)
    return {
        "ids": ids,
        "features": features,
        "base": base,
        "retained": retained,
        "net_y": logp.gather(-1, targets.unsqueeze(-1)).exp(),
        "q_y": model.ng_target(ctxs, targets),
    }


@torch.no_grad()
def extract_rows(model, rows: torch.Tensor, device: str, work: Path) -> dict[str, torch.Tensor]:
    """Save chunks for restart. B=1 keeps both dispatch and calibration semantics fixed."""
    work.mkdir(parents=True, exist_ok=True)
    data = []
    start = time.monotonic()
    for i in range(0, len(rows), BATCH):
        path = work / f"{i:04d}.safetensors"
        part = rows[i : i + BATCH]
        if path.exists():
            block = load_file(path)
            if not torch.equal(block["ids"], part[:, :-1]):
                raise ValueError("Calibration cache does not match the ordered input")
        else:
            features = [calibration_row(model, row.to(device)) for row in part.split(1)]
            block = {k: torch.cat([x[k] for x in features]).cpu().contiguous() for k in features[0]}
            if not all(torch.isfinite(v).all() for v in block.values()):
                raise FloatingPointError("Non-finite calibration features")
            tmp = path.with_suffix(".partial")
            save_file(block, tmp)
            os.replace(tmp, path)
        data.append(block)
        if i % (BATCH * 4) == 0 or i + BATCH >= len(rows):
            print(
                f"Features {min(i + BATCH, len(rows))}/{len(rows)} in {time.monotonic() - start:.1f}s",
                flush=True,
            )
    return {k: torch.cat([x[k] for x in data]) for k in data[0]}


def confidence_loss(head: MemoryConfidence, data: dict[str, torch.Tensor]):
    log_factor = head(data["ids"], data["features"])
    network, counts = corrected_mass(data["base"], data["retained"], log_factor)
    p = network * data["net_y"] + (counts * data["q_y"]).sum(-1, keepdim=True)
    nll = -p.clamp_min(1e-30).log().mean()
    return nll + 1e-4 * log_factor.square().mean(), nll.detach()


def fit_head(head: MemoryConfidence, data: dict[str, torch.Tensor]) -> list[float]:
    """Four ordered passes over the cached training features. No validation-based selection."""
    head.train()
    device = next(head.parameters()).device
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, foreach=False)
    n = len(data["ids"])
    total = EPOCHS * math.ceil(n / BATCH)
    losses = []
    step = 0
    for epoch in range(EPOCHS):
        epoch_nll = 0.0
        for i in range(0, n, BATCH):
            batch = {key: value[i : i + BATCH].to(device) for key, value in data.items()}
            decay = 0.55 + 0.45 * math.cos(math.pi * step / max(1, total - 1))
            optimizer.param_groups[0]["lr"] = LR * decay
            optimizer.zero_grad(set_to_none=True)
            loss, nll = confidence_loss(head, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            epoch_nll += float(nll) * len(batch["ids"])
            step += 1
        losses.append(epoch_nll / n)
        print(f"Fit {epoch + 1}/{EPOCHS}, training NLL {losses[-1]:.7f}", flush=True)
    head.eval()
    return losses


def apply_saved_head(model, cut: str, directory: Path) -> dict:
    report = json.loads((directory / "fit.json").read_text())
    if report["cut"] != cut or report["recipe_id"] != recipe_id(cut):
        raise ValueError(f"Wrong fit or code revision for {cut}")
    path = verify(directory / "confidence.safetensors", report["confidence_sha256"])
    model.confidence.load_state_dict(load_file(path), strict=True)
    return report


@torch.no_grad()
def check_causality(model, rows: torch.Tensor) -> dict:
    """Probe the trained model on training prefixes only, with nonempty count lookups."""
    device = next(model.parameters()).device
    inputs = rows[:2, :-1].to(device).clone()
    length = inputs.shape[-1]
    middle, limit = length // 2, 3 * length // 4
    inputs[:, 0] = model.config.eos_token_id
    inputs[:, middle] = model.config.eos_token_id
    full = model(inputs).logits
    other = inputs.clone()
    other[0, limit:] = 42
    other[1, :middle] = 17
    changed = model(other).logits
    prefix_len = min(73, length // 3)
    stats = {
        "normalization": full.logsumexp(-1).abs().max().item(),
        "batch": (model(inputs[:1]).logits - full[:1]).abs().max().item(),
        "future": (changed[0, :limit] - full[0, :limit]).abs().max().item(),
        "eos": (changed[1, middle:] - full[1, middle:]).abs().max().item(),
        "prefix": (model(inputs[:1, :prefix_len]).logits - full[:1, :prefix_len]).abs().max().item(),
    }
    if not all(math.isfinite(x) and x < 1e-5 for x in stats.values()):
        raise ValueError(f"Causality or normalization violation: {stats}")
    return stats


def run(cut: str, cache: Path, out: Path, device: str, saved: Path | None, checkpoint: Path):
    budget = ledger()
    configure_runtime()
    if checkpoint.exists():
        raise FileExistsError(f"Checkpoint exists: {checkpoint}")
    print(f"Mega-Fusion NS5 {cut} {device}, recipe {recipe_id(cut)[:12]}", flush=True)
    if saved is not None:
        model = load_frozen(cache, cut, "cpu")
        apply_saved_head(model, cut, saved)
    else:
        folder = out / "fit" / cut
        if (folder / "fit.json").exists():
            raise FileExistsError(f"Fit exists. Use --restore {folder}")
        rows = torch.from_numpy(read_calibration(cache, cut))
        model = load_frozen(cache, cut, device)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        start = time.monotonic()
        feats = extract_rows(model, rows, device, cache / "features" / recipe_id(cut))
        extraction = time.monotonic() - start
        nll = fit_head(model.confidence, feats)
        elapsed = time.monotonic() - start
        checks = check_causality(model, rows)
        print(f"Numerical checks {checks}", flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "confidence.safetensors"
        save_file(model.confidence.cpu().state_dict(), path)
        cuda = device.startswith("cuda")
        report = {
            "cut": cut,
            "recipe_id": recipe_id(cut),
            "seed": SEED,
            "base": BASE,
            "revision": REVISION,
            "train_revision": TRAIN_REVISION,
            "source_sha256": WEIGHTS_SHA[cut],
            "phrase_revision": PHRASE_REVISION,
            "phrase_sha256": PHRASE_SHA[cut],
            "confidence_sha256": sha256(path),
            "average": model.config.final_weight_average,
            "split": SPLITS[cut],
            "train_nll": nll,
            "rows": len(rows),
            "epochs": EPOCHS,
            "batch": BATCH,
            "checks": checks,
            "device": torch.cuda.get_device_name(device) if cuda else "cpu",
            "extraction_seconds": extraction,
            "fit_seconds": elapsed - extraction,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
            "torch": str(torch.__version__),
            "ledger": budget,
        }
        write_json(folder / "fit.json", report)
    export_checkpoint(model, checkpoint)
    print(f"Ready {checkpoint}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=CUTS, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--restore", type=Path, help="Reconstruct this cut from its saved confidence.safetensors and fit.json"
    )
    parser.add_argument("--checkpoint", type=Path, help="Override the full HF checkpoint destination")
    args = parser.parse_args()
    run(args.cut, args.cache, args.out, args.device, args.restore, args.checkpoint or args.out / args.cut)


if __name__ == "__main__":
    main()
