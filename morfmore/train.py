# SPDX-License-Identifier: Apache-2.0
"""Adapted from Golfo MoE. Single-GPU Minigolfo training. Run from the repository root with -m morfmore.train."""

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import tempfile
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .budget import PLAN_CAP, CUTS, PRESETS, ROOT, TOKENIZER, WAVE1, audit, executed_flops, preset
from .data import DATASET, REVISION, Prefix, compute_prefix_weights, digest
from .modeling_morfmore import MorfMoRELM
from .optim import Optimizer, router_gamma

PACKAGE = Path(__file__).resolve().parent


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def export_checkpoint(model, ema, dst, bf16=False):
    """Write all weights, including routing biases, once. No external code dependencies."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if bf16 else torch.float32
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp) / dst.name
        stage.mkdir()
        state = {k: v.detach().to(device="cpu", dtype=dtype).contiguous() for k, v in ema.items()}
        save_file(state, stage / "model.safetensors", metadata={"format": "pt"})
        cfg = model.config.to_dict()
        cfg.update(architectures=["MorfMoRELM"], dtype="bfloat16" if bf16 else "float32")
        write_json(stage / "config.json", cfg)
        shutil.copyfile(PACKAGE / "modeling_morfmore.py", stage / "modeling_morfmore.py")
        shutil.copyfile(TOKENIZER, stage / "tokenizer.json")
        write_json(
            stage / "tokenizer_config.json",
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "clean_up_tokenization_spaces": False,
            },
        )
        if dst.exists():
            # A crash may have left an export ahead of the last durable optimizer state.
            if not (dst / "model.safetensors").exists():
                raise FileExistsError(dst)
            dst.rename(Path(tmp) / "previous")
        stage.rename(dst)


@contextmanager
def graceful_stop():
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    previous = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield lambda: stop
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


def save_state(path, config, progress, model, ema, optimizer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "config": config,
            "progress": progress,
            "model": model.state_dict(),
            "ema": ema,
            "optimizer": optimizer.state_dict(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if model.device.type == "cuda" else None,
        },
        tmp,
    )
    tmp.replace(path)


def compatible_wave1(old, config):
    """Migrate only the known original source manifest and its unchanged defaults."""
    manifest = json.dumps(old.get("sources"), sort_keys=True).encode()
    if (config["preset"] not in WAVE1 or config["loss_weighting"] != "uniform"
            or hashlib.sha256(manifest).hexdigest() !=
            "4707dbc21d718940e6936d610c79c47d31dc32a712f7a0624eb270ba0b72e816"):
        return False
    c, r = preset(config["preset"], smoke=config["device"] == "cpu")
    migrated = dict(old, sources=config["sources"], recipe={**asdict(r), **old["recipe"]},
                    model={**c.to_dict(), **old["model"]})
    return migrated == config


def restore(path, config, model, ema, optimizer):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["config"] != config and not compatible_wave1(state["config"], config):
        raise ValueError(f"Incompatible resume configuration: {path}")
    model.load_state_dict(state["model"])
    if ema.keys() != state["ema"].keys():
        raise ValueError("Incompatible EMA")
    for key, value in ema.items():
        value.copy_(state["ema"][key])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["progress"]


def summarize(args, config, budget, progress):
    done = progress["step"]
    tokens = done * budget["tokens"] // budget["steps"]
    seconds = progress["elapsed"]
    params = budget["parametros"]
    recipe = config["recipe"]
    bs = config["model"]["attn_block_size"]
    attention = f"por bloques de {bs} con redondeo al alza" if bs else "cuadrada"
    weighting = "ponderación ESS sobre el prefijo" if recipe["weighting"] == "ess" else "peso uniforme"
    return {
        "etapa": "minigolfo",
        "variante": args.preset,
        "semilla": args.seed,
        "parcial": args.smoke or done < budget["steps"],
        "smoke": args.smoke,
        "paso": done,
        "dataset": config["dataset"],
        "revision": config["revision"],
        "gpu": config["device"],
        "horas_gpu": 0 if args.smoke else seconds / 3600,
        "segundos": seconds,
        "tokens": tokens,
        "tokens_por_s": tokens / max(seconds, 1e-9),
        "vram_max_gb": progress["peak"],
        "parametros": params["totales"],
        "parametros_activos": params["activos"],
        "flops_6nd": 6 * params["activos"] * tokens,
        "flops": executed_flops(budget, done, progress["slots"]),
        "como_se_cuentan_los_flops": (
            f"Expertos por capa con relleno real, atención {attention} (12 operaciones por "
            "posición, capa y canal más 2 de recálculo), composición por microlote, PLE, MoS "
            f"y copia según variante, NS{recipe['expert_ns_iters']} en expertos y "
            f"NS{recipe['ns_iters']} en las demás matrices NorMuon, AdamW, EMA, {weighting} "
            "y reservas escalares."
        ),
        "actual_bmm_slots": progress["slots"],
        "active_slots": progress["active"],
        "padding_factor": progress["slots"] / max(1, progress["active"]),
        "presupuesto": budget,
        "hiperparametros": {
            **config["recipe"], "optimizer": "Split-QKV NorMuon + AdamW",
            **{k: config["model"][k] for k in (
                "hidden_size", "num_hidden_layers", "max_position_embeddings", "num_pools",
                "moe_experts", "moe_topk", "moe_expert_ffn", "moe_shared_ffn", "ffn_act",
                "use_mos_morph", "sim_router_weight", "skip_mode", "z_loss_weight",
                "attn_block_size", "use_depth_input", "tn_residue_mods", "copy_mode",
                "pointer", "tie_word_embeddings", "morph_dim", "mos_rank",
            )},
        },
        "torch": config["torch"],
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default=PRESETS[0])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "resultados/morfmore/cache")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--micro", type=int)
    parser.add_argument("--weighting", choices=("preset", "uniform", "ess"), default="preset")
    parser.add_argument("--no-mos", action="store_true")
    parser.add_argument("--stop", type=int, help="Absolute step, without shortening the schedule")
    parser.add_argument("--save-branch-pct", type=int, choices=CUTS)
    parser.add_argument("--resume-every", type=int, default=250)
    parser.add_argument("--save-bf16", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="CPU fixture only, always marked partial")
    args = parser.parse_args(argv)
    if args.out is None:
        suffix = "" if args.weighting == "preset" else f"-{args.weighting}"
        suffix += "-no-mos" if args.no_mos else ""
        suffix += "-smoke" if args.smoke else ""
        args.out = ROOT / "resultados/morfmore" / f"{args.preset}-s{args.seed}{suffix}"
    if args.resume_every < 1 or (args.micro is not None and args.micro < 1):
        parser.error("Expected positive --resume-every and --micro")
    return args


def run(args):
    c, r = preset(args.preset, args.smoke)
    if args.no_mos:
        c.use_mos_morph = False
    if args.weighting != "preset":
        r = replace(r, weighting=args.weighting)
    use_compile = (not args.smoke) and (not args.no_compile)
    if args.micro is not None:
        r = replace(r, micro=args.micro)
    stop = args.stop if args.stop is not None else r.steps
    if not 1 <= stop <= r.steps:
        raise ValueError("Invalid stop step")
    out = args.out
    path = out / "_resume/state.pt"
    if not path.exists() and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Non-empty output without resume state: {out}")
    out.mkdir(parents=True, exist_ok=True)
    device = "cpu" if args.smoke else "cuda"
    if args.smoke:
        torch.set_num_threads(1)
    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA required for production. Use --smoke for a CPU fixture.")
    else:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    if not args.smoke and (c.max_position_embeddings != 1000 or not 1 <= r.max_rows <= 1_500_000):
        raise ValueError("Production requires a verified prefix at context 1000")
    budget = audit(c, r)
    config = {
        "preset": args.preset,
        "recipe": asdict(r),
        "model": c.to_dict(),
        "seed": args.seed,
        "dataset": "synthetic-test-only" if args.smoke else DATASET,
        "revision": None if args.smoke else REVISION,
        "bf16": args.save_bf16,
        "compile": use_compile,
        "device": "cpu" if args.smoke else torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "loss_weighting": r.weighting,
        "sources": {f.name: digest(f) for f in PACKAGE.glob("*.py")},
    }
    model = MorfMoRELM(c).to(device).train()
    if use_compile:
        torch._dynamo.config.recompile_limit = 64
        obj_fn = torch.compile(model.objective, dynamic=False)
    else:
        obj_fn = model.objective
    optimizer = Optimizer(model, r)
    weights = list(model.state_dict().values())
    ema = {k: v.clone() for k, v in model.state_dict().items()}
    progress = {"step": 0, "elapsed": 0.0, "peak": 0.0, "slots": 0, "active": 0, "log_bytes": 0}
    if path.exists():
        progress = restore(path, config, model, ema, optimizer)
    start = progress["step"]
    if not 0 <= start <= stop:
        raise ValueError("Cannot rewind resume state")
    if start == stop:
        summary = summarize(args, config, budget, progress)
        write_json(out / "resumen.json", summary)
        return summary
    weighted = r.weighting == "ess"
    if args.smoke:
        fixture = np.random.default_rng(args.seed).integers(
            1, 32, (r.max_rows, c.max_position_embeddings + 1)
        )
        fixture[:, 5] = c.eos_token_id
        if weighted:
            index = np.arange(r.max_rows)
            meta = np.column_stack(((index % 10 - 6).clip(min=0), index % 5 == 0))
    else:
        # A temporary --stop must never change the distribution used to train.
        prefix = Prefix(r.max_rows if weighted else stop * r.batch, args.data_dir, args.cache_dir,
                        need_meta=weighted)
        if weighted:
            meta = prefix.meta_batch(0, r.max_rows)
    raw = compute_prefix_weights(meta) if weighted else np.ones(r.max_rows)
    write_json(out / "receta.json", {"config": config, "budget": budget})
    print(json.dumps(budget), flush=True)
    cuts = {r.steps * pct // 100: pct for pct in CUTS}
    # Even a completely collapsed router cannot send one token twice to the same expert.
    capacity = ((r.micro * c.max_position_embeddings + 15) // 16) * 16
    grouped = not args.smoke and hasattr(torch.nn.functional, "grouped_mm")
    max_slots = (budget["active_slots"] // r.steps if grouped else
                 c.num_hidden_layers * c.moe_experts * capacity * (r.batch // r.micro))
    elapsed = progress["elapsed"]
    clock = time.monotonic()
    with graceful_stop() as interrupted, (out / "log.jsonl").open("a+b") as log:
        log.truncate(progress["log_bytes"])
        log.seek(0, os.SEEK_END)
        for i in range(start, stop):
            done = i + 1
            if executed_flops(budget, done, progress["slots"] + max_slots) > PLAN_CAP:
                raise RuntimeError("Insufficient FLOPs remaining for a worst-case padded step")
            a, b = i * r.batch, done * r.batch
            rows = fixture[a:b] if args.smoke else prefix.batch(a, b)
            batch = torch.from_numpy(rows).to(device=device, dtype=torch.long)
            model.zero_grad(set_to_none=True)
            loss = torch.zeros((), device=device)
            ramp = min(1.0, done / (0.50 * r.steps))
            w = 1 + ramp * (raw[a:b] - 1)
            row_weights = torch.as_tensor(w, device=device, dtype=torch.float32)
            stats = torch.zeros(7, device=device)
            for micro, mw in zip(batch.split(r.micro), row_weights.split(r.micro)):
                with nullcontext() if args.smoke else torch.autocast("cuda", torch.bfloat16):
                    part, _, metrics = obj_fn(micro[:, :-1], micro[:, 1:], return_stats=True, row_weights=mw)
                    stats[:5].add_(metrics[:5], alpha=r.micro / r.batch)
                    stats[5].add_(metrics[5] * metrics[6])
                    stats[6].add_(metrics[6])
                    part = part * (r.micro / r.batch)
                part.backward()
                loss += part.detach()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            lr = optimizer.step(i)
            gamma = router_gamma(done, r.steps, r)
            slots, active = model.update_router_biases(gamma)
            if active != budget["active_slots"] // r.steps or slots < active:
                raise RuntimeError("Inconsistent BMM dispatch counters")
            torch._foreach_lerp_(list(ema.values()), weights, max(1 / done, r.ema_rate))
            progress["slots"] += slots
            progress["active"] += active
            stopping = interrupted() or done == stop
            snapshot = stopping or done in cuts or done % args.resume_every == 0
            if done <= 3 or done % 25 == 0 or snapshot:
                value = loss.item()
                if not math.isfinite(value):
                    raise FloatingPointError(f"Non-finite loss at {done}")
                peak = 0 if args.smoke else torch.cuda.max_memory_allocated() / 2**30
                progress.update(
                    step=done, elapsed=elapsed + time.monotonic() - clock, peak=max(peak, progress["peak"])
                )
                summary = summarize(args, config, budget, progress)
                sim, ptr0, suffix, pi2, ptr1, rare_sum, rare_count = stats.tolist()
                line = {
                    "step": done,
                    "loss": value,
                    "sim_loss": sim, "copy_w": ptr0 + ptr1, "suffix_w": suffix,
                    "ptr0_w": ptr0, "ptr1_w": ptr1, "suf_w": suffix,
                    "mos_pi2": pi2, "mos_pi2_rare": rare_sum / max(1, rare_count),
                    "batch_ess": float(w.mean()**2 / np.mean(w**2)),
                    "grad": grad.item(),
                    "lr": lr,
                    "gamma": gamma,
                    "tokens": summary["tokens"],
                    "tokens_por_s": summary["tokens_por_s"],
                    "padding_step": slots / active,
                    "padding_factor": summary["padding_factor"],
                    "load_ratio": round(getattr(model, "last_load_ratio", 1.0), 3),
                    "max_layer_load_ratio": model.max_layer_load_ratio,
                    "actual_bmm_slots": progress["slots"],
                    "active_slots": progress["active"],
                    "flops": summary["flops"],
                    "vram_max_gb": progress["peak"],
                }
                log.write((json.dumps(line, allow_nan=False) + "\n").encode())
                log.flush()
                progress["log_bytes"] = log.tell()
                print(line, flush=True)
            if done in cuts:
                export_checkpoint(model, ema, out / f"ck_{cuts[done]:03d}", args.save_bf16)
            if snapshot:
                save_state(path, config, progress, model, ema, optimizer)
                if done in cuts and cuts[done] == args.save_branch_pct:
                    branch = out / f"branch_{cuts[done]}" / "state.pt"
                    branch.parent.mkdir(exist_ok=True)
                    shutil.copyfile(path, branch)
                write_json(out / "resumen.json", summary)
            if stopping:
                return summary


if __name__ == "__main__":
    run(parse_args())
