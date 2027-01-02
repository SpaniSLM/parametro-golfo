# SPDX-License-Identifier: Apache-2.0
"""Single-GPU trainer adapted from Golfo MoE and MorfMoRE (FranciscoAndreo)."""

import argparse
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

from .budget import (
    CUTS,
    PRESETS,
    ROOT,
    TOKENIZER,
    V4_PRESETS,
    audit,
    executed_flops,
    preset,
)
from .data import DATASET, REVISION, Prefix, compute_prefix_weights, digest
from .modeling_iberia import TABLE_DROP, IberiaForCausalLM
from .optim import Optimizer, cooldown, router_gamma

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
        cfg.update(architectures=["IberiaForCausalLM"], dtype="bfloat16" if bf16 else "float32")
        write_json(stage / "config.json", cfg)
        shutil.copyfile(PACKAGE / "modeling_iberia.py", stage / "modeling_iberia.py")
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


def adam_names(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    return [[names[id(p)] for p in group["params"]] for group in optimizer.adam.param_groups]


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
            "adam_names": adam_names(model, optimizer),
            "rescue": [(l.ffn.zero_previous_step, l.ffn.offset) for l in model.layers],
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if model.device.type == "cuda" else None,
        },
        tmp,
    )
    tmp.replace(path)


def adapt_branch(state, config, model, optimizer):
    """Keep the original horizon and all surviving parameter/optimizer states."""
    source = state["config"]
    for key in ("preset", "dataset", "revision", "seed", "sources", "compile", "torch"):
        if source[key] != config[key]:
            raise ValueError(f"Incompatible branch {key}")
    for section, allowed in (
        ("recipe", {"repeat_expert_mask", "repeat_table_mask_scale", "fresh_continuation"}),
        ("model", {"use_copy_calib", "use_lang_state", "training_rows"}),
    ):
        for key, value in source[section].items():
            if key not in allowed and config[section][key] != value:
                raise ValueError(f"Incompatible branch {section}.{key}")
    if source["recipe"]["fresh_continuation"] or source["prefix"] != config.get("parent_prefix", config["prefix"]):
        raise ValueError("Incompatible branch row weights")
    if config["recipe"]["fresh_continuation"] and state["progress"]["cursor"] != source["recipe"]["unique_rows"]:
        raise ValueError("Fresh continuation requires the epoch-one boundary")
    # Removing Lang changes Adam group membership. Match moments by parameter
    # name, never by ordinal. NorMuon's matrix groups are unchanged.
    adam = state["optimizer"]["adam"]
    old_ids = {name: idx for names, group in zip(state["adam_names"], adam["param_groups"], strict=True)
               for name, idx in zip(names, group["params"], strict=True)}
    new_adam = optimizer.adam.state_dict()
    for names, group in zip(adam_names(model, optimizer), new_adam["param_groups"], strict=True):
        for name, idx in zip(names, group["params"], strict=True):
            if name not in old_ids:
                raise ValueError(f"Missing branch parameter {name}")
            if old_ids[name] in adam["state"]:
                new_adam["state"][idx] = adam["state"][old_ids[name]]
    state["optimizer"]["adam"] = new_adam
    if not model.config.use_lang_state:
        for field in ("model", "ema"):
            state[field] = {k: v for k, v in state[field].items() if not k.startswith("lang.")}
    if source["model"]["use_copy_calib"] and not model.config.use_copy_calib:
        key = "copy_gate.weight"
        for field in ("model", "ema"):
            state[field][key] = state[field][key][:, :-20].contiguous()
        for k, v in adam["state"][old_ids[key]].items():
            if v.ndim == 2:
                adam["state"][old_ids[key]][k] = v[:, :-20].contiguous()
    state["progress"]["log_bytes"] = 0


def restore(path, config, model, ema, optimizer, *, branch=False):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if branch:
        adapt_branch(state, config, model, optimizer)
    elif state["config"] != config:
        raise ValueError(f"Incompatible resume configuration: {path}")
    model.load_state_dict(state["model"])
    if ema.keys() != state["ema"].keys():
        raise ValueError("Incompatible EMA")
    for key, value in ema.items():
        value.copy_(state["ema"][key])
    optimizer.load_state_dict(state["optimizer"])
    for layer, (zero, offset) in zip(model.layers, state["rescue"], strict=True):
        layer.ffn.zero_previous_step.copy_(zero)
        layer.ffn.offset.copy_(offset)
    torch.set_rng_state(state["rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["progress"]


def flop_counts(budget, progress):
    """Include the original cost of inherited steps even when a branch drops modules."""
    done = progress["step"]
    costs = {k: budget[k] * done // budget["steps"] for k in ("flops_6nd_active", "flops_6nd_full_tables")}
    costs["flops_operating"] = executed_flops(budget, done, progress["slots"])
    for key, offset in progress.get("branch_offsets", {}).items():
        costs[key] += offset
    return costs


def summarize(args, config, budget, progress):
    done = progress["step"]
    tokens = done * budget["tokens"] // budget["steps"]
    seconds = progress["elapsed"]
    params = budget["parametros"]
    rows = done * config["recipe"]["batch"]
    unique = budget["unique_rows"]
    repeated = max(0, rows - unique)
    width = config["model"]["max_position_embeddings"]
    assert tokens - width * repeated == width * min(rows, unique)
    costs = flop_counts(budget, progress)
    return {
        "etapa": "minigolfo", "variante": args.preset, "semilla": args.seed,
        "parcial": args.smoke or done < budget["steps"], "smoke": args.smoke, "paso": done,
        "dataset": config["dataset"], "revision": config["revision"], "gpu": config["device"],
        "horas_gpu": 0 if args.smoke else seconds / 3600, "segundos": seconds, "tokens": tokens,
        "tokens_por_s": tokens / max(seconds, 1e-9), "vram_max_gb": progress["peak"],
        # The leaderboard counts every safetensors element, including controller buffers.
        "parametros": budget["checkpoint_numel"], "parametros_activos": params["activos"],
        **costs, "flops_6nd": costs["flops_6nd_active"], "flops": costs["flops_operating"],
        "filas_repetidas": repeated, "unique_rows": unique, "total_rows": rows,
        "epochs": rows / unique, "branch_from": config["branch_from"],
        "como_se_cuentan_los_flops": (
            "Top-3 independiente por capa, una fila leída por tabla Engram, embeddings y "
            "MorphEmbed completos en 6ND. Operativo con atención por bloques y recálculo QK, "
            "composición por microlote, cuatro punteros, NS3 en expertos, NS5 en tronco, "
            "AdamW, EMA, ESS, reservas escalares y recálculo opcional de splines."
        ),
        "actual_bmm_slots": progress["slots"], "active_slots": progress["active"],
        "padding_factor": progress["slots"] / max(1, progress["active"]), "presupuesto": budget,
        "hiperparametros": {
            **config["recipe"], "optimizer": "Split-QKV NorMuon V4 + AdamW (0.9, 0.96)",
            "schedule": "WSD 2% / 58% / 40% 1-sqrt", "ema_rate": config["ema_rate"],
            **{k: config["model"][k] for k in (
                "hidden_size", "num_hidden_layers", "max_position_embeddings", "moe_experts",
                "moe_topk", "moe_expert_ffn", "moe_shared_ffn", "attn_block_size", "global_layers",
                "moe_expert_ffns", "moe_shared_ffns",
                "pointer", "morph_dim", "mods", "table_dim", "use_lang_state", "spline_ckpt",
                "canon_k", "pointer_canon_k", "discount_floor", "use_deep_affinity",
                "lang_weighted_balance", "router_aux_weight",
                "lexical_mode", "use_copy_calib", "tied_expert_pairs", "lang_ramp_power", "clamp_router_select",
            )},
        },
        "torch": config["torch"], "prefix": config["prefix"],
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default=PRESETS[0])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "resultados/iberia/cache")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--micro", type=int)
    parser.add_argument("--spline-ckpt", action="store_true")
    parser.add_argument("--stop", type=int, help="Absolute step, without shortening the schedule")
    parser.add_argument("--resume-every", type=int, default=250)
    parser.add_argument("--save-extra-steps", type=lambda s: tuple(int(x) for x in s.split(",")), default=())
    parser.add_argument("--branch-from", type=Path)
    parser.add_argument("--fresh-continuation", action="store_true")
    parser.add_argument("--repeat-expert-mask", type=lambda s: tuple(float(x) for x in s.split(",")))
    parser.add_argument("--repeat-table-mask-scale", type=float)
    parser.add_argument("--no-copy-calib", action="store_true")
    parser.add_argument("--no-lang", action="store_true")
    parser.add_argument("--save-bf16", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="CPU fixture only, always marked partial")
    args = parser.parse_args(argv)
    if args.branch_from and args.out is None:
        parser.error("--branch-from requires a separate --out")
    if args.fresh_continuation and not args.branch_from:
        parser.error("--fresh-continuation requires --branch-from")
    if args.repeat_expert_mask is not None and any(
            not (0 <= p < 1 and math.isfinite(p) and float(torch.tensor(p, dtype=torch.float32)) < 1.)
            for p in args.repeat_expert_mask):
        parser.error("Expected expert drop probabilities in [0,1) representable below 1.0 in float32")
    if args.repeat_table_mask_scale is not None and not 0 <= args.repeat_table_mask_scale < math.inf:
        parser.error("Expected a finite nonnegative table mask scale")
    if args.out is None:
        suffix = "-smoke" if args.smoke else ""
        args.out = ROOT / "resultados/iberia" / f"{args.preset}-s{args.seed}{suffix}"
    if args.resume_every < 1 or (args.micro is not None and args.micro < 1):
        parser.error("Expected positive --resume-every and --micro")
    return args


def step_metrics(stats, routers):
    loads, padding, rescued, ratios, extra = routers
    nll, z, ce, bce, acc, reg_acc, valid, pi2, rare_sum, rare_count, *w, router_aux = stats.tolist()
    active = int(loads.sum())
    record = {
        "nll": nll, "z_loss": z, "lang_loss": ce, "reg_loss": bce, "aux_loss": .02*ce + .01*bce,
        "router_aux": router_aux,
        "lang_acc": acc, "reg_acc": reg_acc, "valid_lang_tokens": int(valid),
        "mos_pi2": pi2, "mos_pi2_rare": rare_sum / max(1, rare_count),
        "copy_w": sum(w[1:]), "pointer_w": sum(w[1:5]), "suffix_w": sum(w[5:]), "branch_weights": w,
        "load_ratio": float(ratios.mean()), "max_layer_load_ratio": float(ratios.max()),
        "layer_load_ratios": ratios.tolist(), "dead_experts": int((loads == 0).sum()),
        "rescued": int(rescued), "padding_step": 1 + int(padding) / active,
    }
    if "weighted_ratios" in extra:
        weighted = extra["weighted_ratios"]
        record.update(weighted_load_ratio=float(weighted.mean()), max_target_ratio=float(weighted.max()),
                      layer_weighted_ratios=weighted.tolist())
    # V1 Lang retains all five strata, aggregated over the six affinity groups.
    for key in ("counts", "targets"):
        if key not in extra:
            continue
        tensor = extra[key]
        record["group_" + key] = torch.stack(
            [x.sum(-1) for x in tensor.split((28, 8, 6, 2, 2, 2), -1)], -1
        ).tolist()
    return active, active + int(padding), record


def repeat_probs(recipe, epoch_idx, device):
    """Tensor values change at wraps, never the compiled objective's signature."""
    drops = recipe.repeat_expert_mask
    expert = drops[min(epoch_idx, len(drops)-1)] if epoch_idx else 0.
    scale = recipe.repeat_table_mask_scale if epoch_idx else 0.
    tables = [min(.40, p * scale) for p in TABLE_DROP]
    return torch.tensor(expert, device=device), torch.tensor(tables, device=device)


def training_step(model, objective, optimizer, ema, master, batch, meta, weights, r, i):
    device = batch.device
    done = i + 1
    model.zero_grad(set_to_none=True)
    model.rho.fill_(min(1., done / (.10*r.steps)))
    u = torch.tensor(cooldown(done, r.steps), device=device)
    stats = torch.zeros(22, device=device)
    loss = torch.zeros((), device=device)
    scale = r.micro / r.batch
    epoch_idx = i * r.batch // r.prefix_rows
    masks = repeat_probs(r, epoch_idx, device) if r.weighting == "multiepoch_ess" else (None, None)
    for micro, labels, mw in zip(batch.split(r.micro), meta.split(r.micro), weights.split(r.micro), strict=True):
        with torch.autocast("cuda", torch.bfloat16) if batch.is_cuda else nullcontext():
            part, _, metrics = objective(micro[:, :-1], micro[:, 1:], mw, labels[:, 0], labels[:, 1], u,
                                         True, *masks)
        (part * scale).backward()
        loss.add_(part.detach(), alpha=scale)
        stats[:4].add_(metrics[:4], alpha=scale)
        stats[4:6].add_(metrics[4:6] * metrics[6])
        stats[6].add_(metrics[6])
        stats[7].add_(metrics[7], alpha=scale)
        stats[8:10].add_(metrics[8:10])
        stats[10:].add_(metrics[10:], alpha=scale)
    stats[4:6].div_(stats[6].clamp_min(1))
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    lr = optimizer.step(i)
    gamma = router_gamma(done, r.steps)
    routers = model.update_router_biases(gamma, done)
    torch._foreach_lerp_(list(ema.values()), master, max(1 / done, r.ema_rate))
    active, slots, record = step_metrics(stats, routers)
    record.update(loss=float(loss), grad=float(grad), lr=lr, gamma=gamma, rho=float(model.rho))
    if not math.isfinite(record["loss"]):
        raise FloatingPointError(f"Non-finite loss at {done}")
    return active, slots, record


def run(args):
    c, r = preset(args.preset, args.smoke)
    c.seed, c.spline_ckpt = args.seed, args.spline_ckpt
    if args.preset not in V4_PRESETS and (args.fresh_continuation or args.repeat_expert_mask is not None
                                          or args.repeat_table_mask_scale is not None or args.branch_from):
        raise ValueError("Repeat masking and branching require a v4 preset")
    if args.fresh_continuation and not (args.preset.startswith("iberia-b120") and r.total_rows == 2*r.unique_rows):
        raise ValueError("Fresh continuation requires a two-epoch 120k pilot")
    if args.no_copy_calib:
        c.use_copy_calib = False
    if args.no_lang:
        c.use_lang_state = False
    if args.repeat_expert_mask is not None:
        drops = args.repeat_expert_mask
        if len(drops) == 1:
            drops = (0., drops[0])
        if drops[0] != 0.:
            raise ValueError("Epoch one must have zero expert masking")
        r = replace(r, repeat_expert_mask=drops)
    if args.repeat_table_mask_scale is not None:
        r = replace(r, repeat_table_mask_scale=args.repeat_table_mask_scale)
    r = replace(r, fresh_continuation=args.fresh_continuation)
    c.training_rows = r.prefix_rows
    if args.micro is not None:
        r = replace(r, micro=args.micro)
    stop = args.stop if args.stop is not None else r.steps
    if not 1 <= stop <= r.steps:
        raise ValueError("Invalid stop step")
    if any(not 1 <= step <= r.steps for step in args.save_extra_steps):
        raise ValueError("Invalid extra checkpoint step")
    budget = audit(c, r)
    out = args.out
    path = out / "_resume/state.pt"
    if args.branch_from and out.resolve() in args.branch_from.resolve().parents:
        raise ValueError("A branch requires a fresh output directory")
    if not path.exists() and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Non-empty output without resume state: {out}")
    out.mkdir(parents=True, exist_ok=True)
    device = "cpu" if args.smoke else "cuda"
    use_compile = not (args.smoke or args.no_compile)
    if args.smoke:
        torch.set_num_threads(1)
        fixture = np.random.default_rng(args.seed).integers(2, 256, (r.prefix_rows, c.max_position_embeddings+1))
        fixture[:, 5] = 1
        index = np.arange(r.total_rows) % r.prefix_rows
        meta = np.column_stack(((index % 10 - 6).clip(min=0), index % 5 == 0))
        sizes = np.full(r.max_rows, c.max_position_embeddings-1)
    else:
        if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported() and hasattr(torch.nn.functional, "grouped_mm")):
            raise RuntimeError("CUDA BF16 with grouped_mm required for production")
        if c.max_position_embeddings != 1000 or not 1 <= r.prefix_rows <= 1_950_000:
            raise ValueError("Invalid production prefix")
        prefix = Prefix(r.total_rows, args.data_dir, args.cache_dir, unique_rows=r.prefix_rows)
        meta = prefix.meta_batch(0, r.total_rows)
        sizes = prefix.bytes_batch(0, r.total_rows)
    frozen = parent_prefix = None
    if r.fresh_continuation:
        # Reconstruct the exact parent weights without reading another shard.
        index = np.arange(r.total_rows) % r.unique_rows
        parent, parent_prefix = compute_prefix_weights(meta[index], sizes[index], r.batch, return_stats=True,
                                                       weighting=r.weighting, unique_rows=r.unique_rows)
        frozen = parent[:r.unique_rows]
    raw, distribution = compute_prefix_weights(meta, sizes, r.batch, return_stats=True, weighting=r.weighting,
                                               unique_rows=r.prefix_rows, frozen_prefix=frozen)
    torch.manual_seed(args.seed)
    config = {
        "preset": args.preset, "recipe": asdict(r), "model": c.to_dict(), "seed": args.seed,
        "dataset": "synthetic-test-only" if args.smoke else DATASET,
        "revision": None if args.smoke else REVISION, "bf16": args.save_bf16, "compile": use_compile,
        "device": "cpu" if args.smoke else torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "sources": {f.name: digest(f) for f in PACKAGE.glob("*.py")},
        "prefix": distribution, "ema_rate": r.ema_rate,
        "branch_from": str(args.branch_from.resolve()) if args.branch_from else None,
    }
    if parent_prefix is not None:
        config["parent_prefix"] = parent_prefix
    model = IberiaForCausalLM(c).to(device).train()
    objective = torch.compile(model.objective, dynamic=False, fullgraph=True) if use_compile else model.objective
    optimizer = Optimizer(model, r)
    master = list(model.state_dict().values())
    ema = {k: v.clone() for k, v in model.state_dict().items()}
    progress = {"step": 0, "cursor": 0, "elapsed": 0., "peak": 0., "slots": 0, "active": 0, "log_bytes": 0}
    if path.exists():
        progress = restore(path, config, model, ema, optimizer)
    elif args.branch_from:
        progress = restore(args.branch_from, config, model, ema, optimizer, branch=True)
        progress.pop("branch_offsets", None)
        progress["branch_offsets"] = {key: progress["spent"][key] - cost
                                      for key, cost in flop_counts(budget, progress).items()}
        if any(budget[k] + delta > budget["cap"] for k, delta in progress["branch_offsets"].items()):
            raise ValueError("Branch exceeds FLOP budget")
    start = progress["step"]
    if progress["cursor"] != start * r.batch:
        raise ValueError("Inconsistent row cursor")
    if not 0 <= start <= stop:
        raise ValueError("Cannot rewind resume state")
    if start == stop:
        summary = summarize(args, config, budget, progress)
        write_json(out / "resumen.json", summary)
        return summary
    write_json(out / "receta.json", {"config": config, "budget": budget})
    print(json.dumps(budget), flush=True)
    cuts = {r.steps * pct // 100: pct for pct in CUTS}
    expected = budget["active_slots"] // r.steps
    max_slots = (c.num_hidden_layers * c.moe_experts * r.batch * c.max_position_embeddings
                 if args.smoke else expected)
    elapsed = progress["elapsed"]
    clock = time.monotonic()
    with graceful_stop() as interrupted, (out / "log.jsonl").open("a+b") as log:
        if log.tell() < progress["log_bytes"]:
            raise ValueError("Incomplete log for resume state")
        log.truncate(progress["log_bytes"])
        log.seek(0, os.SEEK_END)
        for i in range(start, stop):
            done = i+1
            inherited = progress.get("branch_offsets", {}).get("flops_operating", 0)
            if executed_flops(budget, done, progress["slots"] + max_slots) + inherited > budget["cap"]:
                raise RuntimeError("Insufficient FLOPs remaining")
            a, b = i*r.batch, done*r.batch
            epoch_idx, physical = divmod(a, r.prefix_rows)
            rows = fixture[physical:physical+r.batch] if args.smoke else prefix.batch(a, b)
            batch = torch.as_tensor(rows, device=device, dtype=torch.long)
            labels = torch.tensor(meta[a:b], device=device, dtype=torch.long)
            weights = torch.as_tensor(raw[a:b], device=device, dtype=torch.float32)
            active, slots, record = training_step(model, objective, optimizer, ema, master,
                                                  batch, labels, weights, r, i)
            if active != expected or slots < active or (not args.smoke and active != slots):
                raise RuntimeError("Inconsistent expert assignment counters")
            peak = 0 if args.smoke else torch.cuda.max_memory_allocated() / 2**30
            progress["slots"] += slots
            progress["active"] += active
            progress.update(step=done, cursor=b, elapsed=elapsed + time.monotonic() - clock,
                            peak=max(peak, progress["peak"]))
            summary = summarize(args, config, budget, progress)
            progress["spent"] = {key: summary[key] for key in
                                 ("flops_operating", "flops_6nd_active", "flops_6nd_full_tables")}
            record.update(step=done, epoch_idx=epoch_idx, phys_row=physical,
                          filas_repetidas=summary["filas_repetidas"],
                          batch_ess=float(raw[a:b].mean()**2 / np.mean(raw[a:b]**2)))
            for key in ("tokens", "tokens_por_s", "padding_factor", "actual_bmm_slots", "active_slots",
                        "flops", "flops_6nd", "vram_max_gb"):
                record[key] = summary[key]
            log.write((json.dumps(record, allow_nan=False) + "\n").encode())
            log.flush()
            progress["log_bytes"] = log.tell()
            stopping = interrupted() or done == stop
            snapshot = stopping or done in cuts or done % args.resume_every == 0
            if done <= 3 or done % 25 == 0 or snapshot:
                print({k: v for k, v in record.items() if not isinstance(v, list)}, flush=True)
            if done in cuts:
                export_checkpoint(model, ema, out / f"ck_{cuts[done]:03d}", args.save_bf16)
            if done in args.save_extra_steps:
                save_state(out / "_extra" / f"step_{done:06d}.pt", config, progress, model, ema, optimizer)
            if snapshot:
                save_state(path, config, progress, model, ema, optimizer)
                write_json(out / "resumen.json", summary)
            if stopping:
                return summary


if __name__ == "__main__":
    run(parse_args())
