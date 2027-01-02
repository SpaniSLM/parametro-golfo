"""Minigolfo trainer. Run python -m tlm.train or torchrun --nproc_per_node=4 -m tlm.train."""
import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

if not __package__:  # Also support torchrun tlm/train.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tlm.configuration_tlm import TaperedLMConfig
from tlm.data import CTX, DATASET, REVISION, ROOT, ROWS, TOKENIZER, TOKENIZER_SHA, load_rows, verify_file
from tlm.flops_audit import audit_model, document_pairs
from tlm.modeling_tlm import TaperedLMForCausalLM, export_hf_checkpoint
from tlm.optim import build_adamw, build_muon_adamw, build_normuon_adamw, lr_at
from tlm.schedules import SCHEDULES

PRESETS = {
    "baseline_uniform": ("baseline", "uniform"),
    "baseline_tlm": ("baseline", "cosine"),
    "tlm_gated_16l": ("tlm_gated", "cosine"),
    "tlm_gated_16l_uniform": ("tlm_gated", "uniform"),
    "tlm_v2_16l": ("tlm_v2", "cosine"),
    "tlm_v2_16l_uniform": ("tlm_v2", "uniform"),
    "tlm_moe_16l": ("tlm_moe", "cosine"),
    "tlm_moe_16l_uniform": ("tlm_moe", "uniform"),
}
OPTIMIZERS = {"adamw": build_adamw, "muon_adamw": build_muon_adamw, "normuon_mup": build_normuon_adamw}
# Original trainer digest from the baseline and gated runs. All other recipe fields must match.
LEGACY_SHA = "c5257de000c6db78c5c5cb85bb0062043910a21acb4e5cd8a050672b902ae688"
CUTS = (10, 25, 50, 75, 100)


def checkpoint_steps(total):
    # Short smoke tests may cross several cuts in the same optimizer step.
    return {f"ck_{pct:03d}": max(1, round(total * (pct / 100))) for pct in CUTS}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="baseline_tlm")
    parser.add_argument("--schedule", choices=SCHEDULES)
    parser.add_argument("--taper-start", type=float, default=1.5)
    parser.add_argument("--taper-end", type=float, default=0.5)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--use-x0-residual", action=argparse.BooleanOptionalAction)
    parser.add_argument("--use-value-residual", action=argparse.BooleanOptionalAction)
    parser.add_argument("--use-unet-skip", action="store_true")
    parser.add_argument("--no-canon-conv", action="store_true")
    parser.add_argument("--optimizer", choices=("auto", *OPTIMIZERS), default="auto")
    for flag in ("lr", "adam-lr", "aux-lr", "weight-decay"):
        parser.add_argument("--" + flag, type=float)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    for kind in ("count", "width"):
        parser.add_argument(f"--moe-{kind}-schedule", choices=SCHEDULES)
        for side in ("start", "end"):
            parser.add_argument(f"--moe-{kind}-{side}", dest=f"moe_{kind}_{side}_mult", type=float)
    for flag in ("mean-experts", "top-k", "expert-dim", "shared-dim"):
        parser.add_argument("--moe-" + flag, type=int)
    parser.add_argument("--moe-aux-loss-coef", type=float)
    parser.add_argument("--moe-bias-lr", type=float)
    parser.add_argument("--moe-router-act", choices=("sigmoid", "softmax"))
    parser.add_argument("--pasos", type=int)
    parser.add_argument("--microbatch", type=int, default=16)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--semilla", type=int, default=101)
    parser.add_argument("--salida", type=Path)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if not 1 <= args.batch <= ROWS or args.microbatch <= 0:
        parser.error("Expected positive batch sizes within the Minigolfo budget")
    if args.pasos is not None and not 1 <= args.pasos <= ROWS // args.batch:
        parser.error("--pasos must be positive and cannot exceed the first 500,000 rows")
    args.schedule = args.schedule or PRESETS[args.preset][1]
    arch = PRESETS[args.preset][0]
    if args.optimizer == "auto":
        args.optimizer = {"baseline": "adamw", "tlm_gated": "muon_adamw"}.get(arch, "normuon_mup")
    if not 0 <= args.ema_decay < 1:
        parser.error("--ema-decay must be in [0, 1)")
    if args.aux_lr is not None and args.optimizer != "normuon_mup":
        parser.error("--aux-lr requires normuon_mup")
    if args.adam_lr is not None and args.optimizer == "adamw":
        parser.error("Use --lr for AdamW")
    if any(not math.isfinite(x) or x < 0 for x in optimizer_options(args).values()):
        parser.error("Learning rates and weight decay must be finite and nonnegative")
    if args.salida is None:
        name = f"{args.preset}-{args.schedule}-{args.taper_start}-{args.taper_end}-s{args.semilla}"
        if args.pasos is not None:
            name += f"-p{args.pasos}"
        args.salida = ROOT / "resultados" / "tlm" / name
    return args


def optimizer_options(args):
    return {k: getattr(args, k) for k in ("lr", "adam_lr", "aux_lr", "weight_decay")
            if getattr(args, k) is not None}


def model_config(args):
    moe = {k: v for k, v in vars(args).items() if k.startswith("moe_") and v is not None}
    if moe and PRESETS[args.preset][0] != "tlm_moe":
        raise ValueError("MoE flags require a tlm_moe preset")
    return TaperedLMConfig(arch=PRESETS[args.preset][0], schedule=args.schedule,
                            start_mult=args.taper_start, end_mult=args.taper_end,
                            use_x0_residual=args.use_x0_residual, use_value_residual=args.use_value_residual,
                            reverse=args.reverse, use_unet_skip=args.use_unet_skip,
                            use_canon_conv=not args.no_canon_conv, **moe)


def source_digest():
    h = hashlib.sha256()
    for name in ("configuration_tlm", "modeling_tlm", "schedules", "optim", "train", "data"):
        h.update(Path(__file__).with_name(name + ".py").read_bytes())
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def train(args, world, rank, device):
    if args.batch % world:
        raise ValueError("Global batch must be divisible by world size")
    total = args.pasos or ROWS // args.batch
    nrows = total * args.batch
    cfg = model_config(args)
    gated = cfg.arch != "baseline"
    moe = cfg.arch == "tlm_moe"
    cuda = device.type == "cuda"
    compile_model = cuda and not args.no_compile
    main = rank == 0
    out = args.salida
    resume = out / "resume.pt"
    schedule = "wsd_sqrt" if gated else "cosine"
    recipe = dict(preset=args.preset, modelo=cfg.to_diff_dict(), dataset=DATASET, revision=REVISION,
                  semilla=args.semilla, batch=args.batch, microbatch=args.microbatch, world=world,
                  total=total, compile=compile_model, device=device.type, source_sha256=source_digest(),
                  optimizer=args.optimizer, lr_schedule=schedule)
    options = optimizer_options(args)
    if options:
        recipe["optimizer_options"] = options
    if args.ema_decay:
        recipe["ema_decay"] = args.ema_decay
    verify_file(args.tokenizer, TOKENIZER_SHA)
    torch.manual_seed(args.semilla)
    if cuda:
        torch.set_float32_matmul_precision("high")
    net = TaperedLMForCausalLM(cfg).to(device).train()
    audit = audit_model(net, nrows * CTX)
    if audit["flops_6nd"] > 300_000_000_000_000_000:
        raise ValueError("Minigolfo 6ND budget exceeded")
    opt = OPTIMIZERS[args.optimizer](net, **options)
    ema = None
    warmup = max(int(total * 0.02), 1)
    cuts = checkpoint_steps(total)
    start, elapsed = 0, 0.0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        saved = state["config"]
        legacy = (cfg.arch in ("baseline", "tlm_gated") and saved == dict(recipe, source_sha256=LEGACY_SHA))
        if (saved != recipe and not legacy) or state["step"] not in cuts.values():
            raise ValueError("Incompatible resume.pt, use the original recipe or a new --salida")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start, elapsed = state["step"], state["elapsed"]
        if args.ema_decay and main:
            ema = {k: v.to(device) for k, v in state["ema"].items()}
        del state
        if start == total and (out / "resumen.json").exists():
            return json.loads((out / "resumen.json").read_text())
    rows = load_rows(args.data_path, stop=nrows)
    if main:
        out.mkdir(parents=True, exist_ok=True)
        pairs = document_pairs(rows, cfg.eos_token_id) if gated else None
        audit = audit_model(net, nrows * CTX, pairs)
        write_json(out / "flops_audit.json", audit)
        log_path = out / "log.jsonl"
        # Discard uncheckpointed log entries after an interrupted run.
        if start and log_path.exists():
            lines = log_path.read_text().splitlines()
            kept = []
            for line in lines:
                if kept and json.loads(kept[-1])["paso"] >= start:
                    break
                kept.append(line)
            log_path.write_text("".join(line + "\n" for line in kept))
    ddp = None
    if world > 1:
        # Each rank accumulates local router counts until the optimizer step.
        ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device.index] if cuda else None,
                                                        broadcast_buffers=not moe)
    forward = ddp or net
    if compile_model:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        forward = torch.compile(forward)
    t0 = mark = time.monotonic()
    window = torch.zeros((), device=device)
    aux_window = torch.zeros_like(window)
    steps = 0
    with open(log_path if main else os.devnull, "a" if start else "w") as log:
        for step in range(start, total):
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, group["peak"], schedule)
            opt.zero_grad(set_to_none=True)
            local_rows = rows[step * args.batch + rank:(step + 1) * args.batch:world]
            chunks = torch.from_numpy(local_rows.astype(np.int64)).split(args.microbatch)
            for i, chunk in enumerate(chunks):
                chunk = chunk.to(device, non_blocking=True)
                sync = ddp.no_sync() if ddp is not None and i + 1 < len(chunks) else contextlib.nullcontext()
                with sync:
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
                        output = forward(chunk[:, :-1])
                        # The shard already includes the shifted final target, unlike HF labels.
                        ce = F.cross_entropy(output.logits.float().flatten(0, 1), chunk[:, 1:].reshape(-1))
                        loss = ce
                        if moe:
                            aux_window += output.aux_loss.detach() * len(chunk) / args.batch
                            if cfg.moe_aux_loss_coef:
                                loss = ce + cfg.moe_aux_loss_coef * output.aux_loss
                    (loss * len(chunk) / len(local_rows)).backward()
                window += ce.detach() * len(chunk) / args.batch
                del output, ce, loss
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if moe:
                net.update_router_biases()
            done = step + 1
            if main and args.ema_decay:
                with torch.no_grad():
                    if ema is None:
                        ema = {k: p.detach().clone() for k, p in net.named_parameters()}
                    else:
                        for k, p in net.named_parameters():
                            if done <= warmup:
                                ema[k].copy_(p)
                            else:
                                ema[k].lerp_(p, 1 - args.ema_decay)
            steps += 1
            saving = [name for name, pos in cuts.items() if pos == done]
            if done % 25 == 0 or saving:
                if world > 1:
                    dist.all_reduce(window)
                    if moe:
                        dist.all_reduce(aux_window)
                mean = window.item() / steps
                if not math.isfinite(mean):
                    raise RuntimeError(f"Nonfinite loss at step {done}")
                if main:
                    line = dict(paso=done, tokens=done * args.batch * CTX, perdida=mean,
                                lr=opt.param_groups[0]["lr"],
                                tokens_por_s=round(steps * args.batch * CTX / (time.monotonic() - mark)))
                    if moe:
                        line["aux_loss"] = aux_window.item() / steps
                    print(json.dumps(line), file=log, flush=True)
                    print(line, flush=True)
                window.zero_()
                aux_window.zero_()
                steps, mark = 0, time.monotonic()
            if saving:
                if main:
                    # Keep live parameters for optimizer resume and current routing buffers for evaluation.
                    export = {} if ema is None else {"state_dict": {**net.state_dict(), **ema}}
                    for name in saving:
                        export_hf_checkpoint(net, args.tokenizer, out / name, **export)
                    tmp = resume.with_suffix(".tmp")
                    torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), config=recipe,
                                    **({"ema": ema} if ema is not None else {}),
                                    step=done, elapsed=elapsed + time.monotonic() - t0), tmp)
                    tmp.replace(resume)
                if world > 1:
                    dist.barrier()
    if main:
        seconds = elapsed + time.monotonic() - t0
        summary = dict(etapa="minigolfo", variante=args.preset, parcial=args.pasos is not None,
                       semilla=args.semilla, parametros=audit["params"], parametros_activos=audit["active_params"],
                       filas=nrows, filas_repetidas=0, tokens=nrows * CTX, flops_6nd=audit["flops_6nd"],
                       gpus=world if cuda else 0, gpu=torch.cuda.get_device_name(device) if cuda else "cpu",
                       segundos=seconds, horas_gpu=seconds * world / 3600 if cuda else 0,
                       tokens_por_s=round(nrows * CTX / seconds),
                       vram_max_gb=torch.cuda.max_memory_allocated() / 2**30 if cuda else 0,
                       dataset=DATASET, revision=REVISION, torch=str(torch.__version__),
                       checkpoints=cuts, config=recipe)
        write_json(out / "resumen.json", summary)
        return summary


def main(argv=None):
    args = parse_args(argv)
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        return train(args, world, dist.get_rank() if world > 1 else 0, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
