"""Single-device Minigolfo training. Run from the repository root with python -m mome.train."""

import argparse
import hashlib
import json
import math
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from . import modeling_mome
from .configuration_mome import PRESETS, MoMEGolfoConfig
from .data import CTX, DATASET, MAX_ROWS, REVISION, ROOT, SHARD, TOKENIZER, load_rows
from .flops_audit import MINIGOLFO_CAP, audit_flops
from .modeling_mome import TOKENIZER_SHA, MoMEGolfoForCausalLM, export_hf_checkpoint
from .optim import MoMEOptimizer, lr_factor


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=PRESETS, default="mome_super")
    ap.add_argument("--max-rows", type=int, default=MAX_ROWS)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--microbatch", type=int, default=8)
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    ap.add_argument("--cuts", default="10,25,50,75,100")
    ap.add_argument("--save-every", type=int, default=250, help="Additional resume interval, 0 disables")
    ap.add_argument("--lr-schedule", choices=("wsd", "cosine"))
    ap.add_argument("--fast-moe", choices=("off", "bmm", "grouped"), default="off")
    ap.add_argument("--xsa-mode", choices=("off", "bigram_only", "all"), default="off")
    ap.add_argument("--optimizer", choices=("muon", "normuon"), default="muon")
    ap.add_argument("--emb-lr", type=float)
    ap.add_argument("--emb-beta2", type=float, default=0.95)
    ap.add_argument("--use-ademamix", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--warmdown-frac", type=float, default=0.40)
    ap.add_argument("--min-lr-frac", type=float, default=0.0)
    ap.add_argument("--swa-steps", type=int, default=0)
    ap.add_argument("--muon-wd", type=float, default=0.1)
    ap.add_argument("--mome-lr", type=float, default=0.02)
    ap.add_argument("--mome-wd", type=float, default=0.001)
    ap.add_argument("--mome-eps", type=float, default=1e-10)
    ap.add_argument("--adam-lr", type=float)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--ns-iters", type=int, default=5)
    ap.add_argument("--ema-decay", type=float, default=0.0)
    ap.add_argument("--memory-init", type=float)
    for name in (
        "mome-slots",
        "mome-topk",
        "bigram-slots",
        "bigram-topk",
        "bigram-buckets",
        "pointer-heads",
        "pointer-dim",
        "canon-kernel",
        "num-moe-experts",
        "moe-topk",
        "moe-expert-dim",
        "moe-shared-dim",
    ):
        ap.add_argument("--" + name, type=int)
    for name in ("moe-aux-loss-coef", "moe-bias-lr"):
        ap.add_argument("--" + name, type=float)
    for name in (
        "mome",
        "mome-shared-slot",
        "dual-bigram",
        "trigram-mome",
        "mome-kv",
        "rosa",
        "adaptive-head",
        "shared-spline",
        "smear-gate",
        "resid-lambdas",
        "pointer",
        "suffix-copy",
        "bigram-mome",
        "unet",
        "x0",
        "v0",
        "canon",
        "doc-mask",
        "qk-norm",
        "gated-attention",
    ):
        ap.add_argument("--use-" + name, action=argparse.BooleanOptionalAction)
    args = ap.parse_args(argv)
    if not 1 <= args.batch <= args.max_rows <= MAX_ROWS or args.microbatch <= 0 or args.save_every < 0:
        ap.error("Require positive microbatch, 1 <= batch <= max-rows <= 500000 and save-every >= 0")
    try:
        args.cuts = sorted(set(map(int, args.cuts.split(","))))
    except ValueError:
        ap.error("Expected comma-separated integer checkpoint percentages")
    if min(args.cuts) < 1 or max(args.cuts) != 100:
        ap.error("Cuts must be positive and end at 100")
    if args.salida is None:
        args.salida = ROOT / "resultados/mome" / f"{args.preset}-s{args.semilla}-r{args.max_rows}"
    if args.lr_schedule is None:
        args.lr_schedule = "wsd" if args.preset.startswith(("mome_super", "mome_ultra")) else "cosine"
    if args.optimizer == "muon" and (args.use_ademamix or args.swa_steps):
        ap.error("AdEMAMix and Tail-SWA require --optimizer normuon")
    if args.optimizer == "normuon" and (args.ema_decay or args.ns_iters not in (3, 4, 5)):
        ap.error("NorMuon uses Tail-SWA instead of EMA and requires --ns-iters 3, 4 or 5")
    if not 0 <= args.warmdown_frac <= 0.98 or not 0 <= args.min_lr_frac <= 1:
        ap.error("Expected warmdown in [0, 0.98] and LR floor in [0, 1]")
    if args.lr_schedule != "wsd" and custom_wsd(args):
        ap.error("Warmdown and LR floor require --lr-schedule wsd")
    return args


def custom_wsd(args):
    return args.warmdown_frac != 0.40 or args.min_lr_frac != 0.0


def schedule_factor(args, step, steps):
    # The legacy schedule divides by the full decay span. Keep its final
    # nonzero step unless the caller opts into the configurable schedule.
    if args.lr_schedule == "wsd" and (args.optimizer == "normuon" or custom_wsd(args)):
        from .research.optim_variants import wsd_factor

        return wsd_factor(step, steps, warmdown_frac=args.warmdown_frac, min_lr_frac=args.min_lr_frac)
    return lr_factor(step, steps, args.lr_schedule)


def model_config(args):
    opts = {
        k: v
        for k, v in vars(args).items()
        if (k.startswith("use_") and k != "use_ademamix")
        or k
        in (
            "xsa_mode",
            "mome_slots",
            "mome_topk",
            "bigram_slots",
            "bigram_topk",
            "bigram_buckets",
            "memory_init",
            "canon_kernel",
            "pointer_heads",
            "pointer_dim",
            "num_moe_experts",
            "moe_topk",
            "moe_expert_dim",
            "moe_shared_dim",
            "moe_aux_loss_coef",
            "moe_bias_lr",
        )
    }
    opts["use_pointer_head"] = opts.pop("use_pointer")
    return MoMEGolfoConfig(args.preset, **{k: v for k, v in opts.items() if v is not None})


def run_recipe(args):
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob("*.py")
        if p.name not in ("modal_app.py", "test_mome.py")
    }
    for filename, enabled in (
        ("research/fast_moe.py", args.fast_moe != "off"),
        ("research/optim_variants.py", args.optimizer == "normuon" or custom_wsd(args)),
    ):
        if enabled:
            hashes[filename] = hashlib.sha256((Path(__file__).parent / filename).read_bytes()).hexdigest()
    options = {k: v for k, v in vars(args).items() if k not in ("salida", "data_dir", "tokenizer")}
    return {
        "options": options,
        "dataset": DATASET,
        "revision": REVISION,
        "shard": SHARD,
        "code": hashes,
        "torch": str(torch.__version__),
        "context": CTX,
    }


def install_fast_paths(model, *, grouped):
    """Use training kernels without changing other models in this process."""
    from torch.utils.checkpoint import checkpoint

    from .research import fast_moe

    original = modeling_mome._compute_suffix_probs
    try:
        fast_moe.install_fast_paths(model, grouped=grouped)
    finally:
        modeling_mome._compute_suffix_probs = original
    for module in model.modules():
        if isinstance(module, modeling_mome.CausalCopyPointerHead):
            module.suffix_probs = fast_moe.fast_suffix_probs
        elif isinstance(module, modeling_mome.SharedSlotReader):
            # Keep shared-slot indexing in the model. Recompute just the gather
            # and reduction, with no second pass through the routing matrices.
            module.mix = partial(checkpoint, module.mix, use_reentrant=False, preserve_rng_state=False)
    return model


def make_optimizer(model, args, steps):
    options = {
        "mome_lr": args.mome_lr,
        "mome_wd": args.mome_wd,
        "mome_eps": args.mome_eps,
        "muon_lr": args.muon_lr,
        "ns_iters": args.ns_iters,
        "emb_beta2": args.emb_beta2,
    }
    if args.optimizer == "normuon":
        from .research.optim_variants import NorMuonPolarExpress

        router_lr = 0.005 if args.adam_lr is None else args.adam_lr
        return NorMuonPolarExpress(
            model,
            total_steps=steps,
            weight_decay=args.muon_wd,
            router_lr=router_lr,
            emb_lr=router_lr if args.emb_lr is None else args.emb_lr,
            use_ademamix=args.use_ademamix,
            warmdown_frac=args.warmdown_frac,
            min_lr_frac=args.min_lr_frac,
            swa_steps=args.swa_steps,
            **options,
        )
    return MoMEOptimizer(
        model,
        adam_lr=args.adam_lr,
        ema_decay=args.ema_decay,
        emb_lr=args.emb_lr,
        muon_wd=args.muon_wd,
        **options,
    )


def budget(model, optimizer, args):
    requested = args.max_rows // args.batch
    kw = {"batch": args.batch, "device": args.device, "opt": optimizer}
    report = audit_flops(model, requested, **kw)
    # Tail-SWA has a fixed cost at the end of the run, including after a cut.
    tail = report["breakdown"]["optimizer_details"].get("tail_swa", 0)
    per_step = (report["flops_extended_causal"] - tail) // requested
    steps = min(
        requested,
        (MINIGOLFO_CAP - tail) // per_step,
        MINIGOLFO_CAP // (report["flops_6nd_active"] // requested),
    )
    if not model.config.modern:
        # Keep the reference control on exactly the same prefix as stock baseline_mome.
        # 3,636 full batches at 128, established by the full-length audit.
        steps = min(steps, 465_408 // args.batch)
    if steps < 1:
        raise ValueError("A single batch exceeds the FLOPs cap")
    if steps < requested:
        full = report
        if args.optimizer == "normuon":
            kw["opt"] = make_optimizer(model, args, steps)
        report = audit_flops(model, steps, **kw)
        report["requested_comparison"] = full
        print(f"Strict matched budget: {steps} steps instead of {requested}", flush=True)
    if not report["within_minigolfo_cap"]:
        raise RuntimeError("Compute cap exceeded")
    return report


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def restore(path, recipe, steps, model, opt):
    if not path.exists():
        return 0, 0.0, 0
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["recipe"] != recipe or state["steps"] != steps or not 0 <= state["step"] <= steps:
        raise ValueError("Incompatible resume. Use the original recipe and code or a new output directory")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"], state["elapsed"], state["peak_bytes"]


def train(args):
    if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Expected the official Minigolfo tokenizer")
    out = args.salida
    out.mkdir(parents=True, exist_ok=True)
    cuda = args.device == "cuda"
    if cuda:
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.semilla)
    model = MoMEGolfoForCausalLM(model_config(args)).to(args.device).train()
    requested = args.max_rows // args.batch
    opt = make_optimizer(model, args, requested)
    recipe = run_recipe(args)
    audit = budget(model, opt, args)
    steps = audit["steps"]
    if args.optimizer == "normuon" and steps != requested:
        opt = make_optimizer(model, args, steps)
    resume = out / "resume.pt"
    start, elapsed, peak = restore(resume, recipe, steps, model, opt)
    write_json(out / "flops_audit.json", audit)
    if start == steps and (out / "resumen.json").exists():
        return json.loads((out / "resumen.json").read_text())
    rows = load_rows(args.data_dir, steps * args.batch)
    if args.fast_moe != "off":
        install_fast_paths(model, grouped=args.fast_moe == "grouped")
    forward = torch.compile(model) if cuda and not args.no_compile else model
    cuts = [(max(1, round(steps * pct / 100)), pct) for pct in args.cuts]
    log_path = out / "log.jsonl"
    if log_path.exists():
        lines = log_path.read_text().splitlines(keepends=True)
        log_path.write_text("".join(s for s in lines if s.endswith("\n") and json.loads(s)["step"] <= start))
    mark = begin = time.monotonic()
    window = torch.zeros((), device=args.device)
    last = start
    with log_path.open("a") as log:
        for i in range(start, steps):
            batch = torch.from_numpy(rows[i * args.batch : (i + 1) * args.batch].astype(np.int64))
            batch = batch.to(args.device)
            factor = schedule_factor(args, i, steps)
            opt.zero_grad()
            for chunk in batch.split(args.microbatch):
                with torch.autocast(device_type=args.device, dtype=torch.bfloat16, enabled=cuda):
                    loss = forward(chunk[:, :-1], targets=chunk[:, 1:]) * (len(chunk) / args.batch)
                loss.backward()
                window += loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(factor)
            done = i + 1
            exports = [pct for step, pct in cuts if step == done]
            save = exports or (args.save_every and done % args.save_every == 0)
            if save or done % 25 == 0:
                mean = window.item() / (done - last)
                if not math.isfinite(mean):
                    raise RuntimeError(f"Nonfinite loss at step {done}")
                line = {
                    "step": done,
                    "tokens": done * args.batch * CTX,
                    "loss": mean,
                    "lr_factor": factor,
                    "tokens_per_s": round((done - last) * args.batch * CTX / (time.monotonic() - mark)),
                }
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
                window.zero_()
                last, mark = done, time.monotonic()
            if save:
                for pct in exports:
                    with opt.averaged_weights():
                        export_hf_checkpoint(model, args.tokenizer, out / f"ck_{pct:03d}")
                peak = max(peak, torch.cuda.max_memory_allocated() if cuda else 0)
                state = {
                    "recipe": recipe,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "step": done,
                    "steps": steps,
                    "elapsed": elapsed + time.monotonic() - begin,
                    "peak_bytes": peak,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if cuda else None,
                }
                tmp = out / "resume.tmp.pt"
                torch.save(state, tmp)
                tmp.replace(resume)
    seconds = elapsed + time.monotonic() - begin
    summary = {
        "recipe": recipe,
        "preset": args.preset,
        "semilla": args.semilla,
        "steps": steps,
        "tokens": audit["tokens"],
        "rows": steps * args.batch,
        "repeated_rows": 0,
        "checkpoints": {f"ck_{pct:03d}": step for step, pct in cuts},
        "seconds": seconds,
        "tokens_per_s": round(audit["tokens"] / seconds),
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "gpu_hours": seconds / 3600 if cuda else 0,
        "peak_vram_gib": peak / 2**30,
        "params": audit["params"],
        "flops_6nd_active": audit["flops_6nd_active"],
        "flops_extended_causal": audit["flops_extended_causal"],
    }
    write_json(out / "resumen.json", summary)
    return summary


if __name__ == "__main__":
    print(json.dumps(train(parse_args()), indent=2))
