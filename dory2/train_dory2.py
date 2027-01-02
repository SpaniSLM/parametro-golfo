#!/usr/bin/env python3
import argparse
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

from configuration_dory2 import (
    COMPACT_LAYER_TYPES,
    DEFAULT_LAYER_TYPES,
    NONLOOP_30_LAYER_TYPES,
    Dory2Config,
)
from modeling_dory2 import Dory2ForCausalLM, active_matmul_params, count_unique_params

ROOT = Path(__file__).resolve().parent.parent
DORY_DIR = Path(__file__).resolve().parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {
    "minigolfo": {"budget_flops": 292_897_989_328_896_000, "ficheros": 1},
    "golfo": {"budget_flops": 1_171_591_957_315_584_000, "ficheros": 4},
}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 128, 101
LR, BETAS, WEIGHT_DECAY, CLIP = 1e-3, (0.9, 0.95), 0.1, 1.0
WARMUP_FRAC, DECAY_START_FRAC, FLOOR = 0.02, 0.80, 0.05
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)

ARCH_PRESETS = {
    "7-12-7-d640": dict(
        hidden_size=640,
        layer_types=DEFAULT_LAYER_TYPES,
        n_input_layers=7,
        n_recurrent_layers=12,
        n_output_layers=7,
        num_attention_heads=10,
        num_key_value_heads=5,
        head_dim=64,
        intermediate_size=2560,
        linear_num_value_heads=20,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_key_head_dim=64,
        default_max_loops=4,
    ),
    "4-8-4-d640": dict(
        hidden_size=640,
        layer_types=COMPACT_LAYER_TYPES,
        n_input_layers=4,
        n_recurrent_layers=8,
        n_output_layers=4,
        num_attention_heads=10,
        num_key_value_heads=5,
        head_dim=64,
        intermediate_size=2560,
        linear_num_value_heads=20,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_key_head_dim=64,
        default_max_loops=8,
    ),
    "4-8-4-d576": dict(
        hidden_size=576,
        layer_types=COMPACT_LAYER_TYPES,
        n_input_layers=4,
        n_recurrent_layers=8,
        n_output_layers=4,
        num_attention_heads=9,
        num_key_value_heads=3,
        head_dim=64,
        intermediate_size=2304,
        linear_num_value_heads=18,
        linear_value_head_dim=32,
        linear_num_key_heads=3,
        linear_key_head_dim=64,
        default_max_loops=8,
    ),
    "nonloop-30-d640": dict(
        hidden_size=640,
        layer_types=NONLOOP_30_LAYER_TYPES,
        n_input_layers=30,
        n_recurrent_layers=0,
        n_output_layers=0,
        num_attention_heads=10,
        num_key_value_heads=5,
        head_dim=64,
        intermediate_size=2560,
        linear_num_value_heads=20,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_key_head_dim=64,
        default_max_loops=1,
    ),
}


def load_rows(stage: str) -> np.ndarray:
    parts = []
    for i in range(STAGES[stage]["ficheros"]):
        path = hf_hub_download(
            DATASET,
            f"data/train-{i:05d}-of-00004.parquet",
            repo_type="dataset",
            revision=REVISION,
        )
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def lr_at(progress: float, peak_lr: float = LR) -> float:
    # WSD: linear warmup [0, w], constant [w, d], 1 - sqrt(u) decay [d, 1]
    p = min(max(progress, 0.0), 1.0)
    if p < WARMUP_FRAC:
        return peak_lr * max(p, 1e-6) / WARMUP_FRAC
    if p < DECAY_START_FRAC:
        return peak_lr
    u = (p - DECAY_START_FRAC) / max(1.0 - DECAY_START_FRAC, 1e-6)
    return peak_lr * (FLOOR + (1.0 - FLOOR) * (1.0 - math.sqrt(min(u, 1.0))))


def is_conditioning_param(name: str) -> bool:
    return (
        "loop_conditioner" in name
        or "loop_conditioning" in name
        or "loop_seam" in name
    )


def split_decay_groups(named_params, lr: float):
    decay, no_decay = [], []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and not getattr(p, "_no_weight_decay", False) and "conv1d" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": WEIGHT_DECAY, "lr": lr})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "lr": lr})
    return groups


def build_optimizer(net: Dory2ForCausalLM, lr: float, include_cond: bool):
    selected = [
        (n, p) for n, p in net.named_parameters()
        if include_cond or not is_conditioning_param(n)
    ]
    groups = split_decay_groups(selected, lr)
    return torch.optim.AdamW(groups, lr=lr, betas=BETAS, fused=torch.cuda.is_available())


def add_conditioning_to_optimizer(opt: torch.optim.Optimizer, net: Dory2ForCausalLM, lr: float) -> None:
    selected = [(n, p) for n, p in net.named_parameters() if is_conditioning_param(n)]
    for g in split_decay_groups(selected, lr):
        opt.add_param_group(g)


def save_hf(net: Dory2ForCausalLM, out: Path, n_loops: int, use_cond: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    orig_loops = net.config.n_recurrent_loops
    orig_cond = net.config.use_loop_conditioning
    net.config.n_recurrent_loops = n_loops
    net.config.use_loop_conditioning = use_cond
    net.config.auto_map = {
        "AutoConfig": "configuration_dory2.Dory2Config",
        "AutoModelForCausalLM": "modeling_dory2.Dory2ForCausalLM",
    }
    net.save_pretrained(out, safe_serialization=True)
    net.config.n_recurrent_loops = orig_loops
    net.config.use_loop_conditioning = orig_cond
    for fname in ("configuration_dory2.py", "modeling_dory2.py"):
        shutil.copy2(DORY_DIR / fname, out / fname)
    tok = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    PreTrainedTokenizerFast(
        tokenizer_file=str(tok),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--arquitectura", choices=list(ARCH_PRESETS), default="7-12-7-d640")
    ap.add_argument("--variante", default="dory2-640-7-12-7")
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--microbatch-loop", type=int, default=None)
    ap.add_argument("--pasos", type=int)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--switch-frac", type=float, default=0.50)
    ap.add_argument("--override-frac", type=float, default=0.125)
    ap.add_argument("--max-loops", type=int, default=None)
    ap.add_argument("--exit-prior", choices=["first_only", "ones"], default="first_only")
    ap.add_argument("--budget-mode", choices=["exact", "6nd"], default="exact")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--eval-on-ckpt", action="store_true")
    ap.add_argument("--eval-final-loops", type=int, nargs="+", default=None)
    ap.add_argument("--eval-batch-size", default="16")
    ap.add_argument("--eval-copa", action="store_true")
    ap.add_argument("--init-from-ckpt", type=Path, default=None)
    ap.add_argument("--init-step", type=int, default=0)
    ap.add_argument("--init-flops-6nd", type=int, default=0)
    ap.add_argument("--init-flops-exact", type=int, default=0)
    ap.add_argument("--rewarmup-steps", type=int, default=0)
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.variante):
        ap.error("--variante inválido")
    preset = ARCH_PRESETS[args.arquitectura]
    if args.max_loops is None:
        args.max_loops = preset["default_max_loops"]
    if preset["n_recurrent_layers"] == 0:
        args.max_loops = 1
        args.switch_frac = 2.0
    if args.microbatch_loop is None:
        args.microbatch_loop = args.microbatch
    if args.salida is None:
        name = f"{args.variante}-s{args.semilla}"
        if args.pasos is not None:
            name += f"-p{args.pasos}"
        args.salida = ROOT / "resultados" / "dory2" / args.etapa / name
    return args


def make_config(args) -> Dory2Config:
    preset = {k: v for k, v in ARCH_PRESETS[args.arquitectura].items() if k != "default_max_loops"}
    return Dory2Config(
        vocab_size=VOCAB,
        max_position_embeddings=CTX,
        n_recurrent_loops=args.max_loops,
        loop_conditioning_max_loops=args.max_loops,
        use_loop_conditioning=False,
        loop_exit_prior=args.exit_prior,
        **preset,
    )


def make_batch_chunks(batch: torch.Tensor, in_mixed: bool, k_maj: int, mb: int, mb_loop: int, n_override_seqs: int):
    if not in_mixed or k_maj == 1:
        return [(c, 1) for c in batch.split(mb)]
    if n_override_seqs <= 0:
        return [(c, k_maj) for c in batch.split(mb_loop)]
    ovr = batch[:n_override_seqs]
    rest = batch[n_override_seqs:]
    chunks = [(c, 1) for c in ovr.split(min(mb, n_override_seqs))]
    chunks.extend((c, k_maj) for c in rest.split(mb_loop))
    return chunks


def main():
    args = parse_args()
    out = args.salida
    out.mkdir(parents=True, exist_ok=True)
    budget_flops = STAGES[args.etapa]["budget_flops"]

    cfg = make_config(args)
    has_rec = cfg.n_recurrent_layers > 0
    flops_table = {
        (k, cond): active_matmul_params(cfg, k, cond)
        for k in range(1, args.max_loops + 1)
        for cond in (False, True)
    }

    rows = load_rows(args.etapa)
    torch.manual_seed(args.semilla)
    torch.cuda.manual_seed_all(args.semilla)
    torch.set_float32_matmul_precision("high")

    net = Dory2ForCausalLM(cfg).cuda()
    if args.grad_checkpoint:
        for layer in net.model.layers:
            orig_fwd = layer.forward
            def _ckpt_fwd(x, c=None, _fn=orig_fwd):
                return torch.utils.checkpoint.checkpoint(_fn, x, c, use_reentrant=False)
            layer.forward = _ckpt_fwd

    n_unique = count_unique_params(net)
    n_override_seqs = round(args.override_frac * BATCH) if has_rec else 0

    resume_path = out / "resume.pt"
    in_mixed = has_rec and (args.switch_frac <= 0.0)
    opt = build_optimizer(net, args.lr, include_cond=in_mixed)
    rng = random.Random(args.semilla + 1000)

    step = 0
    cum_flops_6nd = 0
    cum_flops_exact = 0
    cum_tokens = 0
    elapsed = 0.0
    saved_ckpts = set()
    loop_counts_seen = {k: 0 for k in range(1, args.max_loops + 1)}

    if resume_path.exists():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        net.load_state_dict(st["model"])
        in_mixed = st["in_mixed"]
        if in_mixed:
            opt = build_optimizer(net, args.lr, include_cond=True)
        opt.load_state_dict(st["opt"])
        rng.setstate(st["rng_state"])
        step = st["step"]
        cum_flops_6nd = st["cum_flops_6nd"]
        cum_flops_exact = st["cum_flops_exact"]
        cum_tokens = st["cum_tokens"]
        elapsed = st["elapsed"]
        saved_ckpts = set(st["saved_ckpts"])
        loop_counts_seen = st["loop_counts_seen"]
        del st
    elif args.init_from_ckpt is not None:
        from safetensors.torch import load_file
        sd = load_file(str(args.init_from_ckpt / "model.safetensors"), device="cpu")
        if "lm_head.weight" not in sd and "model.embed_tokens.weight" in sd:
            sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
        net.load_state_dict(sd, strict=True)
        net.tie_weights()
        step = args.init_step
        cum_tokens = step * BATCH * CTX
        cum_flops_6nd = args.init_flops_6nd
        cum_flops_exact = args.init_flops_exact
        loop_counts_seen[1] = step * BATCH
        cur_frac = (cum_flops_exact if args.budget_mode == "exact" else cum_flops_6nd) / budget_flops
        for c_frac in CHECKPOINTS:
            if cur_frac >= c_frac:
                saved_ckpts.add(round(c_frac * 100))
        if has_rec and cur_frac >= args.switch_frac:
            in_mixed = True
            opt = build_optimizer(net, args.lr, include_cond=True)
            for layer in net.model.layers:
                if layer.loop_conditioning is not None:
                    layer.loop_conditioning.zero_init_heads()
            net.model.loop_seam.zero_init_heads()
        print(
            f"WARM-START from {args.init_from_ckpt} step={step} tokens={cum_tokens} "
            f"flops_exact={cum_flops_exact:.3e} mixed={in_mixed} exit_prior={args.exit_prior}",
            flush=True,
        )

    net.config.use_loop_conditioning = in_mixed
    if not args.no_compile:
        torch._dynamo.config.cache_size_limit = 64
        for layer in net.model.layers:
            layer.compile()
        if net.model.state_update is not None:
            net.model.state_update.compile()
        if net.model.loop_seam is not None:
            net.model.loop_seam.compile()

    def compute_loss(hidden: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = net.lm_head(hidden)
        return F.cross_entropy(logits.reshape(-1, VOCAB), target.reshape(-1))

    loss_fn = torch.compile(compute_loss) if not args.no_compile else compute_loss

    def tracked_flops() -> int:
        return cum_flops_exact if args.budget_mode == "exact" else cum_flops_6nd

    log_f = open(out / "log.jsonl", "a", encoding="utf-8")
    t0 = mark = time.time()
    window_loss = torch.zeros((), device="cuda")
    window_tokens = 0
    steps_in_window = 0

    def maybe_save_checkpoint(force_100: bool = False):
        nonlocal in_mixed
        frac = tracked_flops() / budget_flops
        for c_frac in CHECKPOINTS:
            pct = round(c_frac * 100)
            if pct in saved_ckpts:
                continue
            if frac >= c_frac or (force_100 and pct == 100):
                save_k = args.max_loops if in_mixed else 1
                save_hf(net, out / f"ck_{pct:03d}", n_loops=save_k, use_cond=in_mixed)
                saved_ckpts.add(pct)
                tmp = resume_path.with_name("resume.tmp.pt")
                torch.save(
                    {
                        "model": net.state_dict(),
                        "opt": opt.state_dict(),
                        "rng_state": rng.getstate(),
                        "in_mixed": in_mixed,
                        "step": step,
                        "cum_flops_6nd": cum_flops_6nd,
                        "cum_flops_exact": cum_flops_exact,
                        "cum_tokens": cum_tokens,
                        "elapsed": elapsed + time.time() - t0,
                        "saved_ckpts": sorted(saved_ckpts),
                        "loop_counts_seen": loop_counts_seen,
                    },
                    tmp,
                )
                tmp.replace(resume_path)
                print(
                    f"checkpoint ck_{pct:03d} step={step} tokens={cum_tokens} "
                    f"flops_6nd={cum_flops_6nd:.3e} flops_exact={cum_flops_exact:.3e} mixed={in_mixed}",
                    flush=True,
                )
                if args.eval_on_ckpt:
                    torch.cuda.empty_cache()
                    if pct == 100 and args.eval_final_loops:
                        eval_loops = [str(k) for k in args.eval_final_loops]
                    elif in_mixed:
                        eval_loops = [str(k) for k in range(1, args.max_loops + 1)]
                    else:
                        eval_loops = ["1"]
                    cmd = [
                        sys.executable, "-u", str(DORY_DIR / "eval_dory2.py"),
                        str(out / f"ck_{pct:03d}"),
                        "--loops", *eval_loops,
                        "--batch-size", args.eval_batch_size,
                    ]
                    if pct == 100:
                        cmd.append("--diagnostics")
                        if args.eval_copa:
                            cmd.append("--copa")
                    subprocess.run(cmd, check=True, cwd=str(ROOT))

    while True:
        if args.pasos is not None and step >= args.pasos:
            break
        if args.pasos is None and tracked_flops() >= budget_flops:
            break
        if (step + 1) * BATCH > len(rows):
            break

        if has_rec and (not in_mixed) and (tracked_flops() / budget_flops) >= args.switch_frac:
            maybe_save_checkpoint()
            in_mixed = True
            net.config.use_loop_conditioning = True
            for layer in net.model.layers:
                if layer.loop_conditioning is not None:
                    layer.loop_conditioning.zero_init_heads()
            net.model.loop_seam.zero_init_heads()
            cur_lr = lr_at(tracked_flops() / budget_flops, args.lr)
            add_conditioning_to_optimizer(opt, net, cur_lr)
            print(
                f"SWITCH -> mixed-depth + loop conditioning at step={step} "
                f"tokens={cum_tokens} flops_exact={cum_flops_exact:.3e} lr={cur_lr:.6f}",
                flush=True,
            )

        progress = (step / args.pasos) if args.pasos is not None else (tracked_flops() / budget_flops)
        cur_lr = lr_at(progress, args.lr)
        if args.rewarmup_steps > 0 and args.init_from_ckpt is not None:
            local_step = step - args.init_step
            if local_step < args.rewarmup_steps:
                cur_lr *= (local_step + 1) / args.rewarmup_steps
        for g in opt.param_groups:
            g["lr"] = cur_lr

        batch = torch.from_numpy(rows[step * BATCH : (step + 1) * BATCH].astype(np.int64))
        k_maj = rng.randint(1, args.max_loops) if in_mixed else 1
        chunk_pairs = make_batch_chunks(batch, in_mixed, k_maj, args.microbatch, args.microbatch_loop, n_override_seqs)

        opt.zero_grad(set_to_none=True)
        step_flops_6nd = 0
        step_flops_exact = 0
        for chunk, k_mb in chunk_pairs:
            chunk = chunk.cuda(non_blocking=True)
            mb_tok = chunk.shape[0] * CTX
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = net.model(
                    chunk[:, :-1],
                    num_loops=k_mb,
                    use_loop_conditioning=in_mixed,
                )
                loss = loss_fn(hidden, chunk[:, 1:])
            (loss * (chunk.shape[0] / BATCH)).backward()
            window_loss += loss.detach() * (chunk.shape[0] / BATCH)
            ft = flops_table[(k_mb, in_mixed)]
            step_flops_6nd += ft["flops_6nd_per_tok"] * mb_tok
            step_flops_exact += ft["flops_exact_per_tok"] * mb_tok
            loop_counts_seen[k_mb] += chunk.shape[0]

        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        opt.step()

        step += 1
        cum_tokens += BATCH * CTX
        cum_flops_6nd += step_flops_6nd
        cum_flops_exact += step_flops_exact
        window_tokens += BATCH * CTX
        steps_in_window += 1

        if step % 25 == 0 or (args.pasos is not None and step == args.pasos) or tracked_flops() >= budget_flops:
            mean = window_loss.item() / steps_in_window
            if not math.isfinite(mean):
                raise RuntimeError(f"Non-finite loss at step {step}: {mean}")
            dt = time.time() - mark
            tps = window_tokens / max(dt, 1e-6)
            line = {
                "paso": step,
                "tokens": cum_tokens,
                "flops_6nd": cum_flops_6nd,
                "flops_exact": cum_flops_exact,
                "progreso": round(tracked_flops() / budget_flops, 4),
                "mixed": in_mixed,
                "perdida": round(mean, 4),
                "lr": round(cur_lr, 7),
                "tokens_por_s": round(tps),
            }
            print(json.dumps(line), file=log_f, flush=True)
            print(line, flush=True)
            window_loss = torch.zeros((), device="cuda")
            window_tokens = 0
            steps_in_window = 0
            mark = time.time()

        if args.pasos is None:
            maybe_save_checkpoint()

    if args.pasos is None:
        maybe_save_checkpoint(force_100=True)
    else:
        save_hf(net, out / "ck_smoke", n_loops=args.max_loops if in_mixed else 1, use_cond=in_mixed)

    seconds = elapsed + time.time() - t0
    n_act_mean = round(cum_flops_6nd / max(6 * cum_tokens, 1))
    summary = {
        "etapa": args.etapa,
        "arquitectura": args.arquitectura,
        "variante": args.variante,
        "parcial": args.pasos is not None,
        "semilla": args.semilla,
        "budget_mode": args.budget_mode,
        "exit_prior": args.exit_prior,
        "max_loops": args.max_loops,
        "parametros_unicos": n_unique,
        "parametros_activos_media": n_act_mean,
        "parametros_activos_k1": flops_table[(1, False)]["n_eff"],
        "parametros_activos_k1_cond": flops_table[(1, True)]["n_eff"] if has_rec else flops_table[(1, False)]["n_eff"],
        "parametros_activos_kmax_cond": flops_table[(args.max_loops, True)]["n_eff"] if has_rec else flops_table[(1, False)]["n_eff"],
        "pasos": step,
        "tokens": cum_tokens,
        "flops_6nd": cum_flops_6nd,
        "flops_exact": cum_flops_exact,
        "presupuesto_flops": budget_flops,
        "switch_frac": args.switch_frac,
        "override_frac": args.override_frac,
        "loop_counts_seqs": loop_counts_seen,
        "gpus": 1,
        "gpu": torch.cuda.get_device_name(),
        "segundos": round(seconds),
        "horas_gpu": round(seconds / 3600, 3),
        "tokens_por_s": round(cum_tokens / max(seconds, 1e-6)),
        "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "dataset": DATASET,
        "revision": REVISION,
        "torch": torch.__version__,
    }
    (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1), flush=True)
    log_f.close()


if __name__ == "__main__":
    main()
