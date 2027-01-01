"""unamuno-v3, phase 2: post-training Group-256 ternary QAT (TQ2_0) with self-distillation.

Runs after the float contest run (train_w7.py) and outside its 3e17 FLOPs budget; it declares its own tokens
and FLOPs. Recipe of RHerAle/ternary (src/train_qat.py, src/distill_loss.py) on this model:

- Student: the float `ck_100_raw` of phase 1 (weights without EMA) with the quantizer mounted (tq2_qat.py).
  Teacher: the same checkpoint, frozen, forward only (no_grad, BF16 autocast on GPU).
- lam ramps linearly from 0 to 1 over the first `--ramp` (30 %) of the steps and stays at 1.
- Loss: (1 - w) * CE + w * KL over the teacher's Top-K tokens plus a tail bucket (w = 0.5, K = 64, T = 1),
  on the final distribution of the model (the 11-branch mixture), not on one branch. No dropout, no Domain
  Annealing, no auxiliary losses, no EMA.
- Data: the first rows of the phase-1 dataset, in order (50 M tokens by default).
- Optimizer: the one of phase 1 with fresh state (NorMuon on the trunk matrices, AdamW on the rest, no
  AdEMAMix) and every peak learning rate multiplied by `--lr-scale` (0.1); 5 % warm-up and cosine decay to
  0.1 of the peak, as in the fork. NorMuon steps are relative to each matrix, so a fraction of the phase-1
  schedule is meaningful here, while AdamW 1e-4 was tuned on other models.
- Frozen: the tables indexed by token or by hash (embeddings, MorphEmbed, value embeddings, lexical memory,
  Engram) and the MoE routers. Everything else trains: the ternary matrices (latent weights) and the dense
  float parameters around them (output heads, float projections, gates, scalars, splines, convolutions).

Output: `<out>/ck_tq2` (weights q.to(float16) * alpha_fp16 in float32, quantizer off in the config,
`tq2_audit.json`), `log.jsonl` and `resumen.json`. Resumes from `<out>/_resume/state.pt`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_audit_w7 import audit_flops_w7
from modeling_w7 import Gen27W7ForCausalLM, build_tokenizer_tables, make_w7_config
from optim_w7 import NorMuonW7Optim
from tq2_qat import distill_loss, freeze_for_qat, teacher_topk, tq2_export_state_dict, tq2_lambda, tq2_refresh
from train_w7 import (
    SEQ_LEN,
    ensure_tokenizer,
    load_snapshot,
    open_shard0_prefix,
    save_hf_checkpoint_w7,
    save_snapshot,
    slice_wrap_2d,
)

# Elementwise work of the distillation per token and vocabulary entry that FlopCounterMode does not see
# (two softmaxes, mixture, log-normalisation and Top-K, student forward + backward and teacher forward)
DISTILL_FLOPS_PER_TOKEN_VOCAB = 64


def load_student_teacher(make_cfg, ck_dir: Path, device: str):
    """Student (quantizer mounted, lam = 0) and frozen teacher from one float checkpoint. `make_cfg()` returns
    a fresh float config of the checkpoint's architecture."""
    if json.loads((ck_dir / "config.json").read_text(encoding="utf-8")).get("tq2_lam"):
        raise ValueError(f"{ck_dir.name} already holds quantized weights; phase 2 starts from a float checkpoint")
    sd = load_file(str(ck_dir / "model.safetensors"), device=device)
    cfg = make_cfg()
    cfg.tq2_qat = True
    net = Gen27W7ForCausalLM(cfg).to(device).train()
    net.load_state_dict(sd, strict=True)
    # train(): the fast training forward (SDPA, grouped_mm); no dropout is ever passed, so it is deterministic
    teacher = Gen27W7ForCausalLM(make_cfg()).to(device).train()
    teacher.load_state_dict(sd, strict=True)
    teacher.requires_grad_(False)
    return net, teacher


def build_qat_optim(net, batch: int, steps: int, lr_scale: float) -> NorMuonW7Optim:
    """Phase-1 optimizer and weight decays (train_w7.py defaults, batch 64) with fresh state, peak learning
    rates times `lr_scale`, 5 % warm-up, cosine decay to 0.1 of the peak and no AdEMAMix (its slow average
    would span the lam ramp). Frozen parameters are left out by `split_w7_params`."""
    return NorMuonW7Optim(
        net,
        batch=batch,
        lr_matrix=0.0125 * lr_scale,
        lr_tokens=0.008 * lr_scale,
        lr_pairs=0.008 * lr_scale,
        lr_head=0.0016 * lr_scale,
        lr_scalar=0.006 * lr_scale,
        wd_matrix=0.025,
        wd_tokens=0.0,
        wd_pairs=0.03,
        wd_head=0.015,
        ns_iters=5,
        expert_ns_iters=3,
        warmup=max(1, round(0.05 * steps)),
        ramp=max(1, round(600 * (64.0 / batch))),
        decay_frac=0.95,
        decay_shape="cosine",
        floor=0.1,
        cautious_wd=True,
        use_ademamix=False,
    )


def qat_step(
    net, teacher, opt, i: int, steps: int, tok: torch.Tensor, micro: int, ramp: float, kl_weight: float, topk: int,
    device: str, loss_fn=distill_loss, teacher_fn=teacher_topk,
) -> dict:
    """Optimizer step i (0-based) on `tok` [batch, T + 1]: quantizer refresh with this step's lam, gradient
    accumulation over micro-batches (teacher Top-K, then student loss), clipping and optimizer update."""
    lam = tq2_lambda(i + 1, steps, 0.0, ramp)
    tq2_refresh(net, lam)  # once per step: weights do not change between micro-batches
    net.zero_grad(set_to_none=True)
    batch = tok.size(0)
    acc = torch.zeros(3, device=tok.device)
    for m0 in range(0, batch, micro):
        b = tok[m0 : m0 + micro]
        with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.enable_grad():
            t_logp, t_idx = teacher_fn(teacher, b[:, :-1], topk)
            loss, ce, kl = loss_fn(net, b[:, :-1], b[:, 1:], t_logp, t_idx, kl_weight)
        (loss * (b.size(0) / batch)).backward()
        acc += torch.stack((loss.detach().float(), ce.float(), kl.float())) * (b.size(0) / batch)
    grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    lr = opt.step(i, steps)
    loss_v, ce_v, kl_v = acc.tolist()
    return {"step": i + 1, "tq2_lam": round(lam, 5), "loss": round(loss_v, 5), "ce": round(ce_v, 5),
            "kl": round(kl_v, 5), "grad": round(float(grad), 4), "lr": round(lr, 8)}


def export_ck_tq2(net, tok_path: Path, dst: Path) -> None:
    """Ternary checkpoint: q.to(float16) * alpha_fp16 in float32, quantizer off in the config, tq2_audit.json."""
    save_hf_checkpoint_w7(net, tq2_export_state_dict(net, net.state_dict(), 1.0), tok_path, dst, tq2_lam=1.0)


def teacher_row_flops(teacher, seq_len: int, topk: int, device: str) -> int:
    """FlopCounterMode FLOPs of the teacher forward on one row (FP32 per-expert path, full causal square)."""
    ids = torch.randint(2, teacher.config.vocab_size, (1, seq_len), device=device)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as fc:
        teacher_topk(teacher, ids, topk, use_grouped_mm=False)
    return int(fc.get_total_flops())


def qat_flops(audit: dict, teacher_row: int, vocab: int) -> dict:
    """FLOPs of phase 2 from the student audit (`audit_flops_w7`: forward + backward of the same matrix
    products, optimizer and quantizer) plus the teacher forward and the elementwise distillation work.
    Declared = max of the N*D rule (6 student + 2 teacher forward, active parameters) and the extended count."""
    tokens = audit["tokens"]
    teacher = teacher_row * (tokens // audit["seq_len"])
    distill = DISTILL_FLOPS_PER_TOKEN_VOCAB * vocab * tokens
    nd = audit["flops_6nd_active"] + 2 * audit["parametros"]["activos"] * tokens
    ext = audit["flops_extended_causal"] + teacher + distill
    return {
        "tokens": tokens,
        "steps": audit["steps"],
        "alumno_6nd_activos": audit["flops_6nd_active"],
        "alumno_extendida": audit["flops_extended_causal"],
        "alumno_cuantizador": audit["breakdown"]["tq2_qat"],
        "profesor_forward": teacher,
        "destilacion_elemento_a_elemento": distill,
        "flops_8nd_activos": nd,
        "flops_extendida": ext,
        "flops_declarados": max(nd, ext),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="unamuno-v3 phase 2: ternary QAT (TQ2_0) with self-distillation")
    ap.add_argument("--preset", choices=("unamuno_v3_e32", "unamuno_v3_e64"), required=True)
    ap.add_argument("--src", type=Path, required=True, help="float checkpoint of phase 1 (ck_100_raw): student init and teacher")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--tokens", type=int, default=50_000_000, help="training tokens (first rows of the dataset, in order)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--ramp", type=float, default=0.30, help="lam ramps from 0 to 1 over this fraction of the steps")
    ap.add_argument("--kl-weight", type=float, default=0.5)
    ap.add_argument("--kl-topk", type=int, default=64)
    ap.add_argument("--lr-scale", type=float, default=0.1, help="multiplies every peak learning rate of phase 1")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-export", action="store_true", help="skip ck_tq2 (speed and memory measurements)")
    return ap


def run_qat(args: argparse.Namespace) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)
    batch = args.batch
    micro = min(args.micro, batch)
    while batch % micro != 0 and micro > 1:
        micro -= 1
    steps = args.tokens // SEQ_LEN // batch
    rows = steps * batch
    assert steps >= 1 and 0.0 <= args.ramp <= 1.0 and 0.0 <= args.kl_weight <= 1.0

    tok_path = ensure_tokenizer(args.cache_dir)
    tables = build_tokenizer_tables(json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"])
    tok_mm, _, _ = open_shard0_prefix(args.cache_dir, rows)

    def make_cfg():
        return make_w7_config(args.preset, int(tables["morph_vocab_size"]), int(tables["morph_nnz"]))

    torch.manual_seed(args.seed)
    net, teacher = load_student_teacher(make_cfg, args.src, device)
    frozen = set(freeze_for_qat(net))
    opt = build_qat_optim(net, batch, steps, args.lr_scale)
    sched = {"start": 0.0, "full": args.ramp, "steps": steps, "kl_weight": args.kl_weight, "kl_topk": args.kl_topk,
             "lr_scale": args.lr_scale}

    audit = audit_flops_w7(net, opt, batch, micro, steps, SEQ_LEN, device, use_ema=False)
    flops = qat_flops(audit, teacher_row_flops(teacher, SEQ_LEN, args.kl_topk, device), net.config.vocab_size)
    print("BUDGET_QAT_TQ2:", json.dumps(flops), flush=True)

    start_step, elapsed_prev = 0, 0.0
    resume_file = args.out / "_resume" / "state.pt"
    if resume_file.is_file():
        start_step, elapsed_prev = load_snapshot(resume_file, net, None, opt, device, sched)
        print(f"RESUMED from step {start_step}/{steps}", flush=True)

    use_compile = (not args.no_compile) and device.startswith("cuda")
    loss_fn = torch.compile(distill_loss, dynamic=False) if use_compile else distill_loss
    teacher_fn = torch.compile(teacher_topk, dynamic=False) if use_compile else teacher_topk

    n_train = sum(p.numel() for n, p in net.named_parameters() if n not in frozen)
    n_frozen = sum(p.numel() for n, p in net.named_parameters() if n in frozen)
    meta = {
        "fase": "qat_tq2",
        "preset": args.preset,
        "desde": args.src.name,
        "tq2": sched,
        "seed": args.seed,
        "batch": batch,
        "micro": micro,
        "steps": steps,
        "tokens": rows * SEQ_LEN,
        "filas": rows,
        "parametros_entrenables": n_train,
        "parametros_congelados": n_frozen,
        "flops": flops,
    }
    (args.out / "receta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    t0 = time.monotonic()
    last_save = t0
    rec = None
    with (args.out / "log.jsonl").open("a" if start_step > 0 else "w", buffering=1, encoding="utf-8") as stream:
        for i in range(start_step, steps):
            tok = torch.from_numpy(slice_wrap_2d(tok_mm, i * batch, (i + 1) * batch, wrap_rows=rows))
            tok = tok.to(device, dtype=torch.long, non_blocking=True)
            rec = qat_step(net, teacher, opt, i, steps, tok, micro, args.ramp, args.kl_weight, args.kl_topk, device,
                           loss_fn, teacher_fn)
            step = i + 1
            if step <= 3 or step % 20 == 0 or step == steps:
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                elapsed = elapsed_prev + (time.monotonic() - t0)
                rec |= {
                    "tokens": step * batch * SEQ_LEN,
                    "sec": round(elapsed, 2),
                    "vram_gib": round((torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0, 2),
                }
                line = json.dumps(rec)
                print(line, file=stream)
                print(line, flush=True)
                if step < steps and (time.monotonic() - last_save) >= 600.0:
                    save_snapshot(resume_file, step, elapsed, net, None, opt, sched)
                    last_save = time.monotonic()

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    total_sec = elapsed_prev + (time.monotonic() - t0)
    if not args.no_export:
        export_ck_tq2(net, tok_path, args.out / "ck_tq2")
        print("Saved HF checkpoint ck_tq2", flush=True)
    if resume_file.is_file():
        shutil.rmtree(resume_file.parent, ignore_errors=True)

    resumen = meta | {
        "final": rec,
        "horas_gpu": round(total_sec / 3600.0, 4),
        "tokens_por_s": round((rows * SEQ_LEN) / max(1e-6, total_sec), 1),
        "vram_max_gb": round((torch.cuda.max_memory_allocated() / 1e9) if device.startswith("cuda") else 0.0, 2),
    }
    (args.out / "resumen.json").write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    print("RESUMEN_QAT_TQ2:", json.dumps(resumen), flush=True)
    return resumen


if __name__ == "__main__":
    run_qat(build_parser().parse_args())
