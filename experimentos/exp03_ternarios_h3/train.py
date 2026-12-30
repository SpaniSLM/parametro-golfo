#!/usr/bin/env python3
"""Entrenador H3 (Modelos Ternarios 1.58-bit: STE, Histéresis tardía, Branch-and-Fix y RINS+ICD).

Respeta todas las reglas fijas de Parámetro golfo (dataset, orden, tokenizador, checkpoints y presupuesto).
Soporta ramificación limpia desde un checkpoint de pre-cooldown (--desde-resume) y telemetría diagnóstica completa.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model import TernaryGPT, n_params, n_ternary_params, save_hf, verify_hf_ternary
from rins_icd import polish_rins_icd
from ternary import TernaryDiagnostics, hysteresis_delta, parse_fix_rounds

ROOT = SCRIPT_DIR.parent.parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {
    "minigolfo": {"tokens": 500_000_000, "ficheros": 1},
    "golfo": {"tokens": 2_000_000_000, "ficheros": 4},
}
MODEL = {"layers": 12, "width": 768, "heads": 12, "mlp": 3072}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 128, 101
BETAS, CLIP, WARMUP = (0.9, 0.95), 1.0, 0.02
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(stage: str) -> np.ndarray:
    """Bloques de 1.001 tokens en el orden exacto de entrenamiento."""
    parts = []
    for i in range(STAGES[stage]["ficheros"]):
        path = hf_hub_download(
            DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION
        )
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def lr_and_wd_at(
    step: int,
    total: int,
    lr: float,
    schedule: str,
    floor: float,
    cooldown_frac: float,
    wd: float,
    cooldown_wd: float,
) -> tuple[float, float]:
    warm = max(int(total * WARMUP), 1)
    if step < warm:
        return lr * (step + 1) / warm, wd

    if schedule == "cosine":
        t = (step - warm) / max(total - warm - 1, 1)
        cur_lr = lr * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0))))
        return cur_lr, wd

    if schedule == "wsd":
        cool_start = round(total * (1.0 - cooldown_frac))
        if step < cool_start:
            return lr, wd
        # Decaimiento 1-sqrt (o coseno suave hasta floor=0.05) con wd = cooldown_wd (0 por defecto)
        u = min(max((step - cool_start) / max(total - cool_start - 1, 1), 0.0), 1.0)
        cur_lr = lr * (floor + (1.0 - floor) * (1.0 - math.sqrt(u)))
        return cur_lr, cooldown_wd

    raise ValueError(f"Calendario desconocido: {schedule}")


def build_optimizer(net: TernaryGPT, lr: float, wd: float) -> torch.optim.AdamW:
    decay = [p for p in net.parameters() if p.dim() >= 2]
    rest = [p for p in net.parameters() if p.dim() < 2]
    use_fused = torch.cuda.is_available()
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": rest, "weight_decay": 0.0}],
        lr=lr,
        betas=BETAS,
        fused=use_fused,
    )


def auto_microbatch(requested: int, world: int) -> int:
    if requested > 0:
        return requested
    if not torch.cuda.is_available():
        return 4
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (2**30)
    per_rank = BATCH // world
    if vram_gb >= 70:
        cand = 64
    elif vram_gb >= 35:
        cand = 32
    else:
        cand = 16
    while cand > 1 and (per_rank % cand != 0):
        cand //= 2
    return min(cand, per_rank)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--variante", default="a0-ste", help="identificador del experimento")
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--salida", type=Path, help="carpeta de salida alternativa")
    ap.add_argument("--microbatch", type=int, default=0, help="0 = auto según VRAM")
    ap.add_argument("--pasos", type=int, help="prueba corta con este número de pasos")
    ap.add_argument("--no-compile", action="store_true")

    # Hiperparámetros de optimizador y calendario
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine")
    ap.add_argument("--floor", type=float, default=0.1)
    ap.add_argument("--cooldown-frac", type=float, default=0.25)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--cooldown-wd", type=float, default=0.0)

    # Cuantización ternaria e hipótesis H3
    ap.add_argument("--no-split-qkv-alpha", action="store_true")
    ap.add_argument("--hyst-start", type=float, default=0.75)
    ap.add_argument("--hyst-ramp", type=float, default=0.05)
    ap.add_argument("--hyst-delta", type=float, default=0.0)
    ap.add_argument("--fix-rounds", type=str, default="", help="ej: 0.80:0.40,0.85:0.65,0.90:0.80,0.95:0.90")
    ap.add_argument("--fix-lambda", type=float, default=10.0)

    # Ramificación y RINS+ICD integrado opcional
    ap.add_argument("--desde-resume", type=Path, help="ramifica desde un resume_075.pt compartido")
    ap.add_argument("--save-branch-at", type=float, default=0.0, help="ej: 0.75 guarda resume_075.pt inmutable")
    ap.add_argument("--rins-icd", action="store_true", help="ejecuta pulido RINS+ICD al final antes de ck_100")
    ap.add_argument("--rins-free-frac", type=float, default=0.10)
    ap.add_argument("--rins-hamming-cap", type=float, default=0.20)
    ap.add_argument("--rins-sweeps", type=int, default=3)
    ap.add_argument("--rins-refit-alpha", action="store_true")

    args = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.variante):
        ap.error("--variante inválido")
    if args.pasos is not None and args.pasos < 1:
        ap.error("--pasos debe ser positivo")
    if args.salida is None:
        name = f"{args.variante}-s{args.semilla}"
        if args.pasos is not None:
            name += f"-p{args.pasos}"
        args.salida = ROOT / "resultados" / "exp03_ternarios_h3" / args.etapa / name
    return args


def run_config(args, world: int, microbatch: int) -> dict:
    src_hash = hashlib.sha256(
        (
            (SCRIPT_DIR / "ternary.py").read_text(encoding="utf-8")
            + (SCRIPT_DIR / "model.py").read_text(encoding="utf-8")
        ).encode("utf-8")
    ).hexdigest()
    return {
        "etapa": args.etapa,
        "variante": args.variante,
        "semilla": args.semilla,
        "pasos": args.pasos,
        "dataset": DATASET,
        "revision": REVISION,
        "modelo": MODEL.copy(),
        "codigo_sha256": src_hash,
        "vocab": VOCAB,
        "contexto": CTX,
        "lote": BATCH,
        "microbatch": microbatch,
        "gpus": world,
        "compile": not args.no_compile,
        "lr": args.lr,
        "schedule": args.schedule,
        "floor": args.floor,
        "cooldown_frac": args.cooldown_frac,
        "wd": args.wd,
        "cooldown_wd": args.cooldown_wd,
        "split_qkv_alpha": not args.no_split_qkv_alpha,
        "hyst_start": args.hyst_start,
        "hyst_ramp": args.hyst_ramp,
        "hyst_delta": args.hyst_delta,
        "fix_rounds": args.fix_rounds,
        "fix_lambda": args.fix_lambda,
        "desde_resume": str(args.desde_resume) if args.desde_resume else None,
        "rins_icd": args.rins_icd,
    }


def main(argv=None):
    args = parse_args(argv)
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    out: Path = args.salida
    total = args.pasos or STAGES[args.etapa]["tokens"] // (BATCH * CTX)
    microbatch = auto_microbatch(args.microbatch, world)
    config = run_config(args, world, microbatch)

    fix_rounds = parse_fix_rounds(args.fix_rounds)
    fix_step_targets = [(round(total * p), rho) for p, rho in fix_rounds]
    branch_save_step = round(total * args.save_branch_at) if args.save_branch_at > 0 else -1

    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    main_rank = local == 0

    rows = load_rows(args.etapa)
    assert len(rows) >= total * BATCH

    torch.manual_seed(args.semilla)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    net = TernaryGPT(
        VOCAB,
        context=CTX,
        split_qkv_alpha=not args.no_split_qkv_alpha,
        **MODEL,
    ).to(device)
    opt = build_optimizer(net, lr=args.lr, wd=args.wd)

    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
    resume = out / "resume.pt"

    start, elapsed = 0, 0.0
    applied_rounds: set[int] = set()
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state.get("total") != total or state.get("config", {}).get("variante") != args.variante:
            raise ValueError(f"{resume} incompatible con esta ejecución.")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        net.refresh_frozen_caches()
        start, elapsed = int(state["step"]), float(state["elapsed"])
        applied_rounds = set(state.get("applied_rounds", []))
        del state
    elif args.desde_resume is not None:
        state = torch.load(args.desde_resume, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        net.refresh_frozen_caches()
        start = int(state["step"])
        elapsed = 0.0  # contabiliza el tiempo propio de la rama
        applied_rounds = set(state.get("applied_rounds", []))
        if main_rank:
            print(f"[ramificación] Cargado {args.desde_resume} en paso {start}/{total}", flush=True)
        del state

    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else None
    forward = ddp or net
    if not args.no_compile and device.type == "cuda":
        forward = torch.compile(forward)

    diag = TernaryDiagnostics(net.ternary_modules())
    cuts = {round(total * f): round(f * 100) for f in CHECKPOINTS}
    log = open(out / "log.jsonl" if main_rank else os.devnull, "a", encoding="utf-8")
    diag_log = open(out / "diagnosticos.jsonl" if main_rank else os.devnull, "a", encoding="utf-8")

    t0 = mark = time.time()
    window = torch.zeros((), device=device)
    steps_in_window = 0

    for step in range(start, total):
        progress = step / max(total, 1)
        cur_lr, cur_wd = lr_and_wd_at(
            step, total, args.lr, args.schedule, args.floor, args.cooldown_frac, args.wd, args.cooldown_wd
        )
        cur_delta = hysteresis_delta(progress, start=args.hyst_start, ramp=args.hyst_ramp, delta_max=args.hyst_delta)

        # Disparar rondas de Branch-and-Fix si corresponde en este paso
        for r_idx, (r_step, target_rho) in enumerate(fix_step_targets):
            if step >= r_step and r_idx not in applied_rounds:
                n_new = net.apply_fixing_round(target_rho=target_rho, lambda_f=args.fix_lambda, optimizer=opt)
                applied_rounds.add(r_idx)
                if main_rank:
                    print(
                        f"[branch-and-fix] paso={step} ronda={r_idx+1} target_rho={target_rho:.2f} nuevos_fijados={n_new:,}",
                        flush=True,
                    )

        opt.param_groups[0]["lr"] = cur_lr
        opt.param_groups[0]["weight_decay"] = cur_wd
        opt.param_groups[1]["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        batch = torch.from_numpy(rows[step * BATCH : (step + 1) * BATCH].astype(np.int64))
        chunks = batch[local::world].split(microbatch)
        for i, chunk in enumerate(chunks):
            chunk = chunk.to(device, non_blocking=(device.type == "cuda"))
            sync = ddp.no_sync() if ddp is not None and i < len(chunks) - 1 else contextlib.nullcontext()
            with sync:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = forward(chunk[:, :-1])
                    loss = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten())
                (loss * len(chunk) / len(batch) * world).backward()
            window += loss.detach() * len(chunk) / len(batch)

        net.mask_frozen_grads()
        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        opt.step()
        net.restore_frozen_weights()

        # Actualizar códigos ternarios Q^{(t)} y telemetría de flips / chattering
        done = step + 1
        next_delta = hysteresis_delta(
            done / max(total, 1), start=args.hyst_start, ramp=args.hyst_ramp, delta_max=args.hyst_delta
        )
        net.sync_ternary(delta=next_delta, diagnostics=diag)
        steps_in_window += 1

        if done % 25 == 0 or done == total:
            mean = window.clone()
            if world > 1:
                dist.all_reduce(mean)
            mean_val = mean.item() / steps_in_window
            if not math.isfinite(mean_val):
                raise RuntimeError(f"pérdida no finita en el paso {done}")
            tps = steps_in_window * BATCH * CTX / max(time.time() - mark, 1e-6)
            line = {
                "paso": done,
                "tokens": done * BATCH * CTX,
                "perdida": round(mean_val, 4),
                "lr": round(cur_lr, 8),
                "wd": round(cur_wd, 4),
                "delta": round(cur_delta, 5),
                "tokens_por_s": round(tps),
            }
            if main_rank:
                d_summary = diag.summarize_window(step=done, tokens=done * BATCH * CTX, delta=next_delta)
                print(json.dumps(line), file=log, flush=True)
                print(json.dumps(d_summary), file=diag_log, flush=True)
                print(
                    f"paso={done:4d}/{total} loss={mean_val:.4f} lr={cur_lr:.2e} wd={cur_wd:.2f} "
                    f"flip={d_summary['r_flip']*100:.3f}% chat={d_summary['r_chat']*100:.3f}% "
                    f"p0={d_summary['p_0']*100:.1f}% fix={d_summary['rho_fix']*100:.1f}% tps={round(tps):,}",
                    flush=True,
                )
            else:
                diag.reset_window()
            window = torch.zeros((), device=device)
            steps_in_window = 0
            mark = time.time()

        # Guardar punto de ramificación inmutable si se solicitó (p. ej. resume_075.pt)
        if done == branch_save_step and main_rank:
            bpath = out / f"resume_{round(args.save_branch_at * 100):03d}.pt"
            tmp = bpath.with_suffix(".tmp.pt")
            torch.save(
                {
                    "config": config,
                    "model": net.state_dict(),
                    "opt": opt.state_dict(),
                    "step": done,
                    "total": total,
                    "elapsed": elapsed + time.time() - t0,
                    "applied_rounds": sorted(applied_rounds),
                },
                tmp,
            )
            tmp.replace(bpath)
            print(f"[branch-point] Guardado {bpath}", flush=True)

        if done in cuts and main_rank:
            # Si estamos en ck_100 y se pidió RINS+ICD integrado, guardar resume pre-RINS y pulir
            tmp = resume.with_name("resume.tmp.pt")
            torch.save(
                {
                    "config": config,
                    "model": net.state_dict(),
                    "opt": opt.state_dict(),
                    "step": done,
                    "total": total,
                    "elapsed": elapsed + time.time() - t0,
                    "applied_rounds": sorted(applied_rounds),
                },
                tmp,
            )
            tmp.replace(resume)

            if done == total and args.rins_icd:
                cal_slice = rows[500_000 - 128 : 500_000] if len(rows) >= 500_000 else rows[-128:]
                rins_summary = polish_rins_icd(
                    net,
                    cal_opt_rows=cal_slice[:96],
                    cal_val_rows=cal_slice[96:],
                    free_frac=args.rins_free_frac,
                    lambda_f=args.fix_lambda,
                    hamming_cap=args.rins_hamming_cap,
                    sweeps=args.rins_sweeps,
                    batch_size=min(microbatch, 16),
                    refit_alpha=args.rins_refit_alpha,
                )
                (out / "rins_summary.json").write_text(json.dumps(rins_summary, indent=2) + "\n", encoding="utf-8")
                print(
                    f"[rins+icd] ce_val: {rins_summary['ce_val_inicial']:.5f} -> {rins_summary['ce_val_final']:.5f} "
                    f"(aceptados {rins_summary['bloques_aceptados']}/12, flips={rins_summary['flips_totales']:,})",
                    flush=True,
                )

            ck_dir = out / f"ck_{cuts[done]:03d}"
            save_hf(net, ck_dir)
            if done == total:
                verif = verify_hf_ternary(ck_dir, split_qkv_alpha=not args.no_split_qkv_alpha)
                print(f"[verif-ternaria] {verif}", flush=True)
            print("checkpoint", done * BATCH * CTX, flush=True)

    log.close()
    diag_log.close()

    if main_rank:
        seconds = elapsed + time.time() - t0
        tokens = total * BATCH * CTX
        trained_tokens = (total - start) * BATCH * CTX
        params = n_params(net)
        summary = {
            "etapa": args.etapa,
            "variante": args.variante,
            "parcial": args.pasos is not None,
            "semilla": args.semilla,
            "parametros": params,
            "parametros_ternarios": n_ternary_params(net),
            "tokens": tokens,
            "tokens_entrenados_rama": trained_tokens,
            "paso_inicio": start,
            "paso_fin": total,
            "flops_6nd": 6 * params * tokens,
            "gpus": world,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "segundos": round(seconds),
            "horas_gpu": round(seconds * world / 3600, 3),
            "tokens_por_s": round(trained_tokens / max(seconds, 1e-6)),
            "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0,
            "dataset": DATASET,
            "revision": REVISION,
            "torch": torch.__version__,
            "config": config,
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2), flush=True)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
