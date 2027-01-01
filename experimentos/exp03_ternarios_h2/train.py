#!/usr/bin/env python3
"""Entrenador H2 (Modelos Ternarios 1.58-bit: ProxQuant, ADMM Dual y ADMM + Curvatura Babai/ICD).

Respeta estrictamente las reglas fijas de Parámetro golfo (dataset, orden, tokenizador, checkpoints y
presupuesto de FLOPs) y exporta siempre pesos ternarios reales (<= 3 valores únicos por proyección
Q, K, V, O, Up, Down) en GPTNeoXForCausalLM nativo sin trust_remote_code.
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
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import GPTNeoXForCausalLM

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model import TernaryH2GPT, n_params, n_ternary_params, save_hf, verify_hf_ternary
from optimizers import HybridOptimizer, build_optimizer as build_h1_optimizer
from schedules import lr_multiplier, momentum_at, wd_multiplier_at
from ternary_h2 import H2Diagnostics, homotopy_schedule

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
        u = min(max((step - cool_start) / max(total - cool_start - 1, 1), 0.0), 1.0)
        cur_lr = lr * (floor + (1.0 - floor) * (1.0 - math.sqrt(u)))
        return cur_lr, cooldown_wd

    raise ValueError(f"Calendario desconocido: {schedule}")


def build_optimizer(net: TernaryH2GPT, lr: float, wd: float) -> torch.optim.AdamW:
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


@torch.no_grad()
def eval_snapping_gap(
    net: TernaryH2GPT,
    rows: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict:
    """Mide CE continuo L(W) vs CE discreto L(Z) sobre un pequeño bloque de entrenamiento."""
    use_cuda = device.type == "cuda"
    was_training = net.training
    prev_flags = [bool(m.discrete_fwd_flag.item() > 0.5) for _, m in net.ternary_modules()]
    net.eval()

    def _run_ce(discrete: bool) -> float:
        net.set_discrete_forward(discrete)
        tot_loss, tot_tok = 0.0, 0
        for s in range(0, len(rows), batch_size):
            ch = torch.from_numpy(rows[s : s + batch_size].astype(np.int64)).to(device, non_blocking=use_cuda)
            x, y = ch[:, :-1], ch[:, 1:]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                logits = net(x)
                loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="sum")
            tot_loss += float(loss.item())
            tot_tok += y.numel()
        return tot_loss / max(tot_tok, 1)

    try:
        ce_w = _run_ce(False)
        ce_z = _run_ce(True)
    finally:
        for (_, m), fl in zip(net.ternary_modules(), prev_flags):
            m.set_discrete_forward(fl)
        if was_training:
            net.train()

    return {
        "ce_continuo": round(ce_w, 5),
        "ce_discreto": round(ce_z, 5),
        "snapping_gap": round(ce_z - ce_w, 5),
    }


def run_verify_hf_self_test() -> dict:
    """Autocomprobación rápida en CPU: entrena pasos sintéticos en L1/L2/L3, exporta HF y valida paridad exacta."""
    torch.manual_seed(42)
    net = TernaryH2GPT(
        vocab=256, layers=2, width=64, heads=4, mlp=256, context=32,
        split_qkv_alpha=True, use_dual=True, use_discrete_forward=False, projector="altmin",
    )
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    x = torch.randint(0, 256, (4, 32))
    y = torch.randint(0, 256, (4, 32))

    # 1 paso ProxQuant + 1 paso ADMM + 1 paso ADMM+Curvatura (Babai+ICD)
    opt.zero_grad(set_to_none=True)
    F.cross_entropy(net(x).flatten(0, 1), y.flatten()).backward()
    opt.step()
    net.apply_proxquant(tau=0.05, projector="altmin")

    opt.zero_grad(set_to_none=True)
    F.cross_entropy(net(x).flatten(0, 1), y.flatten()).backward()
    opt.step()
    net.apply_admm_anchor(gamma=0.02)
    curv_infos = net.sync_curvature_from_tokens(x, mu=1.0, hessian_ema=0.0, block_size=16, icd_sweeps=1)
    net.update_dual(beta_u=0.5, rho_ratio=1.0)

    # Exportar y comprobar equivalencia exacta de logits y <= 3 valores únicos por proyección
    net.set_discrete_forward(True)
    net.eval()
    with torch.no_grad():
        logits_local = net(x)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "hf_ck"
        save_hf(net, out_dir)
        verif = verify_hf_ternary(out_dir, split_qkv_alpha=True)
        hf = GPTNeoXForCausalLM.from_pretrained(out_dir)
        hf.eval()
        with torch.no_grad():
            logits_hf = hf(x).logits
        max_diff = float((logits_local - logits_hf).abs().max().item())
        assert max_diff < 1e-4, f"Desajuste de logits local vs HF: {max_diff}"

    report = {
        "ok": True,
        "max_logit_diff": round(max_diff, 8),
        "verificacion_ternaria": verif,
        "curv_proyecciones": len(curv_infos),
        "curv_accept_rate": round(sum(1 for c in curv_infos if c["accepted"]) / max(len(curv_infos), 1), 4),
    }
    print(json.dumps(report, indent=2), flush=True)
    return report


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--verificar-hf", action="store_true", help="Ejecuta autocomprobación HF en CPU y sale")
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--variante", default="h2-exp", help="identificador del experimento")
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--salida", type=Path, help="carpeta de salida alternativa")
    ap.add_argument("--microbatch", type=int, default=0, help="0 = auto según VRAM")
    ap.add_argument("--pasos", type=int, help="prueba corta con este número de pasos")
    ap.add_argument("--no-compile", action="store_true")

    # Optimizador y calendario (soporta AdamW baseline, NorMuon++ y SOAP de H1)
    ap.add_argument("--opt", choices=["adamw", "normuon_plus", "soap"], default="adamw")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lr-2d", type=float, default=None, help="sobrescribe lr_2d del preset (p. ej. 2e-2 en normuon_plus)")
    ap.add_argument("--wd-2d", type=float, default=None, help="sobrescribe wd_2d del preset (p. ej. 0.01 en normuon_plus)")
    ap.add_argument("--schedule", choices=["cosine", "wsd", "wsd_1sqrt"], default="wsd")
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--cooldown-frac", type=float, default=0.25)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--cooldown-wd", type=float, default=0.0)
    ap.add_argument("--no-split-qkv-alpha", action="store_true")

    # Método H2
    ap.add_argument("--metodo", choices=["ste", "proxquant", "admm", "admm_curv"], default="admm")
    ap.add_argument("--projector", choices=["absmean", "altmin"], default="altmin")
    ap.add_argument("--altmin-iters", type=int, default=3)

    # Nivel 1: ProxQuant
    ap.add_argument("--prox-start", type=float, default=0.10)
    ap.add_argument("--prox-lock", type=float, default=0.75)
    ap.add_argument("--tau-max", type=float, default=0.08)
    ap.add_argument("--tau-cool", type=float, default=0.01)
    ap.add_argument("--prox-kind", choices=["linear", "cosine", "quad"], default="cosine")

    # Nivel 2: ADMM
    ap.add_argument("--admm-fwd", choices=["smooth_to_discrete", "ste"], default="smooth_to_discrete")
    ap.add_argument("--admm-start", type=float, default=0.10)
    ap.add_argument("--admm-lock", type=float, default=0.75)
    ap.add_argument("--rho-min", type=float, default=1.0)
    ap.add_argument("--rho-max", type=float, default=40.0)
    ap.add_argument("--rho-cool", type=float, default=15.0, help="ρ durante cooldown discreto")
    ap.add_argument("--rho-kind", choices=["linear", "cosine", "quad", "exp"], default="quad")
    ap.add_argument("--beta-u", type=float, default=0.5)
    ap.add_argument("--u-clip", type=float, default=1.5)
    ap.add_argument("--z-every", type=int, default=5, help="frecuencia de actualización (Z, U) en fase continua")
    ap.add_argument("--wd-admm", type=float, default=-1.0, help=">=0 sobrescribe wd en matrices durante ADMM")

    # Nivel 3: Curvatura Babai / ICD
    ap.add_argument("--curv-every", type=int, default=50, help="proyección por curvatura cada K pasos")
    ap.add_argument("--curv-start", type=float, default=0.10)
    ap.add_argument("--curv-mu", type=float, default=0.5)
    ap.add_argument("--hessian-ema", type=float, default=0.7)
    ap.add_argument("--curv-max-tokens", type=int, default=4096)
    ap.add_argument("--curv-block-size", type=int, default=128)
    ap.add_argument("--icd-sweeps", type=int, default=0)
    ap.add_argument("--no-act-order", action="store_true")
    ap.add_argument("--curv-pull", type=float, default=0.15, help="en modo STE, tracción hacia Z_curv para retener flips")
    ap.add_argument("--babai-on-lock", action="store_true", help="proyecta con Babai+ICD justo al entrar en cierre discreto")
    ap.add_argument("--curv-end", type=float, default=0.95, help="detiene proyecciones periódicas antes del cierre final")
    ap.add_argument("--final-curv-polish", action="store_true", help="aplica proyección de curvatura al cerrar ck_100 si mejora CE")

    # Ramificación
    ap.add_argument("--desde-resume", type=Path)
    ap.add_argument("--save-branch-at", type=float, default=0.0)

    args = ap.parse_args(argv)
    if args.verificar_hf:
        return args
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.variante):
        ap.error("--variante inválido")
    if args.pasos is not None and args.pasos < 1:
        ap.error("--pasos debe ser positivo")
    if args.salida is None:
        name = f"{args.variante}-s{args.semilla}"
        if args.pasos is not None:
            name += f"-p{args.pasos}"
        args.salida = ROOT / "resultados" / "exp03_ternarios_h2" / args.etapa / name
    return args


def run_config(args, world: int, microbatch: int) -> dict:
    src_hash = hashlib.sha256(
        (
            (SCRIPT_DIR / "projections.py").read_text(encoding="utf-8")
            + (SCRIPT_DIR / "ternary_h2.py").read_text(encoding="utf-8")
            + (SCRIPT_DIR / "model.py").read_text(encoding="utf-8")
        ).encode("utf-8")
    ).hexdigest()
    return {
        "etapa": args.etapa,
        "variante": args.variante,
        "opt": args.opt,
        "lr_2d": args.lr_2d,
        "wd_2d": args.wd_2d,
        "metodo": args.metodo,
        "projector": args.projector,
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
        "prox_start": args.prox_start,
        "prox_lock": args.prox_lock,
        "tau_max": args.tau_max,
        "tau_cool": args.tau_cool,
        "admm_fwd": args.admm_fwd,
        "admm_start": args.admm_start,
        "admm_lock": args.admm_lock,
        "rho_min": args.rho_min,
        "rho_max": args.rho_max,
        "rho_cool": args.rho_cool,
        "rho_kind": args.rho_kind,
        "beta_u": args.beta_u,
        "z_every": args.z_every,
        "curv_every": args.curv_every,
        "curv_start": args.curv_start,
        "curv_mu": args.curv_mu,
        "hessian_ema": args.hessian_ema,
        "icd_sweeps": args.icd_sweeps,
        "curv_pull": args.curv_pull,
        "final_curv_polish": args.final_curv_polish,
        "desde_resume": str(args.desde_resume) if args.desde_resume else None,
    }


def main(argv=None):
    args = parse_args(argv)
    if args.verificar_hf:
        run_verify_hf_self_test()
        return

    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    out: Path = args.salida
    total = args.pasos or STAGES[args.etapa]["tokens"] // (BATCH * CTX)
    microbatch = auto_microbatch(args.microbatch, world)
    config = run_config(args, world, microbatch)

    branch_save_step = round(total * args.save_branch_at) if args.save_branch_at > 0 else -1
    use_dual = args.metodo in ("admm", "admm_curv")
    init_discrete = (args.metodo == "ste") or (use_dual and args.admm_fwd == "ste")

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

    net = TernaryH2GPT(
        VOCAB,
        context=CTX,
        split_qkv_alpha=not args.no_split_qkv_alpha,
        use_dual=use_dual,
        use_discrete_forward=init_discrete,
        projector=args.projector,
        **MODEL,
    ).to(device)
    use_hybrid = args.opt != "adamw"
    if use_hybrid:
        opt, opt_cfg = build_h1_optimizer(
            net, args.opt, lr_2d=args.lr_2d, wd_2d=args.wd_2d
        )
        base_lr_2d = float(opt_cfg["lr_2d"])
    else:
        opt = build_optimizer(net, lr=args.lr, wd=args.wd)
        opt_cfg = {"lr_2d": args.lr, "wd_2d": args.wd}
        base_lr_2d = float(args.lr)

    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
    resume = out / "resume.pt"

    start, elapsed = 0, 0.0
    prev_rho = 0.0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state.get("total") != total or state.get("config", {}).get("variante") != args.variante:
            raise ValueError(f"{resume} incompatible con esta ejecución.")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start, elapsed = int(state["step"]), float(state["elapsed"])
        prev_rho = float(state.get("prev_rho", 0.0))
        del state
    elif args.desde_resume is not None:
        state = torch.load(args.desde_resume, map_location="cpu", weights_only=True)
        missing, unexpected = net.load_state_dict(state["model"], strict=False)
        assert not unexpected, f"Claves inesperadas al ramificar: {unexpected}"
        # Si ramificamos desde un modelo sin u_dual hacia ADMM/curvatura, u_dual queda en 0 limpio
        opt.load_state_dict(state["opt"])
        start = int(state["step"])
        elapsed = 0.0
        prev_rho = float(state.get("prev_rho", 0.0))
        if main_rank:
            print(f"[ramificación] Cargado {args.desde_resume} en paso {start}/{total} (missing={missing})", flush=True)
        del state

    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else None
    forward = ddp or net
    if not args.no_compile and device.type == "cuda":
        forward = torch.compile(forward)

    diag = H2Diagnostics(net.ternary_modules())
    cuts = {round(total * f): round(f * 100) for f in CHECKPOINTS}
    log = open(out / "log.jsonl" if main_rank else os.devnull, "a", encoding="utf-8")
    diag_log = open(out / "diagnosticos.jsonl" if main_rank else os.devnull, "a", encoding="utf-8")

    t0 = mark = time.time()
    window = torch.zeros((), device=device)
    steps_in_window = 0
    curv_time_total = 0.0
    curv_calls_total = 0
    locked_reported = False

    # Bloque fijo de 16 secuencias del propio corpus de entrenamiento para medir snapping gap
    gap_rows = rows[max(0, total * BATCH - 16) : total * BATCH]

    for step in range(start, total):
        progress = step / max(total, 1)
        if use_hybrid:
            sched_name = "wsd_1sqrt" if args.schedule == "wsd" else args.schedule
            mult = lr_multiplier(
                step, total, schedule=sched_name, warmup_frac=WARMUP, floor=args.floor, decay_frac=args.cooldown_frac
            )
            wd_mult = wd_multiplier_at(
                step, total, schedule=sched_name, warmup_frac=WARMUP, decay_frac=args.cooldown_frac,
                zero_in_cooldown=(args.cooldown_wd <= 0.0),
            )
            opt.set_lr_multiplier(mult)
            opt.set_wd_multiplier(wd_mult, only_2d=True)
            if args.opt == "normuon_plus":
                opt.set_momentum_2d(momentum_at(step, total, beta_start=0.85, beta_peak=0.95, warmup_steps=250))
            cur_lr = base_lr_2d * mult
            cur_wd = float(opt_cfg["wd_2d"]) * wd_mult
        else:
            cur_lr, cur_wd = lr_and_wd_at(
                step, total, args.lr, args.schedule if args.schedule != "wsd_1sqrt" else "wsd",
                args.floor, args.cooldown_frac, args.wd, args.cooldown_wd
            )

        # Modo forward continuo vs discreto según fase (sin recompilar torch.compile)
        if args.metodo == "ste":
            discrete_fwd = True
        elif args.metodo == "proxquant":
            discrete_fwd = progress >= args.prox_lock
        else:
            discrete_fwd = (args.admm_fwd == "ste") or (progress >= args.admm_lock)

        if discrete_fwd and not init_discrete and not locked_reported:
            # Al entrar en cierre discreto Z, vaciar u_dual si rho_cool == 0 para evitar ruido residual en cooldown
            if use_dual and args.rho_cool <= 0.0:
                with torch.no_grad():
                    for _, m in net.ternary_modules():
                        if m.u_dual is not None:
                            m.u_dual.zero_()
            if args.babai_on_lock:
                tc0 = time.time()
                cal_lock = torch.from_numpy(rows[max(0, step * BATCH - 32) : max(32, step * BATCH), :-1].astype(np.int64))
                net.sync_curvature_from_tokens(
                    cal_lock,
                    mu=args.curv_mu,
                    hessian_ema=args.hessian_ema,
                    max_tokens=args.curv_max_tokens,
                    block_size=args.curv_block_size,
                    icd_sweeps=max(args.icd_sweeps, 1),
                    act_order=not args.no_act_order,
                    diagnostics=diag,
                )
                if args.curv_pull > 0.0:
                    with torch.no_grad():
                        for _, m in net.ternary_modules():
                            zc = m.quantized_weight(m.weight.dtype)
                            m.weight.data.mul_(1.0 - args.curv_pull).add_(zc, alpha=args.curv_pull)
                curv_time_total += time.time() - tc0
                curv_calls_total += 1
                if main_rank:
                    print(f"[babai-on-lock] paso={step}/{total} curvatura aplicada en {time.time() - tc0:.1f}s (pull={args.curv_pull})", flush=True)
            elif use_dual and args.rho_cool <= 0.0:
                net.sync_euclidean(projector=args.projector, altmin_iters=args.altmin_iters, use_dual_shift=False)
            if main_rank:
                print(f"[cierre-discreto] paso={step}/{total} ({progress*100:.1f}%) activando forward discreto Z", flush=True)
            locked_reported = True
        net.set_discrete_forward(discrete_fwd)

        # Calendario de τ_t (ProxQuant) o ρ_t (ADMM)
        cur_tau = 0.0
        cur_rho = 0.0
        if args.metodo == "proxquant":
            if progress < args.prox_lock:
                cur_tau = homotopy_schedule(progress, args.prox_start, args.prox_lock, 0.0, args.tau_max, args.prox_kind)
            else:
                cur_tau = args.tau_cool
        elif use_dual:
            if args.admm_fwd == "ste":
                cur_rho = homotopy_schedule(progress, args.admm_start, 1.0, args.rho_min, args.rho_max, args.rho_kind)
            elif progress < args.admm_lock:
                cur_rho = homotopy_schedule(progress, args.admm_start, args.admm_lock, args.rho_min, args.rho_max, args.rho_kind)
            else:
                cur_rho = args.rho_cool

        # Si el usuario fijó wd_admm >= 0 en fase ADMM activa, aplicarlo en matrices
        eff_wd = cur_wd
        if not use_hybrid:
            if use_dual and cur_rho > 0.0 and args.wd_admm >= 0.0 and progress < (1.0 - args.cooldown_frac):
                eff_wd = args.wd_admm
            opt.param_groups[0]["lr"] = cur_lr
            opt.param_groups[0]["weight_decay"] = eff_wd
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

        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        opt.step()

        done = step + 1
        next_progress = done / max(total, 1)

        # --- Actualización específica del algoritmo H2 fuera del grafo compilado ---
        if args.metodo == "ste":
            net.sync_euclidean(projector=args.projector, altmin_iters=args.altmin_iters, use_dual_shift=False, diagnostics=diag)

        elif args.metodo == "proxquant":
            net.apply_proxquant(tau=cur_tau, projector=args.projector, altmin_iters=args.altmin_iters, diagnostics=diag)

        elif args.metodo == "admm":
            if cur_rho > 0.0:
                net.apply_admm_anchor(gamma=cur_lr * cur_rho)

            should_update_z = discrete_fwd or (done % max(args.z_every, 1) == 0) or (done in cuts) or (done == total)
            if should_update_z:
                net.sync_euclidean(
                    projector=args.projector,
                    altmin_iters=args.altmin_iters,
                    use_dual_shift=(cur_rho > 0.0),
                    diagnostics=diag,
                )
            if cur_rho > 0.0 and (done % max(args.z_every, 1) == 0 or done == total):
                rho_ratio = min(prev_rho / cur_rho, 1.0) if (prev_rho > 0.0 and cur_rho > 0.0) else 1.0
                net.update_dual(beta_u=args.beta_u, rho_ratio=rho_ratio, u_clip_mult=args.u_clip)
                prev_rho = cur_rho

        elif args.metodo == "admm_curv":
            if cur_rho > 0.0:
                net.apply_admm_anchor(gamma=cur_lr * cur_rho)

            # En modo smooth_to_discrete, proyectar con curvatura solo durante la fase continua de consenso
            # (en cooldown discreto, el cierre WSD pule Z suavemente sin saltos bruscos no verificados).
            in_curv_window = (
                next_progress >= args.curv_start
                and next_progress < args.curv_end
                and (args.admm_fwd == "ste" or not discrete_fwd or args.curv_start >= args.admm_lock)
                and done < total
            )
            do_curv = in_curv_window and (done % max(args.curv_every, 1) == 0)
            if do_curv:
                tc0 = time.time()
                cal_inp = batch[: min(microbatch, len(batch)), :-1]
                net.sync_curvature_from_tokens(
                    cal_inp,
                    mu=args.curv_mu,
                    hessian_ema=args.hessian_ema,
                    max_tokens=args.curv_max_tokens,
                    block_size=args.curv_block_size,
                    icd_sweeps=args.icd_sweeps,
                    act_order=not args.no_act_order,
                    altmin_iters=max(args.altmin_iters - 1, 2),
                    diagnostics=diag,
                )
                if discrete_fwd and args.curv_pull > 0.0:
                    with torch.no_grad():
                        for _, m in net.ternary_modules():
                            zc = m.quantized_weight(m.weight.dtype)
                            m.weight.data.mul_(1.0 - args.curv_pull).add_(zc, alpha=args.curv_pull)
                curv_time_total += time.time() - tc0
                curv_calls_total += 1
            elif discrete_fwd or (done % max(args.z_every, 1) == 0) or (done in cuts):
                net.sync_euclidean(
                    projector=args.projector,
                    altmin_iters=args.altmin_iters,
                    use_dual_shift=(cur_rho > 0.0),
                    diagnostics=diag,
                )

            if cur_rho > 0.0 and (do_curv or done % max(args.z_every, 1) == 0 or done == total):
                rho_ratio = min(prev_rho / cur_rho, 1.0) if (prev_rho > 0.0 and cur_rho > 0.0) else 1.0
                net.update_dual(beta_u=args.beta_u, rho_ratio=rho_ratio, u_clip_mult=args.u_clip)
                prev_rho = cur_rho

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
                "wd": round(eff_wd, 4),
                "tau": round(cur_tau, 5),
                "rho": round(cur_rho, 3),
                "discrete_fwd": discrete_fwd,
                "tokens_por_s": round(tps),
            }
            if main_rank:
                ds = diag.summarize_window(step=done, tokens=done * BATCH * CTX, tau=cur_tau, rho=cur_rho, discrete_fwd=discrete_fwd)
                print(json.dumps(line), file=log, flush=True)
                print(json.dumps(ds), file=diag_log, flush=True)
                curv_str = f" curv={ds['curv_gain_pct']:+.2f}%" if ds["curv_calls"] > 0 else ""
                print(
                    f"paso={done:4d}/{total} loss={mean_val:.4f} lr={cur_lr:.2e} "
                    f"fwd={'Z' if discrete_fwd else 'W'} r_p={ds['r_primal']:.4f} "
                    f"flip={ds['r_flip']*100:.3f}% p0={ds['p_0']*100:.1f}%{curv_str} tps={round(tps):,}",
                    flush=True,
                )
            else:
                diag.reset_window()
            window = torch.zeros((), device=device)
            steps_in_window = 0
            mark = time.time()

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
                    "prev_rho": prev_rho,
                },
                tmp,
            )
            tmp.replace(bpath)
            print(f"[branch-point] Guardado {bpath}", flush=True)

        if done in cuts and main_rank:
            # Si es el cierre final y se pidió pulido de curvatura accept-if-improves
            polish_report = None
            if done == total and args.final_curv_polish:
                gap_before = eval_snapping_gap(net, gap_rows, batch_size=min(microbatch, 16), device=device)
                snap_q = {name: m.q_cur.clone() for name, m in net.ternary_modules()}
                snap_a = {name: m.alpha_cur.clone() for name, m in net.ternary_modules()}
                cal_inp = torch.from_numpy(gap_rows[:, :-1].astype(np.int64))
                net.sync_curvature_from_tokens(
                    cal_inp,
                    mu=args.curv_mu,
                    hessian_ema=args.hessian_ema,
                    max_tokens=args.curv_max_tokens,
                    block_size=args.curv_block_size,
                    icd_sweeps=max(args.icd_sweeps, 1),
                    act_order=not args.no_act_order,
                )
                gap_after = eval_snapping_gap(net, gap_rows, batch_size=min(microbatch, 16), device=device)
                accepted = gap_after["ce_discreto"] < gap_before["ce_discreto"]
                if not accepted:
                    for name, m in net.ternary_modules():
                        m.q_cur.copy_(snap_q[name])
                        m.alpha_cur.copy_(snap_a[name])
                polish_report = {
                    "accepted": accepted,
                    "ce_discreto_antes": gap_before["ce_discreto"],
                    "ce_discreto_despues": gap_after["ce_discreto"],
                }
                print(f"[final-curv-polish] {polish_report}", flush=True)

            # Guardar resume.pt solo en cortes intermedios (en done==total ahorra 1.5 GB de disco)
            if done < total:
                if resume.exists():
                    resume.unlink()
                tmp = resume.with_name("resume.tmp.pt")
                torch.save(
                    {
                        "config": config,
                        "model": net.state_dict(),
                        "opt": opt.state_dict(),
                        "step": done,
                        "total": total,
                        "elapsed": elapsed + time.time() - t0,
                        "prev_rho": prev_rho,
                    },
                    tmp,
                )
                tmp.replace(resume)

            ck_name = f"ck_{cuts[done]:03d}"
            ck_dir = out / ck_name
            gap_info = eval_snapping_gap(net, gap_rows, batch_size=min(microbatch, 16), device=device)
            save_hf(net, ck_dir)
            verif = verify_hf_ternary(ck_dir, split_qkv_alpha=not args.no_split_qkv_alpha)
            ck_stats = {
                "checkpoint": ck_name,
                "paso": done,
                "tokens": done * BATCH * CTX,
                "verificacion_ternaria": verif,
                **gap_info,
                **({"final_curv_polish": polish_report} if polish_report is not None else {}),
            }
            (ck_dir / "ternary_stats.json").write_text(json.dumps(ck_stats, indent=2) + "\n", encoding="utf-8")
            print(f"[checkpoint {ck_name}] {ck_stats}", flush=True)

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
            "metodo": args.metodo,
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
            "curv_calls_total": curv_calls_total,
            "curv_segundos_total": round(curv_time_total, 2),
            "curv_overhead_pct": round(100.0 * curv_time_total / max(seconds, 1e-6), 2),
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
