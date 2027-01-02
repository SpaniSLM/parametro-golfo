#!/usr/bin/env python3
"""Entrenador reanudable de exp04 (MoE ternario 425,6M / 71,7M activos).

Tres brazos emparejados desde cero con la misma semilla, datos y orden de Minigolfo:
  - votos: réplica exacta de david_morell (trits int8 + contador int8, umbral=8, banda=0.25)
  - ste: réplica exacta con latentes FP32 + AdamW (absmean por matriz)
  - lagrangiano: Proximal Linearized ADMM sin latentes (trits int8 + dual_q int8 + log_alpha)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model import (  # noqa: E402
    DEFAULT_CFG,
    SondaConflicto,
    StackedDirectaLagrangiano,
    balance,
    clamp_lagrangian_alphas,
    construir_emparejado,
    exportar_hf,
    finalizar_expertos,
    recuento_y_memoria,
    snapshot_trits_cpu,
    trits_stats,
)

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD = "data/train-00000-of-00004.parquet"
TOKENS_MINIGOLFO = 500_000_000
CTX = 1000
BATCH = 128
LR = 6e-4
BETAS = (0.9, 0.95)
WEIGHT_DECAY = 0.1
CLIP = 1.0
WARMUP = 0.02
FLOOR = 0.1
AUX_WEIGHT = 0.005
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(parquet_path: Path | None) -> tuple[np.ndarray, str]:
    if parquet_path is None:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(DATASET, SHARD, repo_type="dataset", revision=REVISION))
    else:
        path = Path(parquet_path)
    col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
    rows = col.flatten().to_numpy().reshape(-1, CTX + 1)
    return rows, str(path)


def lr_at(step: int, total: int) -> float:
    warm = max(int(total * WARMUP), 1)
    if step < warm:
        return LR * (step + 1) / warm
    t = (step - warm) / max(total - warm - 1, 1)
    return LR * (FLOOR + (1.0 - FLOOR) * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0))))


def build_optimizer(net: torch.nn.Module, device_type: str) -> torch.optim.Optimizer:
    decay = []
    rest = []
    for name, p in net.named_parameters():
        if p.dim() >= 2 and "log_alpha" not in name:
            decay.append(p)
        else:
            rest.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": WEIGHT_DECAY})
    if rest:
        groups.append({"params": rest, "weight_decay": 0.0})
    fused = device_type == "cuda"
    return torch.optim.AdamW(groups, lr=LR, betas=BETAS, fused=fused)


def run_config(args: argparse.Namespace) -> dict:
    return {
        "experimento": "exp04_ternarios_sin_latentes",
        "modo": args.modo,
        "semilla": args.semilla,
        "pasos": args.pasos,
        "dataset": DATASET,
        "revision": REVISION,
        "modelo": DEFAULT_CFG.copy(),
        "lote": BATCH,
        "contexto": CTX,
        "microbatch": args.microbatch,
        "lr": LR,
        "betas": list(BETAS),
        "weight_decay": WEIGHT_DECAY,
        "clip": CLIP,
        "warmup": WARMUP,
        "floor": FLOOR,
        "aux_weight": AUX_WEIGHT,
        "umbral": args.umbral,
        "banda": args.banda,
        "beta_dual": args.beta_dual,
        "eta_dual": args.eta_dual,
        "clip_u": args.clip_u,
    }


def _verificar_hf_smoke() -> None:
    from transformers import AutoModelForCausalLM
    mini = dict(d=32, capas=2, cabezas=2, h=24, compartido=24, k=2, n=4, vocab=64, contexto=16)
    net = construir_emparejado("votos", mini, semilla=101).eval()
    x = torch.tensor([[1, 5, 7, 9, 2, 11]], dtype=torch.long)
    with tempfile.TemporaryDirectory() as td:
        info = exportar_hf(net, mini, td, verificar=True)
        hf = AutoModelForCausalLM.from_pretrained(td, trust_remote_code=True, dtype=torch.bfloat16).eval()
        with torch.no_grad():
            y_ref = net(x).float()
            y_hf = hf(x).logits.float()
            diff = float((y_ref - y_hf).abs().max().item())
        print(json.dumps({"verificar_hf": info, "max_abs_diff_bf16": round(diff, 6)}, indent=2))


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modo", choices=("votos", "ste", "lagrangiano"), default="votos")
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--pasos", type=int, default=None)
    ap.add_argument("--variante", default=None)
    ap.add_argument("--salida", type=Path, default=None)
    ap.add_argument("--parquet", type=Path, default=None)
    ap.add_argument("--umbral", type=int, default=8)
    ap.add_argument("--banda", type=float, default=0.25)
    ap.add_argument("--beta-dual", type=float, default=0.98)
    ap.add_argument("--eta-dual", type=float, default=0.20)
    ap.add_argument("--clip-u", type=float, default=3.0)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--no-sonda", action="store_true")
    ap.add_argument("--solo-ck-final", action="store_true")
    ap.add_argument("--verificar-hf", action="store_true")
    args = ap.parse_args(argv)
    if args.variante is None:
        args.variante = args.modo
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.variante):
        ap.error("--variante inválida")
    if args.salida is None:
        name = f"s{args.semilla}_{args.variante}"
        if args.pasos is not None:
            name += f"_p{args.pasos}"
        args.salida = ROOT / "resultados" / "exp04_ternarios_sin_latentes" / name
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.verificar_hf:
        _verificar_hf_smoke()
        return

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Se requiere GPU CUDA con BF16"
    total = args.pasos or (TOKENS_MINIGOLFO // (BATCH * CTX))
    out = args.salida
    out.mkdir(parents=True, exist_ok=True)
    cfg = run_config(args)
    resume_path = out / "resume.pt"
    state = None
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if state.get("config") != cfg or state.get("total") != total:
            raise ValueError(f"resume.pt incompatible en {resume_path}")

    rows, parquet_src = load_rows(args.parquet)
    assert len(rows) >= total * BATCH, f"Filas insuficientes: {len(rows)} < {total * BATCH}"
    head_hash = hashlib.sha256(rows[: min(len(rows), 1024)].tobytes()).hexdigest()

    torch.set_float32_matmul_precision("high")
    net = construir_emparejado(args.modo, DEFAULT_CFG, semilla=args.semilla).cuda().train()
    opt = build_optimizer(net, "cuda")

    start = 0
    elapsed = 0.0
    if state is not None:
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start = int(state["step"])
        elapsed = float(state["elapsed"])
        del state

    init_trits = snapshot_trits_cpu(net)
    static_mem = recuento_y_memoria(net, DEFAULT_CFG, opt)
    (out / "config.json").write_text(json.dumps({**cfg, "parquet_src": parquet_src, "head_sha256": head_hash, "memoria_inicial": static_mem}, indent=2) + "\n")

    sonda = None if args.no_sonda else SondaConflicto(net.blocks[0].moe, total_pasos=total)
    if args.solo_ck_final:
        cuts = {total: 100}
    else:
        cuts = {round(total * f): round(f * 100) for f in CHECKPOINTS}
        if args.pasos is not None and total not in cuts:
            cuts[total] = 100
    cuts_info: dict[str, dict] = {}
    if (out / "resumen.json").exists() and start > 0:
        try:
            cuts_info = json.loads((out / "resumen.json").read_text()).get("checkpoints", {})
        except Exception:
            cuts_info = {}

    log_path = out / "log.jsonl"
    log_f = open(log_path, "a", encoding="utf-8")

    # Pérdida inicial sobre el primer microbatch en eval (para confirmar emparejamiento)
    nats_inicio = None
    if start == 0:
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            sample = torch.from_numpy(rows[: args.microbatch].astype(np.int64)).cuda()
            y0 = net(sample[:, :-1])
            nats_inicio = float(F.cross_entropy(y0.float().flatten(0, 1), sample[:, 1:].flatten()).item())
        net.train()
        print(json.dumps({"modo": args.modo, "nats_inicio_m0": round(nats_inicio, 6), "estado_estatico_gib": round(static_mem["estado_estatico_gib"], 4)}), flush=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = mark = time.time()
    window_loss = torch.zeros((), device="cuda")
    window_aux = torch.zeros((), device="cuda")
    steps_in_window = 0
    flips_in_window = 0
    flips_total = 0

    for step in range(start, total):
        if sonda is not None:
            sonda.paso = step + 1
        cur_lr = lr_at(step, total)
        lr_scale = cur_lr / LR
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        batch = torch.from_numpy(rows[step * BATCH : (step + 1) * BATCH].astype(np.int64))
        carga_step = torch.zeros(DEFAULT_CFG["n"], device="cuda", dtype=torch.long)

        for chunk in batch.split(args.microbatch):
            chunk = chunk.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(chunk[:, :-1])
                ce = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten())
                aux = balance(net)
                loss = (ce + AUX_WEIGHT * aux) * (len(chunk) / BATCH)
            loss.backward()
            window_loss += ce.detach() * (len(chunk) / BATCH)
            window_aux += aux.detach() * (len(chunk) / BATCH)
            carga_step += net.blocks[0].moe.carga

        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP, error_if_nonfinite=True)
        flips = finalizar_expertos(
            net,
            args.modo,
            umbral=args.umbral,
            banda=args.banda,
            lr_scale=lr_scale,
            beta_dual=args.beta_dual,
            eta_dual=args.eta_dual,
            clip_u=args.clip_u,
        )
        opt.step()
        if args.modo == "lagrangiano":
            clamp_lagrangian_alphas(net)

        flips_in_window += flips
        flips_total += flips
        done = step + 1
        steps_in_window += 1

        if done == 1 or done % args.log_every == 0 or done == total:
            mean_loss = float(window_loss.item() / steps_in_window)
            mean_aux = float(window_aux.item() / steps_in_window)
            if not math.isfinite(mean_loss):
                raise RuntimeError(f"Pérdida no finita en paso {done}")
            dt = max(time.time() - mark, 1e-6)
            tps = steps_in_window * BATCH * CTX / dt
            vram_gb = torch.cuda.max_memory_allocated() / 2**30
            carga_list = carga_step.tolist()
            line = {
                "paso": done,
                "tokens": done * BATCH * CTX,
                "perdida": round(mean_loss, 4),
                "aux": round(mean_aux, 4),
                "lr": round(cur_lr, 8),
                "tokens_por_s": round(tps),
                "flips_ventana": flips_in_window,
                "flips_acumulados": flips_total,
                "carga_min_c0": min(carga_list),
                "carga_max_c0": max(carga_list),
                "vram_max_gb": round(vram_gb, 3),
            }
            if args.modo == "lagrangiano":
                alphas = [float(m.log_alpha.exp().mean().item()) for m in net.modules() if isinstance(m, StackedDirectaLagrangiano)]
                line["alpha_med"] = round(sum(alphas) / len(alphas), 5)
            print(json.dumps(line), file=log_f, flush=True)
            print(line, flush=True)
            window_loss.zero_()
            window_aux.zero_()
            steps_in_window = 0
            flips_in_window = 0
            mark = time.time()

        if done in cuts:
            pct = cuts[done]
            ck_dir = out / f"ck_{pct:03d}"
            # Solo exportar checkpoints completos en runs reales o en el paso final de una sonda
            ver = exportar_hf(net, DEFAULT_CFG, ck_dir, verificar=True)
            tstats = trits_stats(net, init_trits)
            cuts_info[f"ck_{pct:03d}"] = {
                "paso": done,
                "tokens": done * BATCH * CTX,
                "verify_hf": ver,
                **tstats,
            }
            if done < total:
                tmp = resume_path.with_name("resume.tmp.pt")
                torch.save(
                    {
                        "config": cfg,
                        "model": net.state_dict(),
                        "opt": opt.state_dict(),
                        "step": done,
                        "total": total,
                        "elapsed": elapsed + time.time() - t0,
                    },
                    tmp,
                )
                tmp.replace(resume_path)
            print(f"checkpoint ck_{pct:03d} ({done * BATCH * CTX} tokens) verify={ver} trits={tstats}", flush=True)

    torch.cuda.synchronize()
    seconds = elapsed + time.time() - t0
    diag_sonda = sonda.cerrar() if sonda is not None else None
    final_mem = recuento_y_memoria(net, DEFAULT_CFG, opt)
    final_trits = trits_stats(net, init_trits)
    log_f.close()

    tokens = total * BATCH * CTX
    summary = {
        "experimento": "exp04_ternarios_sin_latentes",
        "modo": args.modo,
        "variante": args.variante,
        "semilla": args.semilla,
        "parcial": args.pasos is not None,
        "pasos": total,
        "tokens": tokens,
        "parametros_totales": final_mem["totales"],
        "parametros_activos": final_mem["activos"],
        "parametros_ternarizables": final_mem["ternarizables"],
        "flops_6nd_activos": 6 * final_mem["activos"] * tokens,
        "inferencia_empaquetada_2b_mib": final_mem["inferencia_empaquetada_2b_mib"],
        "inferencia_empaquetada_1p6b_mib": final_mem["inferencia_empaquetada_1p6b_mib"],
        "estado_estatico_gib": round(final_mem["estado_estatico_gib"], 4),
        "param_gib": round(final_mem["param_bytes"] / 2**30, 4),
        "buffer_gib": round(final_mem["buffer_bytes"] / 2**30, 4),
        "opt_gib": round(final_mem["opt_bytes"] / 2**30, 4),
        "vram_max_gib": round(torch.cuda.max_memory_allocated() / 2**30, 4),
        "microbatch": args.microbatch,
        "lote": BATCH,
        "segundos": round(seconds, 2),
        "horas_gpu": round(seconds / 3600.0, 4),
        "tokens_por_s": round(tokens / max(seconds, 1e-6)),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "nats_inicio_m0": nats_inicio,
        "flips_acumulados": flips_total,
        "trits_final": final_trits,
        "sonda": diag_sonda,
        "checkpoints": cuts_info,
        "dataset": DATASET,
        "revision": REVISION,
        "head_sha256": head_hash,
        "hiperparametros": {
            "lr": LR, "betas": list(BETAS), "wd": WEIGHT_DECAY, "clip": CLIP,
            "warmup": WARMUP, "floor": FLOOR, "aux_weight": AUX_WEIGHT,
            "umbral": args.umbral, "banda": args.banda,
            "beta_dual": args.beta_dual, "eta_dual": args.eta_dual, "clip_u": args.clip_u,
        },
    }
    (out / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
