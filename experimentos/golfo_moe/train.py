#!/usr/bin/env python3
"""Entrenamiento de GolfoMoEForCausalLM (Vía 2 custom autocontenida, trust_remote_code=True).

Características principales:
- Optimizador NorMuon V5 vectorizado (tronco ns=5, expertos ns=3) + AdamW auxiliar por grupos.
- Mezcla exacta vocabulario + puntero causal de copia con Chunked Linear CE (0 pérdida, ~4,7 GiB menos VRAM).
- Máscara causal por documento (docmask en <eos>=1), con soporte SDPA y flex_attention (BlockMask).
- EMA de pesos (max(1/paso, 0,005)) en GPU/CPU exportada en los 5 cortes oficiales (+ ck_100_raw para ablación).
- Auditoría estricta de FLOPs <= 3,00e17 tanto en 6ND como en estimación detallada (atención + puntero + NS + EMA).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from configuration_golfo_moe import PRESET_NAMES, get_preset_config  # noqa: E402
from modeling_golfo_moe import (  # noqa: E402
    GolfoMoEForCausalLM,
    compute_doc_ids,
    compute_mixture_nll,
    count_params,
    estimate_flops,
    save_checkpoint,
)
from optim import build_optimizer  # noqa: E402

try:
    from torch.nn.attention.flex_attention import create_block_mask
except ImportError:  # pragma: no cover
    create_block_mask = None

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
TOKENIZER_JSON = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
STAGES = {
    "minigolfo": {"tokens": 500_000_000, "max_ficheros": 4, "max_flops": 3.0e17},
    "golfo": {"tokens": 2_000_000_000, "max_ficheros": 4, "max_flops": 1.2e18},
}
ROWS_PER_SHARD = 500_000
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(num_rows_needed: int, datos_dir: Path | None = None, max_shards: int = 4) -> np.ndarray:
    shards_needed = math.ceil(num_rows_needed / ROWS_PER_SHARD)
    if shards_needed > max_shards:
        raise ValueError(f"Se piden {shards_needed} shards, máximo {max_shards}.")
    parts = []
    for i in range(shards_needed):
        rel = f"data/train-{i:05d}-of-00004.parquet"
        local_path = datos_dir / rel if datos_dir is not None else None
        if local_path is not None and local_path.exists():
            path = str(local_path)
        else:
            kwargs = {"local_dir": str(datos_dir)} if datos_dir is not None else {}
            path = hf_hub_download(DATASET, rel, repo_type="dataset", revision=REVISION, **kwargs)
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, 1001))
    rows = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    assert len(rows) >= num_rows_needed, f"Filas {len(rows)} < requeridas {num_rows_needed}"
    return rows


def lr_scale_at(
    step: int,
    total: int,
    schedule: str = "wsd",
    warmup_frac: float = 0.01,
    decay_frac: float = 0.25,
    decay_shape: str = "sqrt",
    floor: float = 0.03,
) -> float:
    warm = max(int(total * warmup_frac), 1)
    if step < warm:
        return (step + 1) / warm
    if schedule == "cosine":
        t = (step - warm) / max(total - warm - 1, 1)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))
    decay_steps = max(int(total * decay_frac), 1)
    decay_start = max(total - decay_steps, warm)
    if step < decay_start:
        return 1.0
    u = min((step - decay_start + 1) / decay_steps, 1.0)
    if decay_shape == "sqrt":
        frac = 1.0 - math.sqrt(u)
    elif decay_shape == "linear":
        frac = 1.0 - u
    elif decay_shape == "cosine":
        frac = 0.5 * (1.0 + math.cos(math.pi * u))
    else:
        raise ValueError(f"decay_shape desconocido: {decay_shape}")
    return floor + (1.0 - floor) * frac


def build_flex_doc_mask(input_ids: torch.Tensor, eos_token_id: int):
    doc = compute_doc_ids(input_ids, eos_token_id)
    b, t = doc.shape

    def doc_causal(bi, hi, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (doc[bi, q_idx] == doc[bi, kv_idx])

    return create_block_mask(doc_causal, B=b, H=None, Q_LEN=t, KV_LEN=t, device=input_ids.device)


class EMAHelper:
    """Media móvil exponencial de pesos con fracción nueva max(1/paso, rate), estilo Cauce/Parameter Golf."""

    def __init__(self, model: GolfoMoEForCausalLM, rate: float = 0.005, device: torch.device | str = "cuda"):
        self.rate = float(rate)
        self.device = torch.device(device)
        self.step_count = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().to(device=self.device, dtype=torch.float32 if v.is_floating_point() else v.dtype).clone()
            for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: GolfoMoEForCausalLM) -> None:
        self.step_count += 1
        alpha = max(1.0 / self.step_count, self.rate)
        sd = model.state_dict()
        float_dst, float_src = [], []
        for k, v in sd.items():
            dst = self.shadow[k]
            src = v.detach().to(device=self.device, dtype=dst.dtype, non_blocking=True)
            if dst.is_floating_point():
                float_dst.append(dst)
                float_src.append(src)
            else:
                dst.copy_(src)
        if float_dst:
            torch._foreach_lerp_(float_dst, float_src, alpha)

    def build_model_copy(self, model: GolfoMoEForCausalLM) -> GolfoMoEForCausalLM:
        copy_net = GolfoMoEForCausalLM(model.config, moe_backend="auto")
        ref_sd = copy_net.state_dict()
        cast_sd = {k: self.shadow[k].to(device="cpu", dtype=ref_sd[k].dtype) for k in ref_sd}
        copy_net.load_state_dict(cast_sd, strict=True)
        if copy_net.config.tie_word_embeddings:
            copy_net.tie_weights()
        return copy_net

    def state_dict(self) -> dict:
        return {
            "rate": self.rate,
            "step_count": self.step_count,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.rate = float(state["rate"])
        self.step_count = int(state["step_count"])
        for k, v in state["shadow"].items():
            self.shadow[k].copy_(v.to(device=self.device, dtype=self.shadow[k].dtype))


def compute_max_legal_steps(
    cfg,
    params_info: dict[str, int],
    optim_step_flops: int,
    batch: int,
    max_flops: float,
    strict_flops: bool = True,
    safety_margin: float = 0.992,
) -> int:
    """Calcula el máximo de pasos enteros bajo <= safety_margin * max_flops."""
    ctx = cfg.max_position_embeddings
    limit = max_flops * safety_margin
    lo, hi = 1, (2_000_000 // batch)
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        toks = mid * batch * ctx
        f = estimate_flops(cfg, params_info, toks, steps=mid, optim_step_flops=optim_step_flops)
        used = max(f["flops_6nd"], f["flops_detallados_estrictos"]) if strict_flops else f["flops_6nd"]
        if used <= limit:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Entrena GolfoMoEForCausalLM (Vía 2 custom autocontenida).")
    ap.add_argument("--preset", choices=list(PRESET_NAMES), default="golfo_moe_v3_14l_48e")
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--salida", type=Path, default=ROOT / "resultados" / "v3_custom_14l_48e")
    ap.add_argument("--datos-dir", type=Path, default=None)

    ap.add_argument("--tokens", type=int, default=None, help="Si se omite, calcula automáticamente el máximo legal <= 3e17 FLOPs.")
    ap.add_argument("--pasos", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--microbatch", type=int, default=32)
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--no-strict-flops", action="store_true", help="Comprueba solo 6ND en lugar de max(6ND, detallados).")

    ap.add_argument("--optim", choices=["normuon", "muon", "adamw"], default="normuon")
    ap.add_argument("--lr-muon", type=float, default=0.010)
    ap.add_argument("--lr-adamw", type=float, default=1e-3, help="Solo para --optim muon/adamw.")
    ap.add_argument("--lr-adamw-scale", type=float, default=1.0, help="Escala global para grupos AdamW de NorMuon V5.")
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--ns-trunk", type=int, default=5)
    ap.add_argument("--ns-experts", type=int, default=3)
    ap.add_argument("--strength", type=float, default=0.25)
    ap.add_argument("--adapt", type=float, default=0.05)
    ap.add_argument("--clip", type=float, default=1.0)

    ap.add_argument("--schedule", choices=["wsd", "cosine"], default="wsd")
    ap.add_argument("--warmup-frac", type=float, default=0.01)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--decay-shape", choices=["sqrt", "linear", "cosine"], default="sqrt")
    ap.add_argument("--floor", type=float, default=0.03)

    ap.add_argument("--moe-backend", choices=["auto", "grouped_mm", "loop"], default="auto")
    ap.add_argument("--attn-mask-mode", choices=["sdpa", "flex"], default="sdpa")
    ap.add_argument("--bias-gamma", type=float, default=0.003)
    ap.add_argument("--bias-freeze-frac", type=float, default=0.90)
    ap.add_argument("--z-loss-coef", type=float, default=1e-3)
    ap.add_argument("--aux-loss-coef", type=float, default=0.005)
    ap.add_argument("--ema-rate", type=float, default=0.005, help="0 desactiva EMA.")
    ap.add_argument("--ema-device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--ce-chunk-size", type=int, default=4096)

    ap.add_argument("--save-resume-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--no-compile", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    use_cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{local}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    main_rank = local == 0

    cfg = get_preset_config(args.preset)
    ctx = cfg.max_position_embeddings
    if args.batch % world != 0:
        raise ValueError(f"--batch ({args.batch}) debe ser múltiplo de WORLD_SIZE ({world})")

    torch.manual_seed(args.semilla)
    if use_cuda:
        torch.cuda.manual_seed_all(args.semilla)
        torch.set_float32_matmul_precision("high")

    net = GolfoMoEForCausalLM(cfg, moe_backend=args.moe_backend).to(device)
    params_info = count_params(net)

    opt = build_optimizer(
        net,
        kind=args.optim,
        batch=args.batch,
        lr_muon=args.lr_muon,
        lr_adamw=args.lr_adamw,
        lr_adamw_scale=args.lr_adamw_scale,
        weight_decay=args.weight_decay,
        ns_trunk=args.ns_trunk,
        ns_experts=args.ns_experts,
        strength=args.strength,
        adapt=args.adapt,
        seed=args.semilla,
        world=world,
        use_fused=use_cuda,
    )
    optim_step_flops = opt.step_flops()

    max_shards = STAGES[args.etapa]["max_ficheros"]
    max_flops = STAGES[args.etapa]["max_flops"]
    strict_flops = not args.no_strict_flops

    if args.pasos is not None:
        total = args.pasos
    elif args.tokens is not None:
        total = args.tokens // (args.batch * ctx)
    else:
        total = compute_max_legal_steps(
            cfg, params_info, optim_step_flops, args.batch, max_flops, strict_flops=strict_flops
        )

    total_tokens = total * args.batch * ctx
    flops_info = estimate_flops(cfg, params_info, total_tokens, steps=total, optim_step_flops=optim_step_flops)

    if flops_info["flops_6nd"] > max_flops:
        raise ValueError(f"Presupuesto 6ND excedido: {flops_info['flops_6nd']:.3e} > {max_flops:.3e}")
    if strict_flops and flops_info["flops_detallados_estrictos"] > max_flops:
        raise ValueError(
            f"Presupuesto detallado estricto excedido: {flops_info['flops_detallados_estrictos']:.3e} > {max_flops:.3e}"
        )

    if main_rank:
        print(
            f"[config] preset={args.preset} | activos={params_info['activos']:,} "
            f"(matmul={params_info['activos_matmul']:,}) | totales={params_info['totales']:,} "
            f"| ratio={params_info['totales'] / params_info['activos']:.2f}x",
            flush=True,
        )
        print(
            f"[budget] pasos={total} | batch={args.batch} ({args.batch * ctx:,} tok/paso) "
            f"| tokens={total_tokens:,} | 6ND={flops_info['flops_6nd']:.4e} "
            f"| estricto={flops_info['flops_detallados_estrictos']:.4e} (NS+opt={flops_info['flops_optimizador']:.3e})",
            flush=True,
        )

    rows = load_rows(total * args.batch, datos_dir=args.datos_dir, max_shards=max_shards)

    body = net.model
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if (world > 1 and use_cuda) else None
    body_fn = torch.compile(body) if (not args.no_compile and use_cuda and ddp is None) else body

    use_flex = (
        args.attn_mask_mode == "flex"
        and cfg.use_doc_mask
        and use_cuda
        and create_block_mask is not None
    )

    ema_dev = (device if use_cuda else torch.device("cpu")) if args.ema_device == "auto" else torch.device(args.ema_device)
    ema = EMAHelper(net, rate=args.ema_rate, device=ema_dev) if (args.ema_rate > 0 and main_rank) else None

    out = args.salida
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)

    start, elapsed = 0, 0.0
    resume_path = out / "resume.pt"
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        assert state["total"] == total, "resume.pt corresponde a otro número de pasos; usa otra --salida"
        assert state["preset"] == args.preset, "resume.pt corresponde a otro --preset; usa otra --salida"
        net.load_state_dict(state["model"])
        if cfg.tie_word_embeddings:
            net.tie_weights()
        opt.load_state_dict(state["opt"])
        if ema is not None and state.get("ema") is not None:
            ema.load_state_dict(state["ema"])
        start, elapsed = state["step"], state["elapsed"]
        if main_rank:
            print(f"[resume] Reanudando desde paso {start}/{total} (elapsed={elapsed:.1f}s)", flush=True)

    cuts = {round(total * f): round(f * 100) for f in CHECKPOINTS}
    save_dtype = torch.bfloat16 if args.save_dtype == "bf16" else torch.float32
    softcap = float(cfg.final_logit_softcap or 0.0)
    log_file = open(out / "log.jsonl" if main_rank else os.devnull, "a", encoding="utf-8")

    t0 = mark = time.time()
    window = torch.zeros((), device=device)
    z_window = torch.zeros((), device=device)
    aux_window = torch.zeros((), device=device)
    steps_in_window = 0
    autocast_ctx = (
        (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
        if use_cuda
        else (lambda: contextlib.nullcontext())
    )

    net.train()
    for step in range(start, total):
        batch = torch.from_numpy(rows[step * args.batch : (step + 1) * args.batch].astype(np.int64))
        scale = lr_scale_at(
            step,
            total,
            schedule=args.schedule,
            warmup_frac=args.warmup_frac,
            decay_frac=args.decay_frac,
            decay_shape=args.decay_shape,
            floor=args.floor,
        )
        opt.set_lr_scale(scale)
        opt.zero_grad(set_to_none=True)

        chunks = batch[local::world].split(args.microbatch)
        for i, chunk in enumerate(chunks):
            chunk = chunk.to(device, non_blocking=use_cuda)
            inp, tgt = chunk[:, :-1], chunk[:, 1:]
            sync = ddp.no_sync() if (ddp is not None and i < len(chunks) - 1) else contextlib.nullcontext()
            with sync:
                attn_mask = build_flex_doc_mask(inp, cfg.eos_token_id) if use_flex else None
                with autocast_ctx():
                    h, copy_dist, copy_gate, z_loss, aux_loss = body_fn(inp, attn_mask)
                    nll = compute_mixture_nll(
                        h,
                        net.lm_head.weight,
                        inp,
                        tgt,
                        copy_dist,
                        copy_gate,
                        chunk_size=args.ce_chunk_size,
                        softcap=softcap,
                    )
                    total_loss = nll
                    if args.z_loss_coef > 0.0:
                        total_loss = total_loss + args.z_loss_coef * z_loss
                    if args.aux_loss_coef > 0.0:
                        total_loss = total_loss + args.aux_loss_coef * aux_loss
                (total_loss * (len(chunk) / len(batch) * world)).backward()
            window += nll.detach() * (len(chunk) / len(batch))
            z_window += z_loss.detach() * (len(chunk) / len(batch))
            aux_window += aux_loss.detach() * (len(chunk) / len(batch))

        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        opt.step()

        done = step + 1
        gamma = 0.0 if (done > args.bias_freeze_frac * total) else (args.bias_gamma * scale)
        router_stats = net.update_expert_biases(gamma=gamma, ddp_world_size=world)

        if ema is not None:
            ema.update(net)

        steps_in_window += 1

        if done % args.log_every == 0 or done == total:
            mean = window.clone()
            z_mean = z_window.clone()
            aux_mean = aux_window.clone()
            if world > 1:
                dist.all_reduce(mean)
                dist.all_reduce(z_mean)
                dist.all_reduce(aux_mean)
            mean_val = mean.item() / steps_in_window
            z_val = z_mean.item() / steps_in_window
            aux_val = aux_mean.item() / steps_in_window
            if not math.isfinite(mean_val):
                raise RuntimeError(f"Pérdida no finita en el paso {done}")
            dt = max(time.time() - mark, 1e-6)
            tps = steps_in_window * args.batch * ctx / dt
            line = {
                "paso": done,
                "tokens": done * args.batch * ctx,
                "perdida": round(mean_val, 4),
                **{k: round(v, 7) for k, v in opt.current_lrs().items()},
                "tokens_por_s": round(tps),
                "router_z_loss": round(z_val, 4),
                "router_aux_loss": round(aux_val, 4),
                **router_stats,
            }
            if main_rank:
                print(json.dumps(line), file=log_file, flush=True)
                print(line, flush=True)
            window = torch.zeros((), device=device)
            z_window = torch.zeros((), device=device)
            aux_window = torch.zeros((), device=device)
            steps_in_window = 0
            mark = time.time()

        is_cut = done in cuts
        is_periodic_resume = (
            args.save_resume_every > 0 and done % args.save_resume_every == 0 and done < total
        )
        t_ck = time.time() if (main_rank and (is_cut or is_periodic_resume)) else None
        if main_rank and is_cut:
            ck_dir = out / f"ck_{cuts[done]:03d}"
            export_model = ema.build_model_copy(net) if ema is not None else net
            save_checkpoint(export_model, ck_dir, TOKENIZER_JSON, dtype=save_dtype)
            tag = "EMA" if ema is not None else "raw"
            print(f"[checkpoint] guardado {ck_dir} ({done * args.batch * ctx:,} tokens, {tag})", flush=True)
            if done == total and ema is not None:
                raw_dir = out / "ck_100_raw"
                save_checkpoint(net, raw_dir, TOKENIZER_JSON, dtype=save_dtype)
                print(f"[checkpoint] guardado {raw_dir} (pesos raw sin EMA)", flush=True)

        if main_rank and (is_cut or is_periodic_resume):
            torch.save(
                {
                    "preset": args.preset,
                    "model": net.state_dict(),
                    "opt": opt.state_dict(),
                    "ema": ema.state_dict() if ema is not None else None,
                    "step": done,
                    "total": total,
                    "elapsed": elapsed + time.time() - t0,
                },
                resume_path,
            )
            mark += time.time() - t_ck

    log_file.close()

    if main_rank:
        import transformers

        seconds = elapsed + time.time() - t0
        summary = {
            "preset": args.preset,
            "etapa": args.etapa,
            "parcial": args.pasos is not None or max(flops_info["flops_6nd"], flops_info["flops_detallados_estrictos"]) < 0.85 * max_flops,
            "semilla": args.semilla,
            "trust_remote_code": True,
            "parametros_activos": params_info["activos"],
            "parametros_activos_matmul": params_info["activos_matmul"],
            "parametros_totales": params_info["totales"],
            "ratio_totales_activos": round(params_info["totales"] / params_info["activos"], 3),
            "tokens": total_tokens,
            "pasos": total,
            "batch_tokens": args.batch * ctx,
            **flops_info,
            "optim": args.optim,
            "lr_muon": args.lr_muon if args.optim in ("normuon", "muon") else None,
            "lr_adamw_scale": args.lr_adamw_scale if args.optim == "normuon" else None,
            "weight_decay": args.weight_decay,
            "ns_trunk": args.ns_trunk,
            "ns_experts": args.ns_experts,
            "strength": args.strength,
            "adapt": args.adapt,
            "schedule": args.schedule,
            "decay_frac": args.decay_frac,
            "decay_shape": args.decay_shape,
            "floor": args.floor,
            "bias_gamma": args.bias_gamma,
            "bias_freeze_frac": args.bias_freeze_frac,
            "z_loss_coef": args.z_loss_coef,
            "aux_loss_coef": args.aux_loss_coef,
            "ema_rate": args.ema_rate,
            "attn_mask_mode": "flex" if use_flex else "sdpa",
            "ce_chunk_size": args.ce_chunk_size,
            "gpus": world if use_cuda else 0,
            "gpu": torch.cuda.get_device_name(0) if use_cuda else "cpu",
            "segundos": round(seconds),
            "horas_gpu": round(seconds * world / 3600, 3) if use_cuda else 0.0,
            "tokens_por_s": round(total_tokens / max(seconds, 1e-6)),
            "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if use_cuda else 0.0,
            "dataset": DATASET,
            "revision": REVISION,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "config": cfg.to_dict(),
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
