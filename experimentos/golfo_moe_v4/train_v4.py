#!/usr/bin/env python3
"""Entrenamiento de GolfoMoEV4ForCausalLM (Vía 2 custom v4, trust_remote_code=True).

- Carga secuencial estricta de shards 0..3 (hasta 2.000 M tokens sin repetición).
- Instala mapas ByteLevel UTF-8 deterministas (canon_id, suffix3, prefsuf) en buffers persistentes.
- Optimizador NorMuon V5 (batch=128, ns_trunk=5, ns_experts=3, Cautious WD, wd=0 en tablas/splines).
- WSD 1-sqrt (40 % cooldown, floor=0,005) + EMA (0,0025) + ck_100_raw opcional.
- Ponderación progresiva suave opcional (--domain-annealing) por bytes/longitud de token en orden
  estricto (media 1,0, nunca descarta ni repite filas; desactivada por defecto si no se pasa flag).
- Auditoría estricta <= 3,00e17 FLOPs (calcula automáticamente los pasos máximos legales).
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

from configuration_golfo_moe_v4 import PRESET_NAMES, get_preset_config  # noqa: E402
from modeling_golfo_moe_v4 import (  # noqa: E402
    GolfoMoEV4ForCausalLM,
    compute_doc_ids,
    compute_multibranch_nll,
    count_params_v4,
    estimate_flops_v4,
    save_checkpoint_v4,
)
from optim_v4 import NorMuonV5V4  # noqa: E402

try:
    from torch.nn.attention.flex_attention import create_block_mask
except ImportError:  # pragma: no cover
    create_block_mask = None

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
TOKENIZER_JSON = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
STAGES = {
    "minigolfo": {"tokens": 500_000_000, "max_unique_rows": 500_000, "max_flops": 3.0e17},
    "golfo": {"tokens": 2_000_000_000, "max_unique_rows": 2_000_000, "max_flops": 1.2e18},
}
ROWS_PER_SHARD = 500_000
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(max_unique_rows: int, datos_dir: Path | None = None) -> np.ndarray:
    """Carga estrictamente las primeras max_unique_rows filas (500k en minigolfo), en orden y sin barajar."""
    shards_needed = math.ceil(max_unique_rows / ROWS_PER_SHARD)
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
    rows = rows[:max_unique_rows]
    assert len(rows) == max_unique_rows, f"Filas {len(rows)} != esperadas {max_unique_rows}"
    return rows


def slice_batch_cyclic(rows: np.ndarray, start_row: int, batch_size: int) -> np.ndarray:
    """Extrae batch_size filas consecutivas; si supera el tope (500k), vuelve al inicio en orden."""
    n = len(rows)
    s = start_row % n
    if s + batch_size <= n:
        return rows[s : s + batch_size]
    first = rows[s:]
    rem = batch_size - len(first)
    return np.concatenate([first, rows[:rem]], axis=0)


def build_token_byte_lens(tokenizer_json: Path, vocab_size: int) -> torch.Tensor:
    """Longitud aproximada en bytes UTF-8 por token para normalizar pérdida por byte en domain annealing."""
    data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    vocab = data.get("model", {}).get("vocab", {})
    lens = torch.ones(vocab_size, dtype=torch.float32)
    for tok_str, tid in vocab.items():
        if 0 <= tid < vocab_size:
            s = tok_str.replace("Ġ", " ")
            lens[tid] = float(max(len(s.encode("utf-8", errors="ignore")), 1))
    return lens


def lr_scale_at(
    step: int,
    total: int,
    warmup_frac: float = 0.01,
    decay_frac: float = 0.40,
    floor: float = 0.005,
) -> float:
    warm = max(int(total * warmup_frac), 1)
    if step < warm:
        return (step + 1) / warm
    decay_steps = max(int(total * decay_frac), 1)
    decay_start = max(total - decay_steps, warm)
    if step < decay_start:
        return 1.0
    u = min((step - decay_start + 1) / decay_steps, 1.0)
    return floor + (1.0 - floor) * (1.0 - math.sqrt(u))


def build_flex_doc_mask(input_ids: torch.Tensor, eos_token_id: int):
    doc = compute_doc_ids(input_ids, eos_token_id)
    b, t = doc.shape

    def doc_causal(bi, hi, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (doc[bi, q_idx] == doc[bi, kv_idx])

    return create_block_mask(doc_causal, B=b, H=None, Q_LEN=t, KV_LEN=t, device=input_ids.device)


class EMAHelper:
    def __init__(self, model: GolfoMoEV4ForCausalLM, rate: float = 0.0025, device: torch.device | str = "cuda"):
        self.rate = float(rate)
        self.device = torch.device(device)
        self.step_count = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().to(device=self.device, dtype=torch.float32 if v.is_floating_point() else v.dtype).clone()
            for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: GolfoMoEV4ForCausalLM) -> None:
        self.step_count += 1
        alpha = max(1.0 / self.step_count, self.rate)
        sd = model.state_dict()
        # CRÍTICO: non_blocking=True en copias CUDA->CPU hacia memoria no pineada
        # deja leer src sin terminar al hacer _foreach_lerp_ / copy_ en CPU.
        use_nb = self.device.type == "cuda"
        dst_l, src_l = [], []
        for k, v in sd.items():
            dst = self.shadow[k]
            src = v.detach().to(device=self.device, dtype=dst.dtype, non_blocking=(use_nb and v.is_cuda))
            if dst.is_floating_point():
                dst_l.append(dst)
                src_l.append(src)
            else:
                dst.copy_(src)
        if dst_l:
            torch._foreach_lerp_(dst_l, src_l, alpha)

    def build_model_copy(self, model: GolfoMoEV4ForCausalLM) -> GolfoMoEV4ForCausalLM:
        copy_net = GolfoMoEV4ForCausalLM(model.config, moe_backend="auto")
        ref_sd = copy_net.state_dict()
        cast_sd = {k: self.shadow[k].to(device="cpu", dtype=ref_sd[k].dtype) for k in ref_sd}
        copy_net.load_state_dict(cast_sd, strict=True)
        return copy_net

    def state_dict(self) -> dict:
        return {"rate": self.rate, "step_count": self.step_count, "shadow": {k: v.cpu() for k, v in self.shadow.items()}}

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
    max_rows: int = 2_000_000,
    safety_margin: float = 0.992,
) -> int:
    ctx = cfg.max_position_embeddings
    limit = max_flops * safety_margin
    lo, hi = 1, max_rows // batch
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        toks = mid * batch * ctx
        f = estimate_flops_v4(cfg, params_info, toks, steps=mid, optim_step_flops=optim_step_flops)
        if f["flops_detallados_estrictos"] <= limit:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Entrena GolfoMoEV4ForCausalLM (Vía 2 custom v4).")
    ap.add_argument("--preset", choices=list(PRESET_NAMES), default="golfo_moe_v4_14l_d640_32e_500m")
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--salida", type=Path, default=ROOT / "resultados" / "v4_500k_14l_d640_32e_s101")
    ap.add_argument("--datos-dir", type=Path, default=None)

    ap.add_argument("--tokens", type=int, default=None)
    ap.add_argument("--pasos", type=int, default=None)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--microbatch", type=int, default=32)
    ap.add_argument("--semilla", type=int, default=101)

    ap.add_argument("--lr-muon", type=float, default=0.015)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--ns-trunk", type=int, default=5)
    ap.add_argument("--ns-experts", type=int, default=3)
    ap.add_argument("--strength", type=float, default=0.25)
    ap.add_argument("--adapt", type=float, default=0.05)
    ap.add_argument("--clip", type=float, default=1.0)

    ap.add_argument("--warmup-frac", type=float, default=0.01)
    ap.add_argument("--decay-frac", type=float, default=0.40)
    ap.add_argument("--floor", type=float, default=0.005)

    ap.add_argument("--moe-backend", choices=["auto", "grouped_mm", "loop"], default="auto")
    ap.add_argument("--attn-mask-mode", choices=["sdpa", "flex"], default="flex")
    ap.add_argument("--bias-gamma", type=float, default=0.005)
    ap.add_argument("--bias-freeze-frac", type=float, default=0.90)
    ap.add_argument("--router-z-coef", type=float, default=5e-4)
    ap.add_argument("--logit-z-coef", type=float, default=1e-4)
    ap.add_argument("--aux-loss-coef", type=float, default=0.005)
    ap.add_argument("--ema-rate", type=float, default=0.0025)
    ap.add_argument("--ema-device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--ce-chunk-size", type=int, default=4096)

    # Ponderación progresiva suave (orden estricto, media 1.0, basada solo en bytes/token del lote)
    ap.add_argument("--byte-balance-beta", type=float, default=0.0, help=">0 pondera tokens por longitud en bytes (0=uniforme).")
    ap.add_argument("--byte-ramp-frac", type=float, default=0.55)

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
    assert args.batch % world == 0

    torch.manual_seed(args.semilla)
    if use_cuda:
        torch.cuda.manual_seed_all(args.semilla)
        torch.set_float32_matmul_precision("high")

    net = GolfoMoEV4ForCausalLM(cfg, moe_backend=args.moe_backend).to(device)
    net.install_token_maps(TOKENIZER_JSON)
    params_info = count_params_v4(net)

    opt = NorMuonV5V4(
        net,
        batch=args.batch,
        lr_muon=args.lr_muon,
        wd_muon=args.weight_decay,
        cautious_wd=True,
        ns_trunk=args.ns_trunk,
        ns_experts=args.ns_experts,
        strength=args.strength,
        adapt=args.adapt,
        seed=args.semilla,
        world=world,
        use_fused=use_cuda,
    )
    opt_flops = opt.step_flops()
    max_flops = STAGES[args.etapa]["max_flops"]
    max_unique_rows = STAGES[args.etapa]["max_unique_rows"]

    if args.pasos is not None:
        total = args.pasos
    elif args.tokens is not None:
        total = args.tokens // (args.batch * ctx)
    else:
        total = compute_max_legal_steps(
            cfg, params_info, opt_flops, args.batch, max_flops, max_rows=max_unique_rows * 4
        )

    total_rows = total * args.batch
    unique_rows_used = min(total_rows, max_unique_rows)
    repeated_rows = max(total_rows - max_unique_rows, 0)
    epochs = total_rows / max_unique_rows
    total_tokens = total_rows * ctx
    flops_info = estimate_flops_v4(cfg, params_info, total_tokens, steps=total, optim_step_flops=opt_flops)
    if flops_info["flops_detallados_estrictos"] > max_flops:
        raise ValueError(f"Presupuesto estricto excedido: {flops_info['flops_detallados_estrictos']:.3e} > {max_flops:.3e}")

    if main_rank:
        print(
            f"[config] preset={args.preset} | matmul_act={params_info['activos_matmul']:,} "
            f"| lookup={params_info['tablas_lookup']:,} | totales={params_info['totales']:,}",
            flush=True,
        )
        print(
            f"[data] max_unique={max_unique_rows:,} | usadas={total_rows:,} "
            f"(unicas={unique_rows_used:,}, repetidas={repeated_rows:,}, epocas={epochs:.3f})",
            flush=True,
        )
        print(
            f"[budget] pasos={total} | batch={args.batch} ({args.batch * ctx:,} tok/paso) "
            f"| tokens={total_tokens:,} | estricto={flops_info['flops_detallados_estrictos']:.4e} "
            f"(6ND_mm={flops_info['flops_6nd_matmul']:.3e}, attn={flops_info['flops_atencion_causal']:.3e}, "
            f"NS+opt={flops_info['flops_optimizador']:.3e})",
            flush=True,
        )

    rows = load_rows(max_unique_rows, datos_dir=args.datos_dir)
    tok_bytes = build_token_byte_lens(TOKENIZER_JSON, cfg.vocab_size).to(device) if args.byte_balance_beta > 0 else None

    body = net.model
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if (world > 1 and use_cuda) else None
    body_fn = torch.compile(body) if (not args.no_compile and use_cuda and ddp is None) else body

    use_flex = args.attn_mask_mode == "flex" and cfg.use_doc_mask and use_cuda and create_block_mask is not None
    ema_dev = (device if use_cuda else torch.device("cpu")) if args.ema_device == "auto" else torch.device(args.ema_device)
    ema = EMAHelper(net, rate=args.ema_rate, device=ema_dev) if (args.ema_rate > 0 and main_rank) else None

    out = args.salida
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)

    start, elapsed = 0, 0.0
    resume_path = out / "resume.pt"
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        assert state["total"] == total and state["preset"] == args.preset
        net.load_state_dict(state["model"])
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
    autocast_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_cuda else (lambda: contextlib.nullcontext())

    net.train()
    for step in range(start, total):
        batch = torch.from_numpy(slice_batch_cyclic(rows, step * args.batch, args.batch).astype(np.int64))
        scale = lr_scale_at(step, total, warmup_frac=args.warmup_frac, decay_frac=args.decay_frac, floor=args.floor)
        opt.set_lr_scale(scale)
        opt.zero_grad(set_to_none=True)

        ramp = min((step + 1) / max(args.byte_ramp_frac * total, 1.0), 1.0) if tok_bytes is not None else 0.0
        chunks = batch[local::world].split(args.microbatch)
        for i, chunk in enumerate(chunks):
            chunk = chunk.to(device, non_blocking=use_cuda)
            inp, tgt = chunk[:, :-1], chunk[:, 1:]
            sync = ddp.no_sync() if (ddp is not None and i < len(chunks) - 1) else contextlib.nullcontext()
            with sync:
                attn_mask = build_flex_doc_mask(inp, cfg.eos_token_id) if use_flex else None
                with autocast_ctx():
                    h, mix_pack, z_loss, aux_loss, _ = body_fn(inp, attn_mask)
                    nll_tok, logit_z = compute_multibranch_nll(
                        h,
                        net.lm_head.weight,
                        inp,
                        tgt,
                        mix_pack,
                        net.model.logit_scale,
                        net.model.logit_bias,
                        chunk_size=args.ce_chunk_size,
                        softcap=softcap,
                    )
                    if tok_bytes is not None and ramp > 0.0:
                        # Suavizado por bytes/token (favorece lenguas aglutinantes como EU/CA/GL, media exacta 1.0)
                        b_len = tok_bytes[tgt]
                        w_tok = b_len.pow(-args.byte_balance_beta * ramp)
                        w_tok = w_tok / w_tok.mean()
                        nll = (nll_tok * w_tok).mean()
                    else:
                        nll = nll_tok.mean()
                    z_eff = args.router_z_coef * (0.25 + 0.75 * scale)
                    total_loss = nll + z_eff * z_loss + args.logit_z_coef * logit_z + args.aux_loss_coef * aux_loss
                (total_loss * (len(chunk) / len(batch) * world)).backward()
            window += nll_tok.detach().mean() * (len(chunk) / len(batch))
            z_window += z_loss.detach() * (len(chunk) / len(batch))
            aux_window += aux_loss.detach() * (len(chunk) / len(batch))

        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        opt.step()

        done = step + 1
        gamma = 0.0 if (done > args.bias_freeze_frac * total) else (args.bias_gamma * max(scale, 0.2))
        router_stats = net.update_expert_biases(gamma=gamma, ddp_world_size=world)
        if ema is not None:
            ema.update(net)
        steps_in_window += 1

        if done % args.log_every == 0 or done == total:
            mean = window.clone()
            zm = z_window.clone()
            am = aux_window.clone()
            if world > 1:
                dist.all_reduce(mean)
                dist.all_reduce(zm)
                dist.all_reduce(am)
            mean_val = mean.item() / steps_in_window
            if not math.isfinite(mean_val):
                raise RuntimeError(f"Pérdida no finita en paso {done}")
            dt = max(time.time() - mark, 1e-6)
            tps = steps_in_window * args.batch * ctx / dt
            line = {
                "paso": done,
                "tokens": done * args.batch * ctx,
                "perdida": round(mean_val, 4),
                **{k: round(v, 7) for k, v in opt.current_lrs().items()},
                "tokens_por_s": round(tps),
                "router_z_loss": round(zm.item() / steps_in_window, 4),
                "router_aux_loss": round(am.item() / steps_in_window, 4),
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
        is_periodic = args.save_resume_every > 0 and done % args.save_resume_every == 0 and done < total
        t_ck = time.time() if (main_rank and (is_cut or is_periodic)) else None
        if main_rank and is_cut:
            ck_dir = out / f"ck_{cuts[done]:03d}"
            export_m = ema.build_model_copy(net) if ema is not None else net
            save_checkpoint_v4(export_m, ck_dir, TOKENIZER_JSON, dtype=save_dtype)
            print(f"[checkpoint] guardado {ck_dir} ({done * args.batch * ctx:,} tokens)", flush=True)
            if done == total and ema is not None:
                raw_dir = out / "ck_100_raw"
                save_checkpoint_v4(net, raw_dir, TOKENIZER_JSON, dtype=save_dtype)
                print(f"[checkpoint] guardado {raw_dir} (raw sin EMA)", flush=True)

        if main_rank and (is_cut or is_periodic):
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
            "parcial": args.pasos is not None or flops_info["flops_detallados_estrictos"] < 0.85 * max_flops,
            "semilla": args.semilla,
            "trust_remote_code": True,
            **params_info,
            "tokens": total_tokens,
            "filas_totales_consumidas": total_rows,
            "filas_unicas": unique_rows_used,
            "filas_repetidas": repeated_rows,
            "epocas": round(epochs, 4),
            "pasos": total,
            "batch_tokens": args.batch * ctx,
            **flops_info,
            "lr_muon": args.lr_muon,
            "weight_decay": args.weight_decay,
            "ns_trunk": args.ns_trunk,
            "ns_experts": args.ns_experts,
            "decay_frac": args.decay_frac,
            "floor": args.floor,
            "bias_gamma": args.bias_gamma,
            "router_z_coef": args.router_z_coef,
            "logit_z_coef": args.logit_z_coef,
            "aux_loss_coef": args.aux_loss_coef,
            "ema_rate": args.ema_rate,
            "byte_balance_beta": args.byte_balance_beta,
            "attn_mask_mode": "flex" if use_flex else "sdpa",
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
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
