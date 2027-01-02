#!/usr/bin/env python3
"""Minigolfo trainer for LatentCoTGPT v3 with NorMuon + WSD + detached router control.

Preserves exact Parámetro Golfo dataset, revision, row order, official 16k tokenizer,
context (1000), seed (101), and 5 checkpoints (10/25/50/75/100%).
Uses batch=32 (single microbatch on H200), NorMuon on 2D hidden Transformer matrices,
AdamW on embeddings/norms/thought_emb, strictly decoupled AdamW + grad clip on router_proj,
and post-step causal quantile threshold control.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

from .audit import NS_STEPS, audit_config, compute_observed_flops, count_unique_params
from .modeling_latent_gpt import LatentGPTForCausalLM
from .recipes import RECIPES

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
VOCAB, CTX, BATCH, SEED = 16384, 1000, 32, 101
PEAK_MUON = 0.012
PEAK_EMB = 0.006
PEAK_NORM = 0.006
PEAK_ROUTER = 0.003
CWD_MUON = 0.05
WD_EMB = 0.05
WD_ROUTER = 0.01
CLIP = 1.0
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_minigolfo_rows() -> np.ndarray:
    """First 500,000 rows of rubenfb23/parametro-golfo-train in exact order."""
    local_candidates = [
        ROOT / "datos/data/train-00000-of-00004.parquet",
        ROOT.parent / "parametro-golfo/datos/data/train-00000-of-00004.parquet",
    ]
    path = None
    for cand in local_candidates:
        if cand.is_file():
            path = str(cand)
            break
    if path is None:
        path = hf_hub_download(
            DATASET,
            "data/train-00000-of-00004.parquet",
            repo_type="dataset",
            revision=REVISION,
        )
    col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
    return col.flatten().to_numpy().reshape(-1, CTX + 1)


def wsd_scale(step: int, total: int) -> float:
    """Warmup -> Stable -> Linear cooldown (to 1.5% floor) over final 35% of steps."""
    i = step + 1
    warm = min(75, max(total // 20, 1))
    if i <= warm:
        return i / float(warm)
    cool_start = int(total * 0.65)
    if i <= cool_start:
        return 1.0
    rem = max(total - cool_start, 1)
    frac = max(0.0, (total - i) / float(rem))
    return 0.015 + 0.985 * frac


def muon_momentum_at(step: int, total: int) -> float:
    warm = min(300, max(total // 4, 1))
    u = min(1.0, (step + 1) / float(warm))
    return 0.85 + 0.10 * u


def explore_prob_at(step: int, total: int) -> float:
    """Causal exploration schedule:
    - 0%..10%: 1.00 (pure random warmup at target conditional rates)
    - 10%..30%: linear 1.00 -> 0.15
    - 30%..80%: 0.10
    - 80%..100%: linear 0.10 -> 0.00
    """
    frac = (step + 1) / float(max(total, 1))
    if frac <= 0.10:
        return 1.0
    if frac <= 0.30:
        u = (frac - 0.10) / 0.20
        return 1.0 - 0.85 * u
    if frac <= 0.80:
        return 0.10
    u = (frac - 0.80) / 0.20
    return max(0.0, 0.10 * (1.0 - u))


def polar_orthogonalize(g: torch.Tensor, ns_steps: int = NS_STEPS) -> torch.Tensor:
    """5-step Newton-Schulz polar orthogonalization in BF16 (matching kan_v3 NorMuon)."""
    x = g.bfloat16()
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    x = x / (x.float().norm(dim=(-2, -1), keepdim=True) + 1e-7).to(x.dtype)
    for _ in range(ns_steps):
        a = x @ x.mT
        b = -4.775 * a + 2.0315 * (a @ a)
        x = 3.4445 * x + b @ x
    return x.mT if transpose else x


class NorMuonBackboneOptimizer:
    """Batched NorMuon (row-variance normalized Muon + cautious WD) + AdamW for non-matrix backbone params."""

    def __init__(self, net: LatentGPTForCausalLM, peak_muon: float = PEAK_MUON):
        self.peak_muon = peak_muon
        self.groups: list[tuple[list[torch.nn.Parameter], torch.Tensor, torch.Tensor]] = []
        for _name, params in net.muon_matrix_groups():
            if not params:
                continue
            buf = torch.zeros_like(torch.stack(params)).detach()
            rows = params[0].shape[0]
            var = params[0].new_zeros(len(params), rows, 1)
            self.groups.append((params, buf, var))

        emb_decay, no_decay = net.adamw_backbone_groups()
        use_fused = torch.cuda.is_available()
        self.adam = torch.optim.AdamW(
            [
                {"params": emb_decay, "peak": PEAK_EMB, "lr": PEAK_EMB, "weight_decay": WD_EMB},
                {"params": no_decay, "peak": PEAK_NORM, "lr": PEAK_NORM, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
            fused=use_fused,
        )

    def zero_grad(self):
        for params, _, _ in self.groups:
            for p in params:
                p.grad = None
        self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, scale: float, momentum: float):
        for params, buf, var in self.groups:
            grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
            grad = torch.stack(grads)
            buf.lerp_(grad, 1.0 - momentum)
            raw = grad.lerp_(buf, momentum)
            u = polar_orthogonalize(raw).float()
            energy = u.square().mean(-1, keepdim=True)
            var.lerp_(energy.to(var.dtype), 0.05)
            u.mul_((var.float() + 1e-12).rsqrt())
            u.mul_(
                (
                    energy.sum(-2, keepdim=True)
                    / (u.square().mean(-1, keepdim=True).sum(-2, keepdim=True) + 1e-12)
                ).sqrt()
            )
            lr = self.peak_muon * scale * math.sqrt(max(1.0, u.size(-2) / float(u.size(-1))))
            w = torch.stack(params).float()
            u.add_(torch.where(w * u > 0, w, 0.0), alpha=CWD_MUON)
            for p, upd in zip(params, u.unbind()):
                p.add_(upd.to(p.dtype), alpha=-lr)

        for group in self.adam.param_groups:
            group["lr"] = scale * group["peak"]
        self.adam.step()


def save_hf(net: LatentGPTForCausalLM, out: Path):
    """Save standalone HF checkpoint (trust_remote_code=True) + official tokenizer."""
    tmp = out.with_name(f".tmp_{out.name}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    net.config.auto_map = {
        "AutoConfig": "configuration_latent_gpt.LatentGPTConfig",
        "AutoModelForCausalLM": "modeling_latent_gpt.LatentGPTForCausalLM",
    }
    net.config.eval_tau_offset = 0.0
    net.config.eval_max_latent_steps = None
    net.config.eval_force_all_latent = False
    net.config.eval_disable_cross_pos_latent_kv = False
    net.config.eval_disable_capacity_cap = False

    net.save_pretrained(tmp, safe_serialization=True)
    shutil.copy2(HERE / "configuration_latent_gpt.py", tmp / "configuration_latent_gpt.py")
    shutil.copy2(HERE / "modeling_latent_gpt.py", tmp / "modeling_latent_gpt.py")

    tok = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    PreTrainedTokenizerFast(
        tokenizer_file=str(tok),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(tmp)

    if out.exists():
        shutil.rmtree(out)
    tmp.replace(out)


def train_run(
    recipe_name: str,
    out_dir: Path,
    steps_override: int | None = None,
    microbatch: int = 32,
    seed: int = SEED,
    compile_base: bool = True,
    save_checkpoints: bool = True,
    rows: np.ndarray | None = None,
) -> tuple[dict, LatentGPTForCausalLM]:
    cfg = RECIPES[recipe_name]
    audit = audit_config(cfg, batch=BATCH)
    total = steps_override or audit["steps"]
    assert BATCH % microbatch == 0, f"BATCH ({BATCH}) must be divisible by microbatch ({microbatch})"

    if rows is None:
        rows = load_minigolfo_rows()
    assert len(rows) >= total * BATCH, f"Need {total * BATCH} rows, got {len(rows)}"

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")

    net = LatentGPTForCausalLM(cfg).cuda()
    init_router_w = [p.detach().float().clone() for p in net.router_parameters()]

    if compile_base:
        for block in net.blocks:
            block.forward_base = torch.compile(block.forward_base)

    opt_backbone = NorMuonBackboneOptimizer(net)
    backbone_params = net.backbone_parameters()
    router_params = net.router_parameters()
    opt_router = (
        torch.optim.AdamW(
            [{"params": router_params, "lr": PEAK_ROUTER, "weight_decay": WD_ROUTER}],
            betas=(0.9, 0.95),
            fused=torch.cuda.is_available(),
        )
        if (router_params and cfg.router_mode != "random")
        else None
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    cuts = {round(total * f): round(f * 100) for f in CHECKPOINTS} if save_checkpoints else {}
    log_path = out_dir / "log.jsonl"
    log_f = log_path.open("w", encoding="utf-8")

    t0 = mark = time.time()
    log_every = 100 if total >= 1000 else 25
    window_ce = 0.0
    window_r_loss = 0.0
    steps_in_window = 0
    k_max = cfg.max_latent_steps
    cum_valid_tokens = [0] * k_max
    cum_padded_tokens = [0] * k_max
    win_valid_tokens = [0] * k_max
    win_padded_tokens = [0] * k_max
    win_cap_hits = [0.0] * k_max
    win_delta_rel = [0.0] * k_max
    win_gain_sum = [0.0] * k_max
    win_gain_cnt = [0] * k_max
    n_micro = BATCH // microbatch
    last_ce = float("nan")
    final_200_ces: list[float] = []
    final_200_rates: list[list[float]] = []

    net.train()
    for step in range(total):
        batch = torch.from_numpy(rows[step * BATCH : (step + 1) * BATCH].astype(np.int64))
        scale = wsd_scale(step, total)
        mom = muon_momentum_at(step, total)
        if opt_router is not None:
            for g in opt_router.param_groups:
                g["lr"] = PEAK_ROUTER * scale

        exp_p = 1.0 if cfg.router_mode == "random" else explore_prob_at(step, total)
        net.set_explore_prob(exp_p)
        net.clear_pending_controllers()

        opt_backbone.zero_grad()
        if opt_router is not None:
            opt_router.zero_grad(set_to_none=True)

        step_ce = 0.0
        step_r_loss = 0.0
        step_v_toks = [0] * k_max

        for chunk in batch.split(microbatch):
            chunk = chunk.cuda(non_blocking=True)
            x_in = chunk[:, :-1]
            y_tgt = chunk[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(x_in, labels=y_tgt, pre_aligned_labels=True)
                lm_loss = out.loss
                r_loss = net._last_router_loss
                total_loss = (lm_loss + r_loss) if (opt_router is not None) else lm_loss
            (total_loss / n_micro).backward()

            st = net._last_stats
            step_ce += float(st["final_ce"]) / n_micro
            step_r_loss += float(st["router_loss"]) / n_micro
            for k_i, cnt in enumerate(st["step_counts"]):
                cum_valid_tokens[k_i] += cnt
                win_valid_tokens[k_i] += cnt
                step_v_toks[k_i] += cnt
            for k_i, pcnt in enumerate(st["step_padded_counts"]):
                cum_padded_tokens[k_i] += pcnt
                win_padded_tokens[k_i] += pcnt
            for k_i, ch in enumerate(st["step_cap_hits"]):
                win_cap_hits[k_i] += ch / n_micro
            for k_i, dr in enumerate(st["step_delta_rel"]):
                win_delta_rel[k_i] += dr / n_micro
            for k_i, gm in enumerate(st["step_gain_means"]):
                win_gain_sum[k_i] += gm
                win_gain_cnt[k_i] += 1

        # Strictly decoupled clipping & optimizer steps
        backbone_gnorm = float(torch.nn.utils.clip_grad_norm_(backbone_params, CLIP).item())
        opt_backbone.step(scale=scale, momentum=mom)
        if opt_router is not None:
            torch.nn.utils.clip_grad_norm_(router_params, CLIP)
            opt_router.step()

        # Post-step causal controller update (frozen within every step!)
        net.step_controllers()

        window_ce += step_ce
        window_r_loss += step_r_loss
        steps_in_window += 1
        if step >= total - 200:
            final_200_ces.append(step_ce)
            final_200_rates.append([c / float(BATCH * CTX) for c in step_v_toks])

        done = step + 1
        if done % log_every == 0 or done == total:
            mean_ce = window_ce / steps_in_window
            if not math.isfinite(mean_ce):
                raise RuntimeError(f"Non-finite loss at step {done}")
            last_ce = mean_ce
            dt = max(time.time() - mark, 1e-6)
            tps = steps_in_window * BATCH * CTX / dt
            win_toks = steps_in_window * BATCH * CTX
            win_v_rates = [round(c / float(win_toks), 4) for c in win_valid_tokens]
            win_p_rates = [round(c / float(win_toks), 4) for c in win_padded_tokens]
            win_gains = [
                round(win_gain_sum[i] / max(win_gain_cnt[i], 1), 5)
                for i in range(k_max)
                if win_gain_cnt[i] > 0
            ]
            cos_init = []
            for p_cur, w0 in zip(router_params, init_router_w):
                wf = p_cur.detach().float()
                cval = float(torch.nn.functional.cosine_similarity(wf.reshape(1, -1), w0.reshape(1, -1)).item())
                cos_init.append(round(cval, 4))
            line = {
                "paso": done,
                "tokens": done * BATCH * CTX,
                "perdida": round(mean_ce, 4),
                "scale": round(scale, 4),
                "exp_p": round(exp_p, 3),
                "gnorm": round(backbone_gnorm, 3),
                "tokens_por_s": round(tps),
                "valid_rates": win_v_rates,
                "padded_rates": win_p_rates,
                "mean_latent_steps": round(sum(win_v_rates), 4),
                "cap_hits": [round(c / steps_in_window, 4) for c in win_cap_hits],
                "delta_rel": [round(d / steps_in_window, 4) for d in win_delta_rel],
                "tau": [round(v, 4) for v in net.tau.detach().cpu().tolist()],
                "score_std": [round(v, 4) for v in net.score_std.detach().cpu().tolist()],
            }
            if win_gains:
                line["thinking_gain_nats"] = win_gains
            if opt_router is not None:
                line["router_loss"] = round(window_r_loss / steps_in_window, 4)
                line["router_cos_init"] = cos_init
            print(json.dumps(line), file=log_f, flush=True)
            print(f"[{recipe_name}] {json.dumps(line)}", flush=True)

            window_ce = 0.0
            window_r_loss = 0.0
            steps_in_window = 0
            win_valid_tokens = [0] * k_max
            win_padded_tokens = [0] * k_max
            win_cap_hits = [0.0] * k_max
            win_delta_rel = [0.0] * k_max
            win_gain_sum = [0.0] * k_max
            win_gain_cnt = [0] * k_max
            mark = time.time()

        if done in cuts:
            ck_dir = out_dir / f"ck_{cuts[done]:03d}"
            net.eval()
            save_hf(net, ck_dir)
            net.train()
            print(f"[{recipe_name}] saved checkpoint {ck_dir.name} at {done * BATCH * CTX} tokens", flush=True)

    log_f.close()
    seconds = time.time() - t0
    tokens = total * BATCH * CTX
    obs_flops = compute_observed_flops(cfg, tokens, cum_valid_tokens, cum_padded_tokens, total, batch=BATCH)
    last_200_mean_rates = [
        round(sum(r[i] for r in final_200_rates) / max(len(final_200_rates), 1), 5)
        for i in range(k_max)
    ]
    final_cos = [
        round(float(torch.nn.functional.cosine_similarity(p.detach().float().reshape(1, -1), w0.reshape(1, -1)).item()), 4)
        for p, w0 in zip(router_params, init_router_w)
    ]
    summary = {
        "etapa": "minigolfo",
        "recipe": recipe_name,
        "parcial": steps_override is not None,
        "semilla": seed,
        "parametros_unicos": count_unique_params(net),
        "parametros_ejecutados": obs_flops["observed_params_exec"],
        "tokens": tokens,
        "steps": total,
        "batch": BATCH,
        "flops_6nd": obs_flops["observed_flops_6nd"],
        "flops_exact_total": obs_flops["observed_flops_exact_total"],
        "under_limit_3e17_6nd": obs_flops["under_limit_3e17_6nd"],
        "under_limit_3e17_exact": obs_flops["under_limit_3e17_exact"],
        "ratio_vs_baseline_6nd": obs_flops["ratio_vs_baseline_6nd"],
        "observed_valid_rates": obs_flops["observed_valid_rates"],
        "observed_padded_rates": obs_flops["observed_padded_rates"],
        "last_200_valid_rates": last_200_mean_rates,
        "observed_mean_latent_steps": obs_flops["observed_mean_latent_steps"],
        "final_tau": [round(v, 4) for v in net.tau.detach().cpu().tolist()],
        "final_score_std": [round(v, 4) for v in net.score_std.detach().cpu().tolist()],
        "final_router_cos_init": final_cos,
        "last_window_loss": round(last_ce, 5),
        "last_200_loss": round(sum(final_200_ces) / max(len(final_200_ces), 1), 5),
        "gpus": 1,
        "gpu": torch.cuda.get_device_name(),
        "segundos": round(seconds, 1),
        "horas_gpu": round(seconds / 3600.0, 3),
        "tokens_por_s": round(tokens / max(seconds, 1e-6)),
        "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "dataset": DATASET,
        "revision": REVISION,
        "torch": torch.__version__,
    }
    (out_dir / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{recipe_name}] DONE: {json.dumps(summary)}", flush=True)
    return summary, net


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", choices=list(RECIPES), default="v3_adaptive_gain")
    ap.add_argument("--salida", type=Path, default=None)
    ap.add_argument("--microbatch", type=int, default=32)
    ap.add_argument("--pasos", type=int, default=None)
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--no-compile", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    out = args.salida or (ROOT / "resultados/latent_cot/s101")
    train_run(
        recipe_name=args.recipe,
        out_dir=out,
        steps_override=args.pasos,
        microbatch=args.microbatch,
        seed=args.semilla,
        compile_base=not args.no_compile,
        save_checkpoints=True,
    )


if __name__ == "__main__":
    main()
