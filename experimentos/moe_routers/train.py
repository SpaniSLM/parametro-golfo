#!/usr/bin/env python3
"""Entrenador para ablaciones controladas de routers MoE (R0–R4) en Parámetro Minigolfo.

Reglas respetadas estrictamente:
- Dataset oficial rubenfb23/parametro-golfo-train @ afaac338583a34e7437504a26f2bfb12f7424285
- Máximo las primeras 500.000 filas distintas en orden secuencial (sin barajar), con wrap-around
  y conteo explícito de filas_repetidas si se supera 1 época.
- Contexto fijo T=1000, tokenizador oficial SpanisLM-16k, exportación HF autocontenida.
"""
from __future__ import annotations

import argparse
import json
import math
import os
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

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from configuration_moe_router import PRESETS, ROUTER_TYPES, make_config  # noqa: E402
from modeling_moe_router import MoERouterForCausalLM, count_parameters  # noqa: E402
from optim import build_optimizers  # noqa: E402

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
MAX_DISTINCT_ROWS = 500_000
CTX = 1000
MINIGOLFO_BUDGET = 2.93e17  # Margen de seguridad bajo 3.00e17


def load_minigolfo_rows(cache_dir: Path | None = None) -> np.ndarray:
    """Carga las 500.000 filas de shard 0 en orden exacto (cacheado en .npy mmap si existe)."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        npy_path = cache_dir / "minigolfo_shard0_500k.npy"
        if npy_path.exists():
            arr = np.load(npy_path, mmap_mode="r")
            assert arr.shape == (MAX_DISTINCT_ROWS, CTX + 1), arr.shape
            return arr
    path = hf_hub_download(
        DATASET,
        "data/train-00000-of-00004.parquet",
        repo_type="dataset",
        revision=REVISION,
    )
    col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
    arr = col.flatten().to_numpy().reshape(-1, CTX + 1)[:MAX_DISTINCT_ROWS].astype(np.uint16, copy=False)
    if cache_dir is not None:
        np.save(cache_dir / "minigolfo_shard0_500k.npy", arr)
        return np.load(cache_dir / "minigolfo_shard0_500k.npy", mmap_mode="r")
    return arr


def get_batch_rows(rows: np.ndarray, start_row: int, batch_size: int) -> np.ndarray:
    """Lee batch_size filas secuenciales con wrap-around estricto sobre 500.000 filas."""
    n = len(rows)
    s = start_row % n
    if s + batch_size <= n:
        return rows[s : s + batch_size]
    first = rows[s:]
    rest = rows[: (s + batch_size) - n]
    return np.concatenate([first, rest], axis=0)


def wsd_lr_scale(step: int, total: int, warmup_frac: float = 0.03, cooldown_frac: float = 0.25, floor: float = 0.05) -> float:
    warm = max(int(total * warmup_frac), 1)
    cool_start = total - max(int(total * cooldown_frac), 1)
    if step < warm:
        return (step + 1) / warm
    if step < cool_start:
        return 1.0
    t = min(1.0, (step - cool_start) / max(total - cool_start - 1, 1))
    # Decaimiento 1 - sqrt(t)
    return floor + (1.0 - floor) * (1.0 - math.sqrt(t))


def save_hf_checkpoint(model: MoERouterForCausalLM, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Limpiar prefijos ._orig_mod. introducidos por torch.compile en submódulos
    clean_sd = {k.replace("._orig_mod.", "."): v.detach().cpu() for k, v in model.state_dict().items()}
    model.save_pretrained(out_dir, state_dict=clean_sd)
    # Copiar código para trust_remote_code=True autocontenido
    for fname in ("configuration_moe_router.py", "modeling_moe_router.py"):
        shutil.copy2(EXP_DIR / fname, out_dir / fname)
    tok = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    PreTrainedTokenizerFast(
        tokenizer_file=str(tok),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out_dir)


def run_eval_bpb(ckpt_dir: Path, eval_out: Path, batch_size: str = "auto") -> dict | None:
    """Evalúa un checkpoint con el examen oficial spanislm_bpb_heldout v1.2."""
    eval_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={ckpt_dir},prefix_token_id=1,trust_remote_code=True,dtype=float32",
        "--tasks", "spanislm_bpb_heldout",
        "--include_path", str(ROOT / "evals/bpb_heldout/tasks"),
        "--batch_size", str(batch_size),
        "--output_path", str(eval_out),
    ]
    print("[EVAL]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    agg_cmd = [sys.executable, str(ROOT / "evals/bpb_heldout/tools/bpb_ponderado.py"), str(eval_out)]
    res = subprocess.run(agg_cmd, capture_output=True, text=True, check=True)
    print(res.stdout, flush=True)
    # Guardar texto del agregador
    (eval_out / "bpb_ponderado.txt").write_text(res.stdout, encoding="utf-8")
    return {"stdout": res.stdout}


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="M")
    ap.add_argument("--router", choices=list(ROUTER_TYPES), default="r0_baseline")
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--pasos", type=int, default=None, help="Número exacto de pasos (si None, presupuesto 2.93e17)")
    ap.add_argument("--budget-frac", type=float, default=1.0, help="Fracción del presupuesto Minigolfo (p. ej. 0.20 para piloto)")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/pg_cache"))
    ap.add_argument("--muon-lr", type=float, default=0.015)
    ap.add_argument("--emb-lr", type=float, default=0.003)
    ap.add_argument("--router-lr", type=float, default=0.0015)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-doc-mask", action="store_true")
    ap.add_argument("--eval-final", action="store_true", help="Evaluar ck_100 automáticamente con lm_eval al terminar")
    ap.add_argument("--eval-all-cuts", action="store_true", help="Guardar y evaluar 5 cortes (10,25,50,75,100%)")
    ap.add_argument("--eval-batch", type=str, default="16")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--resume", action="store_true", help="Reanudar desde salida/train_state.pt si existe")
    ap.add_argument("--state-every", type=int, default=0, help="Guardar estado reanudable cada N pasos (además de cada corte)")
    return ap.parse_args(argv)


def save_train_state(
    out_dir: Path,
    model: MoERouterForCausalLM,
    opt,
    step: int,
    elapsed: float,
    diag_history: list,
    meta_check: dict,
) -> None:
    clean_sd = {k.replace("._orig_mod.", "."): v.detach().cpu() for k, v in model.state_dict().items()}
    state = {
        "step": step,
        "elapsed": elapsed,
        "diag_history": diag_history,
        "meta_check": meta_check,
        "model": clean_sd,
        "opt": opt.state_dict(),
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp_path = out_dir / "train_state.pt.tmp"
    final_path = out_dir / "train_state.pt"
    torch.save(state, tmp_path)
    os.replace(tmp_path, final_path)


def main(argv=None, on_checkpoint=None):
    args = parse_args(argv)
    assert args.batch % args.microbatch == 0, "batch debe ser múltiplo de microbatch"

    torch.manual_seed(args.semilla)
    torch.cuda.manual_seed_all(args.semilla)
    torch.set_float32_matmul_precision("high")

    cfg = make_config(args.preset, args.router, doc_mask=not args.no_doc_mask)
    model = MoERouterForCausalLM(cfg).cuda()
    p_info = count_parameters(model)

    # Cálculo exacto de pasos para presupuesto iso-FLOPs
    if args.pasos is not None:
        total_steps = args.pasos
    else:
        target_flops = MINIGOLFO_BUDGET * args.budget_frac
        target_tokens = target_flops / (6.0 * p_info["active"])
        total_steps = max(1, int(target_tokens // (args.batch * CTX)))

    total_tokens = total_steps * args.batch * CTX
    total_rows = total_steps * args.batch
    repeated_rows = max(0, total_rows - MAX_DISTINCT_ROWS)
    flops_6nd = 6 * p_info["active"] * total_tokens

    args.salida.mkdir(parents=True, exist_ok=True)
    meta = {
        "preset": args.preset,
        "router": args.router,
        "semilla": args.semilla,
        "params": p_info,
        "batch": args.batch,
        "microbatch": args.microbatch,
        "total_steps": total_steps,
        "total_tokens": total_tokens,
        "total_rows": total_rows,
        "repeated_rows": repeated_rows,
        "epochs": round(total_rows / MAX_DISTINCT_ROWS, 4),
        "flops_6nd": flops_6nd,
        "config": cfg.to_dict(),
    }
    (args.salida / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("[META]", json.dumps({k: v for k, v in meta.items() if k != "config"}), flush=True)

    rows = load_minigolfo_rows(args.cache_dir)
    opt = build_optimizers(model, muon_lr=args.muon_lr, emb_lr=args.emb_lr, router_lr=args.router_lr)

    meta_check = {
        "preset": args.preset,
        "router": args.router,
        "semilla": args.semilla,
        "batch": args.batch,
        "total_steps": total_steps,
    }
    start_step = 0
    elapsed_prev = 0.0
    diag_history = []
    state_path = args.salida / "train_state.pt"
    log_path = args.salida / "log.jsonl"

    if args.resume and state_path.exists():
        ckpt = torch.load(state_path, map_location="cpu", weights_only=False)
        assert ckpt.get("meta_check") == meta_check, f"Estado incompatible: {ckpt.get('meta_check')} != {meta_check}"
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt["step"])
        elapsed_prev = float(ckpt.get("elapsed", 0.0))
        diag_history = list(ckpt.get("diag_history", []))
        if ckpt.get("rng_cpu") is not None:
            torch.set_rng_state(ckpt["rng_cpu"])
        if ckpt.get("rng_cuda") is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
            except Exception as exc:
                print(f"[RESUME] Aviso RNG CUDA no restaurado ({exc})", flush=True)
        # Limpiar líneas de log posteriores a start_step si las hubiera
        if log_path.exists():
            kept = []
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if int(rec.get("paso", 0)) <= start_step:
                        kept.append(line)
                except Exception:
                    pass
            log_path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
        print(f"[RESUME] Reanudando desde paso {start_step}/{total_steps} (elapsed_prev={elapsed_prev:.1f}s)", flush=True)

    # Compilar atención y RMSNorm (evita graph-breaks por longitudes dinámicas del grouped_mm MoE)
    if not args.no_compile and start_step < total_steps:
        for blk in model.layers:
            blk.attn = torch.compile(blk.attn)
            blk.ln1 = torch.compile(blk.ln1)
            blk.ln2 = torch.compile(blk.ln2)
    forward_model = model

    cuts = {round(total_steps * f): round(f * 100) for f in (0.10, 0.25, 0.50, 0.75, 1.00)} if args.eval_all_cuts else {total_steps: 100}

    log_fp = open(log_path, "a" if (args.resume and start_step > 0) else "w", encoding="utf-8")

    t0 = mark = time.time()
    loss_acc = 0.0
    aux_acc = 0.0
    win_steps = 0
    grad_accum = args.batch // args.microbatch

    model.train()
    is_r9_ternary = args.router == "r9_ternary_experts_null"
    cooldown_start = int(total_steps * 0.75)
    for step in range(start_step, total_steps):
        lr_scale = wsd_lr_scale(step, total_steps)
        opt.set_lr_scale(lr_scale)
        if is_r9_ternary:
            # Receta ganadora H1 (#171): Continual QAPT (20%->24%) + wd=0 en cooldown
            frac = step / float(max(1, total_steps))
            if frac < cfg.qapt_start_frac:
                q_lam = 0.0
            elif frac < cfg.qapt_start_frac + cfg.qapt_ramp_frac:
                q_lam = (frac - cfg.qapt_start_frac) / max(cfg.qapt_ramp_frac, 1e-6)
            else:
                q_lam = 1.0
            model.set_qapt_lambda(q_lam)
            if step >= cooldown_start:
                for g in opt.muon.param_groups:
                    g["weight_decay"] = 0.0
        opt.zero_grad(set_to_none=True)

        batch_np = get_batch_rows(rows, step * args.batch, args.batch)
        batch_t = torch.from_numpy(batch_np.astype(np.int64))

        step_ce = 0.0
        step_aux = 0.0
        want_diag = ((step + 1) % args.log_every == 0) or ((step + 1) == total_steps) or (step == 0)
        for mb in range(grad_accum):
            model.set_capture_diag(want_diag and mb == grad_accum - 1)
            chunk = batch_t[mb * args.microbatch : (mb + 1) * args.microbatch].cuda(non_blocking=True)
            inp = chunk[:, :-1]
            tgt = chunk[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = forward_model(input_ids=inp)
                logits_f = out.logits.float()
                ce = F.cross_entropy(logits_f.reshape(-1, cfg.vocab_size), tgt.reshape(-1))
                aux = model.last_aux_loss
                loss = ce + aux
                if cfg.z_loss_coef > 0.0:
                    lse = torch.logsumexp(logits_f, dim=-1)
                    loss = loss + cfg.z_loss_coef * lse.pow(2).mean()
            (loss / grad_accum).backward()
            step_ce += float(ce.detach().item()) / grad_accum
            step_aux += float(aux.detach().item()) / grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip).item())
        opt.step()

        loss_acc += step_ce
        aux_acc += step_aux
        win_steps += 1
        done = step + 1

        if done % args.log_every == 0 or done == total_steps or done == 1:
            dt = max(time.time() - mark, 1e-6)
            mean_ce = loss_acc / win_steps
            mean_aux = aux_acc / win_steps
            if not math.isfinite(mean_ce):
                raise RuntimeError(f"Pérdida no finita en paso {done}: ce={mean_ce}, aux={mean_aux}")
            tps = win_steps * args.batch * CTX / dt
            rdiag = model.collect_router_diagnostics()
            rec = {
                "paso": done,
                "tokens": done * args.batch * CTX,
                "ce": round(mean_ce, 4),
                "aux": round(mean_aux, 5),
                "lr_scale": round(lr_scale, 4),
                "grad_norm": round(grad_norm, 4),
                "tok_s": round(tps),
                "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "k_mean": rdiag.get("mean_k_mean", 0.0),
                "k_std": rdiag.get("mean_k_std", 0.0),
                "load_cv": rdiag.get("mean_load_cv", 0.0),
                "dead": rdiag.get("total_dead_experts", 0),
                "ent": rdiag.get("mean_entropy", 0.0),
                "max_w": rdiag.get("max_w_global", 0.0),
                "jacc": rdiag.get("layer_jaccard", 0.0),
            }
            print(json.dumps(rec), file=log_fp, flush=True)
            print(rec, flush=True)
            if done % (args.log_every * 5) == 0 or done == total_steps:
                diag_history.append({"paso": done, **rdiag})
            loss_acc = 0.0
            aux_acc = 0.0
            win_steps = 0
            mark = time.time()

        if done in cuts:
            pct = cuts[done]
            ck_dir = args.salida / f"ck_{pct:03d}"
            model.eval()
            save_hf_checkpoint(model, ck_dir)
            print(f"[CKPT] Guardado {ck_dir} (paso {done}, {done * args.batch * CTX / 1e6:.1f}M tok)", flush=True)
            if args.resume or args.state_every > 0:
                save_train_state(args.salida, model, opt, done, elapsed_prev + (time.time() - t0), diag_history, meta_check)
            if on_checkpoint is not None:
                on_checkpoint()
            model.train()
        elif args.state_every > 0 and done % args.state_every == 0:
            save_train_state(args.salida, model, opt, done, elapsed_prev + (time.time() - t0), diag_history, meta_check)
            print(f"[STATE] Guardado estado reanudable en paso {done}", flush=True)
            if on_checkpoint is not None:
                on_checkpoint()

    elapsed = elapsed_prev + (time.time() - t0) if start_step < total_steps else elapsed_prev
    log_fp.close()

    # Guardar diagnósticos completos del router
    (args.salida / "router_diag.json").write_text(json.dumps(diag_history, indent=2) + "\n", encoding="utf-8")
    if on_checkpoint is not None:
        on_checkpoint()

    # Evaluación oficial automática si se pidió
    eval_summary = {}
    if args.eval_final or args.eval_all_cuts:
        # Liberar VRAM de optimizador antes de lm_eval FP32
        del opt
        del forward_model
        del model
        torch.cuda.empty_cache()
        eval_cuts = sorted(cuts.values()) if args.eval_all_cuts else [100]
        for pct in eval_cuts:
            ck_dir = args.salida / f"ck_{pct:03d}"
            ev_dir = args.salida / "eval" / f"ck_{pct:03d}"
            bpb_txt = ev_dir / "bpb_ponderado.txt"
            if args.resume and bpb_txt.exists() and bpb_txt.read_text(encoding="utf-8").strip():
                stdout = bpb_txt.read_text(encoding="utf-8")
                print(f"[EVAL-SKIP] Reutilizando evaluación existente para ck_{pct:03d}:\n{stdout}", flush=True)
                eval_summary[f"ck_{pct:03d}"] = stdout
            else:
                res = run_eval_bpb(ck_dir, ev_dir, batch_size=args.eval_batch)
                eval_summary[f"ck_{pct:03d}"] = res["stdout"] if res else None
                if on_checkpoint is not None:
                    on_checkpoint()

    summary = {
        "preset": args.preset,
        "router": args.router,
        "semilla": args.semilla,
        "params": p_info,
        "total_steps": total_steps,
        "total_tokens": total_tokens,
        "repeated_rows": repeated_rows,
        "flops_6nd": flops_6nd,
        "gpu": torch.cuda.get_device_name(0),
        "segundos": round(elapsed, 1),
        "horas_gpu": round(elapsed / 3600.0, 4),
        "tok_s_medio": round(total_tokens / max(elapsed, 1e-6)),
        "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "final_diag": diag_history[-1] if diag_history else {},
        "eval_summary": eval_summary,
    }
    (args.salida / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if on_checkpoint is not None:
        on_checkpoint()
    print("[DONE]", json.dumps({k: v for k, v in summary.items() if k != "eval_summary"}), flush=True)


if __name__ == "__main__":
    main()
