#!/usr/bin/env python3
"""Entrena el baseline de Parámetro golfo con el dataset publicado.

Desde la raíz del repositorio:
  torchrun --nproc_per_node=4 baseline/train_optimizers.py                  # minigolfo
  torchrun --nproc_per_node=4 baseline/train_optimizers.py --etapa golfo

Guarda en cada checkpoint un modelo de Hugging Face (GPT-NeoX, misma arquitectura) que lm-eval
puede evaluar directamente. Para comparar otra arquitectura, cambia model.py y save_hf y deja igual
los datos, el orden y el presupuesto.
"""
import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

from model import GPT, n_params
from optimizers import build_optimizers

ROOT = Path(__file__).resolve().parent.parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {"minigolfo": {"tokens": 500_000_000, "flops": 3 * 10**17},
          "golfo": {"tokens": 2_000_000_000, "flops": 12 * 10**17}}
MODELS = {"baseline": {"layers": 12, "width": 768, "heads": 12, "mlp": 3072},
          "1b": {"layers": 19, "width": 2048, "heads": 32, "mlp": 8192}}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 128, 101
LR, BETAS, WEIGHT_DECAY, CLIP, WARMUP, FLOOR = 6e-4, (0.9, 0.95), 0.1, 1.0, 0.02, 0.1
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(count):
    """Bloques de 1.001 tokens en el orden de entrenamiento."""
    parts = []
    for i in range(4):
        path = hf_hub_download(DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION)
        col = pq.read_table(path, columns=["tokens"]).column("tokens").slice(0, count).combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
        count -= len(parts[-1])
        if count == 0:
            break
    if count:
        raise ValueError("faltan filas en el dataset")
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def lr_at(step, total, peak=LR):
    warm = max(int(total * WARMUP), 1)
    if step < warm:
        return peak * (step + 1) / warm
    t = (step - warm) / max(total - warm - 1, 1)
    return peak * (FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * min(t, 1))))


def save_hf(net, out, model):
    """Exporta a GPT-NeoX de Hugging Face junto con el tokenizador oficial."""
    layers, width, heads = model["layers"], model["width"], model["heads"]
    cfg = GPTNeoXConfig(
        vocab_size=VOCAB, hidden_size=width, num_hidden_layers=layers, num_attention_heads=heads,
        intermediate_size=model["mlp"], hidden_act="gelu", max_position_embeddings=CTX, use_parallel_residual=False,
        tie_word_embeddings=True, rope_theta=10000.0, rotary_pct=1.0, attention_bias=True, layer_norm_eps=1e-5,
        attention_dropout=0.0, hidden_dropout=0.0, bos_token_id=0, eos_token_id=1)
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    new = {"gpt_neox.embed_in.weight": sd["emb.weight"], "gpt_neox.final_layer_norm.weight": sd["ln.weight"],
           "gpt_neox.final_layer_norm.bias": sd["ln.bias"]}
    for i in range(layers):
        a, b = f"blocks.{i}.", f"gpt_neox.layers.{i}."
        for src, dst in [("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm"), ("proj", "attention.dense"),
                         ("up", "mlp.dense_h_to_4h"), ("down", "mlp.dense_4h_to_h")]:
            for p in ("weight", "bias"):
                new[f"{b}{dst}.{p}"] = sd[f"{a}{src}.{p}"]
        for p in ("weight", "bias"):  # aquí el orden es [q|k|v] y GPT-NeoX lo quiere por cabeza
            t = sd[f"{a}qkv.{p}"]
            t = t.reshape(3, heads, width // heads, *t.shape[1:]).transpose(0, 1).reshape(t.shape)
            new[f"{b}attention.query_key_value.{p}"] = t.contiguous()
    hf = GPTNeoXForCausalLM(cfg)
    missing, unexpected = hf.load_state_dict(new, strict=False)
    hf.tie_weights()
    assert not unexpected and set(missing) <= {"embed_out.weight", "lm_head.weight"}, (missing, unexpected)
    hf.save_pretrained(out)
    tok = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    PreTrainedTokenizerFast(tokenizer_file=str(tok), bos_token="<bos>", eos_token="<eos>",
                            clean_up_tokenization_spaces=False).save_pretrained(out)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--modelo", choices=MODELS, default="baseline")
    ap.add_argument("--optimizador", choices=["adamw", "muon", "normuon"], default="adamw",
                    help="muon y normuon usan AdamW auxiliar")
    ap.add_argument("--lr", type=float, help="LR máximo (6e-4 en baseline, 3e-4 en 1b)")
    ap.add_argument("--lr-matriz", type=float, help="LR máximo de Muon/NorMuon antes del ajuste RMS (por defecto --lr)")
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--microbatch", type=int, help="por GPU (16 en baseline, 1 en 1b)")
    ap.add_argument("--pasos", type=int, help="prueba corta con este número de pasos")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--plan", action="store_true", help="muestra la configuración sin descargar datos ni entrenar")
    args = ap.parse_args(argv)
    if args.lr is None:
        args.lr = LR if args.modelo == "baseline" else 3e-4
    if args.lr_matriz is not None and args.optimizador == "adamw":
        ap.error("--lr-matriz requiere muon o normuon")
    if any(not math.isfinite(x) or x <= 0 for x in (args.lr, args.lr_matriz) if x is not None):
        ap.error("el learning rate debe ser positivo y finito")
    if args.microbatch is None:
        args.microbatch = 16 if args.modelo == "baseline" else 1
    if args.microbatch <= 0:
        ap.error("--microbatch debe ser positivo")
    if args.salida is None:
        name = f"{args.modelo}-{args.etapa}-{args.optimizador}-{args.semilla}"
        if (args.modelo == "baseline" and args.optimizador == "adamw"
                and args.semilla == SEED and args.lr == LR):
            name = "baseline"
        if args.pasos is not None:
            name += f"-prueba-{args.pasos}"
        args.salida = ROOT / "resultados" / name
    return args


def training_plan(args):
    model, stage = MODELS[args.modelo], STAGES[args.etapa]
    with torch.device("meta"):
        params = n_params(GPT(VOCAB, context=CTX, **model))
    limit = min(stage["tokens"], stage["flops"] // (6 * params)) // (BATCH * CTX)
    total = limit if args.pasos is None else args.pasos
    if not 1 <= total <= limit:
        raise ValueError(f"--pasos debe estar entre 1 y {limit} para este modelo y etapa")
    tokens = total * BATCH * CTX
    # En pruebas de muy pocos pasos, conservar el último corte de cada paso.
    cuts = {round(total * f): f"ck_{round(f * 100):03d}" for f in CHECKPOINTS if round(total * f)}
    opt = dict(lr=args.lr, betas=BETAS, weight_decay=WEIGHT_DECAY)
    if args.optimizador != "adamw":
        opt["matrix"] = dict(lr=args.lr_matriz or args.lr, momentum=0.95, ns_steps=5,
                             beta2=0.95 if args.optimizador == "normuon" else None)
    return {
        "etapa": args.etapa, "parcial": args.pasos is not None, "semilla": args.semilla,
        "modelo": args.modelo, "arquitectura": model, "parametros": params, "parametros_activos": params,
        "pasos": total, "tokens": tokens, "flops_6nd": 6 * params * tokens,
        "checkpoints": {name: step for step, name in cuts.items()},
        "batch": BATCH, "contexto": CTX, "optimizador": args.optimizador, "optim": opt,
        "warmup": WARMUP, "floor": FLOOR, "clip": CLIP, "dataset": DATASET, "revision": REVISION,
    }


def restore(state, plan, net, opts):
    if "plan" not in state:
        # Formato original del baseline, que solo guardaba el total de pasos.
        if (plan["modelo"] != "baseline" or plan["optimizador"] != "adamw" or
                plan["semilla"] != SEED or plan["optim"]["lr"] != LR or state["total"] != plan["pasos"]):
            raise ValueError("resume.pt del baseline incompatible, usa otra carpeta")
        saved = {"adamw": state["opt"]}
    else:
        if state["plan"] != plan:
            raise ValueError("resume.pt de otra configuración, usa otra carpeta")
        saved = state["optimizers"]
    net.load_state_dict(state["model"])
    for key, opt in opts.items():
        opt.load_state_dict(saved[key])


def main():
    args = parse_args()
    plan = training_plan(args)
    if args.plan:
        print(json.dumps({**plan, "microbatch": args.microbatch, "salida": str(args.salida)}, indent=2))
        return

    world, local = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    # DDP replica parámetros, gradientes y al menos un momento FP32 por GPU.
    minimum = plan["parametros"] * (16 if args.optimizador == "adamw" else 12)
    if minimum > torch.cuda.get_device_properties(local).total_memory:
        raise SystemExit(f"Se necesitan al menos {minimum / 2**30:.1f} GiB por GPU sin contar activaciones.")
    if world > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    main_rank = rank == 0
    total = plan["pasos"]
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    plan["precision"] = "bf16" if bf16 else "fp32"

    torch.manual_seed(args.semilla)
    torch.set_float32_matmul_precision("high")
    net = GPT(VOCAB, context=CTX, **plan["arquitectura"]).cuda()
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else None
    forward = ddp or net
    if not args.no_compile:
        forward = torch.compile(forward)
    opts = build_optimizers(net, **plan["optim"])
    peaks = {key: opt.param_groups[0]["lr"] for key, opt in opts.items()}

    out = args.salida
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
    start, elapsed, resume = 0, 0.0, out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        restore(state, plan, net, opts)
        start, elapsed = state["step"], state["elapsed"]
        del state
    if start == total:
        print("Ejecución ya completada", out)
        if world > 1:
            dist.destroy_process_group()
        return
    if main_rank:
        (out / "config.json").write_text(json.dumps(plan, indent=2) + "\n")
    rows = load_rows(total * BATCH)
    cuts = {step: name for name, step in plan["checkpoints"].items()}
    log = open(out / "log.jsonl" if main_rank else os.devnull, "a")
    t0 = mark = time.time()
    window, steps_in_window = torch.zeros((), device="cuda"), 0

    for step in range(start, total):
        batch = torch.from_numpy(rows[step * BATCH : (step + 1) * BATCH].astype(np.int64))
        for key, opt in opts.items():
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, peaks[key])
            opt.zero_grad(set_to_none=True)
        chunks = batch[rank::world].split(args.microbatch)
        for i, chunk in enumerate(chunks):
            chunk = chunk.cuda(non_blocking=True)
            sync = ddp.no_sync() if ddp is not None and i < len(chunks) - 1 else contextlib.nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    logits = forward(chunk[:, :-1])
                    loss = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten())
                (loss * len(chunk) / len(batch) * world).backward()
            window += loss.detach() * len(chunk) / len(batch)
        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        for opt in opts.values():
            opt.step()

        done, steps_in_window = step + 1, steps_in_window + 1
        if done % 25 == 0 or done == total:
            mean = window.clone()
            if world > 1:
                dist.all_reduce(mean)
            mean = mean.item() / steps_in_window
            if not math.isfinite(mean):
                raise RuntimeError(f"pérdida no finita en el paso {done}")
            tps = steps_in_window * BATCH * CTX / (time.time() - mark)
            line = {"paso": done, "tokens": done * BATCH * CTX, "perdida": round(mean, 4),
                    "lr": opts["adamw"].param_groups[0]["lr"], "tokens_por_s": round(tps)}
            if "matrix" in opts:
                line["lr_matriz"] = opts["matrix"].param_groups[0]["lr"]
            if main_rank:
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
            window, steps_in_window, mark = torch.zeros((), device="cuda"), 0, time.time()
        if done in cuts and main_rank:
            save_hf(net, out / cuts[done], plan["arquitectura"])
            torch.save({"model": net.state_dict(), "optimizers": {k: o.state_dict() for k, o in opts.items()},
                        "plan": plan, "step": done,
                        "elapsed": elapsed + time.time() - t0}, resume)
            print("checkpoint", done * BATCH * CTX, flush=True)

    if main_rank:
        seconds = elapsed + time.time() - t0
        summary = {
            **plan, "microbatch": args.microbatch, "gpus": world, "gpu": torch.cuda.get_device_name(),
            "segundos": round(seconds), "horas_gpu": round(seconds * world / 3600, 2),
            "tokens_por_s": round(plan["tokens"] / seconds), "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "torch": torch.__version__,
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(summary, flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
