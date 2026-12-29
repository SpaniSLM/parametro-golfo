#!/usr/bin/env python3
"""Entrena el baseline de Parámetro golfo con el dataset publicado.

Desde la raíz del repositorio:
  torchrun --nproc_per_node=4 baseline/train.py                  # minigolfo
  torchrun --nproc_per_node=4 baseline/train.py --etapa golfo

Guarda en cada checkpoint un modelo de Hugging Face (GPT-NeoX, misma arquitectura) que lm-eval
puede evaluar directamente. Para comparar otra arquitectura, cambia model.py y save_hf y deja igual
los datos, el orden y el presupuesto.
"""
import argparse
import contextlib
import hashlib
import inspect
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

if __package__:
    from .model import GPT, n_params
else:
    from model import GPT, n_params

ROOT = Path(__file__).resolve().parent.parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {"minigolfo": {"tokens": 500_000_000, "ficheros": 1}, "golfo": {"tokens": 2_000_000_000, "ficheros": 4}}
MODEL = {"layers": 12, "width": 768, "heads": 12, "mlp": 3072}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 128, 101
LR, BETAS, WEIGHT_DECAY, CLIP, WARMUP, FLOOR = 6e-4, (0.9, 0.95), 0.1, 1.0, 0.02, 0.1
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(stage):
    """Bloques de 1.001 tokens en el orden de entrenamiento."""
    parts = []
    for i in range(STAGES[stage]["ficheros"]):
        path = hf_hub_download(DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION)
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def lr_at(step, total):
    warm = max(int(total * WARMUP), 1)
    if step < warm:
        return LR * (step + 1) / warm
    t = (step - warm) / max(total - warm - 1, 1)
    return LR * (FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * min(t, 1))))


def build_optimizer(net):
    decay = [p for p in net.parameters() if p.dim() >= 2]
    rest = [p for p in net.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": rest, "weight_decay": 0.0}],
                             lr=LR, betas=BETAS, fused=True)


def save_hf(net, out, *, model_config=None):
    """Exporta a GPT-NeoX de Hugging Face junto con el tokenizador oficial."""
    model_config = MODEL if model_config is None else model_config
    layers, width, heads = model_config["layers"], model_config["width"], model_config["heads"]
    cfg = GPTNeoXConfig(
        vocab_size=VOCAB, hidden_size=width, num_hidden_layers=layers, num_attention_heads=heads,
        intermediate_size=model_config["mlp"], hidden_act="gelu", max_position_embeddings=CTX, use_parallel_residual=False,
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
    ap.add_argument("--variante", default="base", help="nombre de la variante para identificar la ejecución")
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--salida", type=Path, help="carpeta de salida alternativa")
    ap.add_argument("--microbatch", type=int, default=16, help="bájalo si falta memoria de GPU")
    ap.add_argument("--pasos", type=int, help="prueba corta con este número de pasos")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.variante):
        ap.error("--variante debe empezar por una letra o cifra y solo admite letras ASCII, cifras, punto, _ y -")
    if args.pasos is not None and args.pasos < 1:
        ap.error("--pasos debe ser positivo")
    if args.salida is None:
        name = f"{args.variante}-s{args.semilla}"
        if args.pasos is not None:
            name += f"-p{args.pasos}"
        args.salida = ROOT / "resultados" / "baseline" / args.etapa / name
    return args


def function_hash(fn):
    """Detecta cambios de implementación aunque los hiperparámetros sigan iguales."""
    return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()


def run_config(args, world):
    """Identifica la receta incluso si dos variantes tienen pesos de las mismas dimensiones."""
    model_source = (ROOT / "baseline" / "model.py").read_text(encoding="utf-8")
    return {
        "etapa": args.etapa, "variante": args.variante, "semilla": args.semilla, "pasos": args.pasos,
        "dataset": DATASET, "revision": REVISION, "modelo": MODEL.copy(),
        "modelo_sha256": hashlib.sha256(model_source.encode("utf-8")).hexdigest(),
        "calendario_sha256": function_hash(lr_at), "optimizador_sha256": function_hash(build_optimizer),
        "vocab": VOCAB, "contexto": CTX, "lote": BATCH, "microbatch": args.microbatch,
        "gpus": world, "compile": not args.no_compile, "lr": LR, "betas": BETAS,
        "weight_decay": WEIGHT_DECAY, "clip": CLIP, "warmup": WARMUP, "floor": FLOOR,
    }


def load_resume(path, config, total):
    if not path.exists():
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not isinstance(state.get("config"), dict):
        raise ValueError(f"{path} sin configuración. Usa la versión original del entrenador u otra --salida.")
    saved = state["config"]
    keys = config.keys() | saved.keys()
    changed = sorted(k for k in keys if k not in config or k not in saved or config[k] != saved[k])
    if state.get("total") != total:
        changed.append("total")
    if changed:
        raise ValueError(f"{path} incompatible ({', '.join(changed)}). Usa el código y el comando originales u otra --salida.")
    return state


def main():
    args = parse_args()

    world, local = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
    out = args.salida
    total = args.pasos or STAGES[args.etapa]["tokens"] // (BATCH * CTX)
    config = run_config(args, world)
    resume = out / "resume.pt"
    state = load_resume(resume, config, total)
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    main_rank = local == 0
    rows = load_rows(args.etapa)
    assert len(rows) >= total * BATCH

    torch.manual_seed(args.semilla)
    torch.set_float32_matmul_precision("high")
    net = GPT(VOCAB, context=CTX, **MODEL).cuda()
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else None
    forward = ddp or net
    if not args.no_compile:
        forward = torch.compile(forward)
    opt = build_optimizer(net)

    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
    start, elapsed = 0, 0.0
    if state is not None:
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start, elapsed = state["step"], state["elapsed"]
        del state
    cuts = {round(total * f): round(f * 100) for f in CHECKPOINTS}
    log = open(out / "log.jsonl" if main_rank else os.devnull, "a")
    t0 = mark = time.time()
    window, steps_in_window = torch.zeros((), device="cuda"), 0

    for step in range(start, total):
        batch = torch.from_numpy(rows[step * BATCH : (step + 1) * BATCH].astype(np.int64))
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total)
        opt.zero_grad(set_to_none=True)
        chunks = batch[local::world].split(args.microbatch)
        for i, chunk in enumerate(chunks):
            chunk = chunk.cuda(non_blocking=True)
            sync = ddp.no_sync() if ddp is not None and i < len(chunks) - 1 else contextlib.nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = forward(chunk[:, :-1])
                    loss = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten())
                (loss * len(chunk) / len(batch) * world).backward()
            window += loss.detach() * len(chunk) / len(batch)
        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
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
                    "lr": lr_at(step, total), "tokens_por_s": round(tps)}
            if main_rank:
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
            window, steps_in_window, mark = torch.zeros((), device="cuda"), 0, time.time()
        if done in cuts and main_rank:
            save_hf(net, out / f"ck_{cuts[done]:03d}")
            tmp = resume.with_name("resume.tmp.pt")
            torch.save({"config": config, "model": net.state_dict(), "opt": opt.state_dict(),
                        "step": done, "total": total, "elapsed": elapsed + time.time() - t0}, tmp)
            tmp.replace(resume)
            print("checkpoint", done * BATCH * CTX, flush=True)

    if main_rank:
        seconds = elapsed + time.time() - t0
        tokens, params = total * BATCH * CTX, n_params(net)
        summary = {
            "etapa": args.etapa, "variante": args.variante, "parcial": args.pasos is not None,
            "semilla": args.semilla, "parametros": params,
            "tokens": tokens, "flops_6nd": 6 * params * tokens, "gpus": world, "gpu": torch.cuda.get_device_name(),
            "segundos": round(seconds), "horas_gpu": round(seconds * world / 3600, 2),
            "tokens_por_s": round(tokens / seconds), "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "dataset": DATASET, "revision": REVISION, "torch": torch.__version__,
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(summary, flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
