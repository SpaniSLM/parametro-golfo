"""Reproduce the Quijote V6 Echo submission on a single Hopper GPU.

Training loop adapted from Quijote V5 and Pícaro (ArthurOstapenko,
b42cb26, Apache-2.0). See README.md for provenance.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import transformers

from q5_training import (SEED, enable_hopper, recover_log, require_hopper, restore, save_state, update)
from protocol import BATCH, CTX, LANGS, REVISION, SHA, TOKENIZER, VOCAB, sha256, write_json
from q5_data import TOKEN_SHA, Resident, load_rows, row_counts, vocabulary
from q5_optim import Optim5
from q6_budget import estimate, plan
from quijote6 import Quijote6, Quijote6Config


ROOT = Path(__file__).resolve().parent
MODEL_FILES = ("quijote5.py", "quijote6.py")
CODE = (*MODEL_FILES, "q5_hopper.py", "q5_optim.py", "q5_budget.py", "q5_data.py",
        "q5_training.py", "protocol.py", "q6_budget.py", "train.py", "check_quijote6.py", "check_quijote5.py")


def log_record(path, record):
    with path.open("a", encoding="utf-8") as log:
        print(json.dumps(record, allow_nan=False), file=log)


def export_hf(net, ema, path, record):
    """Keep the HF model self-contained, including the inherited V5 readout."""
    tmp = path.with_suffix(".tmp")
    if path.exists() or tmp.exists():
        raise FileExistsError(f"Check existing or interrupted export: {path}")
    if set(ema) != set(dict(net.named_parameters())):
        raise ValueError("Incomplete EMA weights")
    if (net.config.vocab_size, net.config.max_position_embeddings, net.config.eos_token_id,
            net.config.bos_token_id) != (VOCAB, CTX, 1, 0) or sha256(TOKENIZER) != TOKEN_SHA:
        raise ValueError("An export requires the original Minigolfo BPE, IDs and context")
    net.config.auto_map = {"AutoConfig": "quijote6.Quijote6Config",
                           "AutoModelForCausalLM": "quijote6.Quijote6"}
    net.save_pretrained(tmp, state_dict={**net.state_dict(), **ema}, safe_serialization=True)
    shutil.copyfile(TOKENIZER, tmp/"tokenizer.json")
    if sha256(tmp/"tokenizer.json") != TOKEN_SHA:
        raise ValueError("Exported tokenizer differs from the official bytes")
    for name in MODEL_FILES:
        shutil.copyfile(ROOT/name, tmp/name)
    write_json(tmp/"tokenizer_config.json", dict(tokenizer_class="PreTrainedTokenizerFast",
               eos_token="<eos>", bos_token="<bos>", clean_up_tokenization_spaces=False))
    write_json(tmp/"meta.json", dict(record, prefix_token_id=1, context_length=CTX, seed=SEED, ema=True,
               revision=REVISION, tokenizer_sha256=sha256(tmp/"tokenizer.json"),
               source_sha256={name: sha256(tmp/name) for name in MODEL_FILES},
               weights_sha256=sha256(tmp/"model.safetensors")))
    tmp.replace(path)


def optimizer(net, batch=BATCH):
    opt = Optim5(net, batch)
    for group in opt.adam.param_groups:
        if any(p is net.lexicon.weight for p in group["params"]):
            if len(group["params"]) != 1:
                raise ValueError("The lexical table needs its own optimizer group")
            group["weight_decay"] = .03
    return opt


def advance(net, opt, ema, data, i, horizon, batch=BATCH):
    # Key dropout to the absolute update. Restarting, validation and exports
    # cannot consume random draws belonging to a later training step.
    torch.manual_seed(SEED + i)
    return update(net, opt, ema, data, i, horizon, by_language=True, batch=batch)


def train(net, opt, ema, data, rows, langs, budget, out, stop, resume):
    state = out/"resume.pt"
    begin, elapsed = 0, 0.
    events = []

    def observe(module, inputs, outputs):
        if module.training:
            events.append(outputs[2].sum(1))

    def checkpoint(record):
        step = record["updates"]
        ck = budget["checkpoints"].get(str(step))
        if ck and not (out/ck/"meta.json").is_file():
            export_hf(net, ema, out/ck, dict(record, checkpoint=ck))

    if resume:
        begin, elapsed, last_record = restore(state, net, opt, ema, rows)
        recover_log(out/"log.jsonl", begin)
        checkpoint(last_record)
    if net.chunks is not None:
        net.chunks.register_forward_hook(observe)
    resumed_s, last, nats = elapsed, begin, 0.
    torch.cuda.synchronize()
    tick = time.perf_counter()
    for i in range(begin, stop):
        n, lr, _ = advance(net, opt, ema, data, i, budget["horizon"])
        nats = nats + n
        step = i+1
        ck = budget["checkpoints"].get(str(step))
        if not (ck or step % 50 == 0 or step in (1, 10, stop)):
            continue
        torch.cuda.synchronize()
        interval = time.perf_counter()-tick
        elapsed += interval
        lo, hi = last*BATCH, step*BATCH
        nbytes = int(data.sizes[lo:hi].sum())
        record = dict(updates=step, tokens=hi*CTX, flops=step*budget["step"],
                      train_eos=nats.item()/nbytes/math.log(2), lr=lr, train_s=elapsed,
                      tps=round((hi-lo)*CTX/interval), vram_gib=torch.cuda.max_memory_allocated()/2**30,
                      **row_counts(hi))
        if events:
            counts = torch.cat(events).cpu().numpy()
            labels = langs[lo:hi]
            record["anchor_fraction"] = {name: float(counts[labels == k].mean()/CTX)
                                         for k, name in enumerate(LANGS) if np.any(labels == k)}
            events.clear()
        print(json.dumps(record, allow_nan=False), flush=True)
        log_record(out/"log.jsonl", record)
        if ck or step == stop or step % 1000 == 0:
            net.zero_grad(set_to_none=True)
            digest = hashlib.sha256(rows[:hi]).hexdigest()
            record["ids_sha256"] = digest
            save_state(state, net, opt, ema, step, elapsed, digest, record)
            checkpoint(record)
        last, nats, tick = step, 0., time.perf_counter()
    return dict(start=begin, end=stop, train_s=elapsed-resumed_s, cumulative_s=elapsed)


def summary(out, cfg, session):
    """Provide the standard Minigolfo metadata for preparar_envio.py."""
    budget = cfg["budget"]
    step = session["end"]
    records = [json.loads(line) for line in (out/"log.jsonl").read_bytes().splitlines()]
    last = records[-1]
    if last["updates"] != step or last["tokens"] != step*BATCH*CTX or last["flops"] != step*budget["step"]:
        raise ValueError("Inconsistent final training log")
    full = step == budget["horizon"]
    if full and not all((out/ck/"meta.json").is_file() for ck in budget["checkpoints"].values()):
        raise ValueError("Missing EMA exports")
    seconds = session["cumulative_s"]
    write_json(out/"resumen.json", dict(etapa="minigolfo", parcial=not full, semilla=SEED, revision=REVISION,
               escala=cfg["variant"], expertos=cfg["experts"], parametros=budget["parameters"],
               activos=budget["active"], tokens=last["tokens"], pasos=step, flops=last["flops"],
               flops_6nd_activo=step*budget["flops_6nd_active"], gpu=cfg["gpu"], horas_gpu=seconds/3600,
               tokens_por_s=round(last["tokens"]/seconds),
               vram_max_gb=max(r["vram_gib"] for r in records)*2**30/1e9,
               filas_distintas=last["distinct_rows"], filas_repetidas=last["repeated_rows"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--micro", type=int, choices=(16, 32, 64, 128), default=64)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, help="Absolute stop, preserving the full schedule")
    args = parser.parse_args()
    config = Quijote6Config(num_hidden_layers=18, hierarchy="echo")
    budget = plan(config)
    tag = "quijote-v6-18-echo"
    if args.plan:
        if args.resume or args.out or args.steps is not None:
            parser.error("Use --plan alone")
        print(json.dumps(dict(variant=tag, budget=budget), indent=2))
        return
    steps = args.steps if args.steps is not None else budget["horizon"]
    if not args.out or not 1 <= steps <= budget["horizon"]:
        parser.error("Specify --out and keep the stop inside the training budget")
    gpu = require_hopper()
    import triton
    from check_quijote6 import check_hopper
    setup = time.perf_counter()
    keys, sizes = vocabulary()
    meta = dict(variant=tag, seed=SEED, depth=config.num_hidden_layers, hierarchy=config.hierarchy,
                experts=config.experts,
                lex_dropout=config.lex_dropout, residual_dropout=config.residual_dropout,
                boundary_weight=config.boundary_weight, language_balance=True,
                revision=REVISION, tokenizer=TOKEN_SHA, parquet_sha256=SHA,
                keys_sha256=hashlib.sha256(keys.numpy()).hexdigest(),
                batch=BATCH, micro=args.micro, budget=budget, gpu=gpu, torch=str(torch.__version__),
                cuda=torch.version.cuda, triton=triton.__version__, transformers=transformers.__version__,
                allocator=os.environ.get("PYTORCH_ALLOC_CONF", os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")),
                code={name: sha256(ROOT/name) for name in CODE})
    cfg = args.out/"config.json"
    if args.resume:
        if json.loads(cfg.read_bytes()) != meta:
            raise ValueError("Resume requires identical mode, data, recipe, code and environment")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(cfg, meta)
    if shutil.disk_usage(args.out).free < 56*budget["parameters"] + 5*2**30:
        raise OSError("Insufficient space for data, snapshots and exports")
    check_hopper()
    torch.manual_seed(SEED)
    rows, langs, wiki = load_rows(steps*BATCH)
    data = Resident(rows, langs, wiki, sizes, args.micro, "cuda")
    net = Quijote6(config).cuda()
    net.keys.copy_(keys)
    if estimate(net) != budget:
        raise ValueError("Model cost differs from plan")
    enable_hopper(net, compile_blocks=False)
    opt = optimizer(net)
    ema = {k: p.detach().clone() for k, p in net.named_parameters()}
    torch.cuda.synchronize()
    load_s = time.perf_counter()-setup
    session = train(net, opt, ema, data, rows, langs, budget, args.out, steps, args.resume)
    summary(args.out, meta, session)
    log_record(args.out/"sessions.jsonl", dict(session, setup_s=load_s, total_s=time.perf_counter()-setup))


if __name__ == "__main__":
    main()
