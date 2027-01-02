"""Plan or train Quijote V5 Large on one Hopper GPU.

Based on Pícaro's training utilities (ArthurOstapenko, b42cb26, Apache-2.0).
This driver fixes the V5 architecture, schedule, data prefix and EMA exports.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers

from protocol import BATCH, CTX, REVISION, ROOT, SHA, TOKENIZER, sha256, write_json
from q5_budget import configuration, estimate, plan
from q5_data import TOKEN_SHA, Resident, load_rows, row_counts, vocabulary
from q5_optim import Optim5
from q5_training import SEED, enable_hopper, export_hf, recover_log, require_hopper, restore, save_state, update
from quijote5 import Quijote5


EVALUATOR = ROOT / "evals/bpb_heldout/tools/evaluar_ejecucion.py"
EVALUATOR_SHA = "5b46edc445e3fc0debc608b8d950632797f60a64d2934f47f212c9a05753eda4"


def evaluate(out, budget):
    """Run the pinned evaluator in a separate process. Scores never feed back into training."""
    ready = [ck for ck in budget["checkpoints"].values() if (out/ck/"meta.json").is_file()]
    if not ready:
        return
    torch.cuda.empty_cache()
    subprocess.run([sys.executable, "-u", str(EVALUATOR), str(out), "--salida", str(out/"eval"),
                    "--device", "cuda:0", "--batch-size", "4", "--model-args-extra",
                    "trust_remote_code=True,dtype=float32", "--cortes", *ready], check=True)


def log_record(path, record):
    with path.open("a", encoding="utf-8") as log:
        print(json.dumps(record, allow_nan=False), file=log)


def train(net, opt, ema, data, rows, args, budget):
    out, stop = args.out, args.steps
    state = out/"resume.pt"
    begin, elapsed = 0, 0.
    if args.resume:
        begin, elapsed, last_record = restore(state, net, opt, ema, rows)
        recover_log(out/"log.jsonl", begin)
        # A snapshot can outlive an interruption during the corresponding export.
        ck = budget["checkpoints"].get(str(begin))
        if ck and not (out/ck).exists():
            digest = hashlib.sha256(rows[:begin*BATCH]).hexdigest()
            export_hf(net, ema, TOKENIZER, out/ck, dict(last_record, checkpoint=ck, ids_sha256=digest))
        if ck and args.evaluate:
            evaluate(out, budget)
    resumed_s = elapsed
    torch.cuda.synchronize()
    tick = time.perf_counter()
    last, nats = begin, 0.
    for i in range(begin, stop):
        n, lr, _ = update(net, opt, ema, data, i, budget["horizon"], by_language=False)
        nats = nats + n
        step = i+1
        ck = budget["checkpoints"].get(str(step))
        if not (ck or step % 50 == 0 or step in (1, 10, stop)):
            continue
        torch.cuda.synchronize()
        interval = time.perf_counter()-tick
        elapsed += interval
        nbytes = data.sizes[last*BATCH:step*BATCH].sum()
        record = dict(updates=step, tokens=step*BATCH*CTX, flops=step*budget["step"],
                      train_eos=nats.item()/int(nbytes)/math.log(2), lr=lr, train_s=elapsed,
                      tps=round((step-last)*BATCH*CTX/interval),
                      vram_gib=torch.cuda.max_memory_allocated()/2**30, **row_counts(step*BATCH))
        print(json.dumps(record, allow_nan=False), flush=True)
        log_record(out/"log.jsonl", record)
        if ck or step == stop or step % 1000 == 0:
            net.zero_grad(set_to_none=True)
            digest = hashlib.sha256(rows[:step*BATCH]).hexdigest()
            save_state(state, net, opt, ema, step, elapsed, digest, record)
            if ck:
                export_hf(net, ema, TOKENIZER, out/ck, dict(record, checkpoint=ck, ids_sha256=digest))
                if args.evaluate:
                    evaluate(out, budget)
        last, nats = step, 0.
        tick = time.perf_counter()
    return dict(first_step=begin, last_step=stop, train_s=elapsed-resumed_s, cumulative_s=elapsed)


def summary(out, cfg, session):
    """Use the repository's resumen.json schema and actual counts, including for partial runs."""
    budget = cfg["budget"]
    step = session["last_step"]
    records = [json.loads(line) for line in (out/"log.jsonl").read_bytes().splitlines()]
    last = records[-1]
    if last["updates"] != step or last["tokens"] != step*BATCH*CTX or last["flops"] != step*budget["step"]:
        raise ValueError("Last log entry does not match the saved state")
    counts = row_counts(step*BATCH)
    if any(last[k] != n for k, n in counts.items()):
        raise ValueError("Inconsistent row counts")
    full = step == budget["horizon"]
    if full and not all((out/ck/"meta.json").is_file() for ck in budget["checkpoints"].values()):
        raise ValueError("Missing checkpoint exports")
    seconds = session["cumulative_s"]
    write_json(out/"resumen.json", dict(
        etapa="minigolfo", variante="quijote-v5", parcial=not full, semilla=SEED, revision=REVISION,
        parametros=budget["parameters"], activos=budget["active"], tokens=last["tokens"], pasos=step,
        flops=last["flops"], flops_6nd_activo=step*budget["flops_6nd_active"], gpu=cfg["gpu"],
        horas_gpu=seconds/3600, tokens_por_s=round(last["tokens"]/seconds),
        vram_max_gb=max(r["vram_gib"] for r in records)*2**30/1e9,
        filas_distintas=counts["distinct_rows"], filas_repetidas=counts["repeated_rows"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print budget and exit without a GPU or data")
    parser.add_argument("--out", type=Path, default=Path("resultados/quijote-v5-s101"))
    parser.add_argument("--micro", type=int, choices=(16, 32, 64, 128), default=64)
    parser.add_argument("--steps", type=int, help="Stop at this absolute step, preserving the full schedule")
    parser.add_argument("--resume", action="store_true", help="Resume from the last local snapshot")
    parser.add_argument("--evaluate", action="store_true", help="Score the fixed recipe at each EMA export")
    args = parser.parse_args()
    config = configuration()
    budget = plan(config)
    print(json.dumps(budget, indent=2))
    if args.plan:
        return
    if args.steps is None:
        args.steps = budget["horizon"]
    if not 1 <= args.steps <= budget["horizon"]:
        parser.error(f"--steps must be between 1 and {budget['horizon']}")
    if args.evaluate and sha256(EVALUATOR) != EVALUATOR_SHA:
        parser.error("Use the official evaluator from revision 04fe666")
    gpu = require_hopper()
    import triton
    from check_quijote5 import check_hopper
    setup = time.perf_counter()
    keys, sizes = vocabulary()
    meta = dict(budget=budget, seed=SEED, micro=args.micro, batch=BATCH, gpu=gpu,
                torch=str(torch.__version__), cuda=torch.version.cuda, triton=triton.__version__,
                transformers=transformers.__version__, revision=REVISION, parquet_sha256=SHA,
                allocator=os.environ.get("PYTORCH_ALLOC_CONF", os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")),
                tokenizer_sha256=TOKEN_SHA, keys_sha256=hashlib.sha256(keys.numpy()).hexdigest(),
                code={p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    cfg = args.out/"config.json"
    if args.resume:
        if json.loads(cfg.read_bytes()) != meta:
            raise ValueError("Cannot resume with different code, protocol or environment")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(cfg, meta)
    if shutil.disk_usage(args.out).free < 56*budget["parameters"] + 5*2**30:
        raise OSError("Insufficient space for data, snapshots and five exports")
    torch.manual_seed(SEED)
    check_hopper("cuda")
    torch.manual_seed(SEED)
    rows, langs, wiki = load_rows(args.steps*BATCH)
    data = Resident(rows, langs, wiki, sizes, args.micro, "cuda")
    net = Quijote5(config).cuda()
    net.keys.copy_(keys)
    if estimate(net) != budget:
        raise ValueError("CUDA model differs from planned budget")
    enable_hopper(net, compile_blocks=False)
    opt = Optim5(net, BATCH)
    ema = {k: p.detach().clone() for k, p in net.named_parameters()}
    torch.cuda.synchronize()
    load_s = time.perf_counter()-setup
    session = train(net, opt, ema, data, rows, args, budget)
    torch.cuda.synchronize()
    summary(args.out, meta, session)
    log_record(args.out/"sessions.jsonl", dict(session, setup_s=load_s,
               total_s=time.perf_counter()-setup, vram_gib=torch.cuda.max_memory_allocated()/2**30))
    if args.evaluate and args.steps == budget["horizon"]:
        # Rebuild the official summary with the final token count, reusing all five scores.
        evaluate(args.out, budget)


if __name__ == "__main__":
    main()
