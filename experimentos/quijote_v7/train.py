"""Full-budget Minigolfo run of the selected V7 recipe, initialized from scratch.

Training loop adapted from Quijote V6 and Pícaro (ArthurOstapenko, b42cb26,
Apache-2.0). See README.md for the architecture and cooldown credits.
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

from protocol import CTX, IDS_SHA, LANGS, REFERENCE, REVISION, SHA, TOKENIZER, VOCAB, sha256, write_json
from q5_data import LIMIT, TOKEN_SHA, Resident, load_rows, row_counts, vocabulary
from q5_training import SEED, enable_hopper, recover_log, require_hopper, restore, save_state
from q6_budget import estimate
from q7_training import ClockOptimizer, advance, attach, split_experts
from quijote6 import Quijote6, Quijote6Config
from quijote7 import Quijote7, Quijote7Config


HERE = Path(__file__).resolve().parent
MODEL_FILES = ("quijote5.py", "quijote6.py", "quijote7.py")
BATCH = MICRO = 64
CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
INIT = "df810c2f581e5600a3834226bb6c8b79f68d1f94a9407cc139a3590e8666fe0b"
RECIPE = "quijote-v7-echo-bclr-64-smooth"


def build(meta=False):
    """Reproduce the 32-to-64 split and the separate CNN seed from the pilots."""
    torch.manual_seed(SEED)
    with torch.device("meta" if meta else "cpu"):
        net = Quijote6(Quijote6Config(hierarchy="echo"))
        split_experts(net)
    cost = estimate(net, batch=BATCH)
    torch.manual_seed(SEED + 1)
    attach(net)
    branch = sum(p.numel() for p in net.bclr.parameters())
    cost["breakdown"]["bclr"] = (BATCH // MICRO) * net.bclr.extra_flops + 27 * branch
    cost["folded_parameters"] = cost["parameters"]
    cost["parameters"] += branch
    cost["bclr_parameters"] = branch
    step = max(cost["flops_6nd_active"], sum(cost["breakdown"].values())) + cost["reserve"]
    steps = REFERENCE // step
    cuts = [(REFERENCE * p + 100 * step - 1) // (100 * step) for p in (10, 25, 50, 75)] + [steps]
    cost.update(step=step, horizon=steps, total_flops=steps*step, tokens=steps*BATCH*CTX,
                checkpoints=dict(zip(map(str, cuts), CUTS, strict=True)), **row_counts(steps*BATCH))
    assert cost["parameters"] == sum(x.numel() for x in net.parameters()) == 541_893_433
    assert branch == 81_984 and cost["active"] == 57_392_185
    assert step == 23_668_135_980_675 and steps == 12_375 and cost["total_flops"] <= REFERENCE
    assert cost["tokens"] == 792_000_000 and cost["repeated_rows"] == 292_000
    assert cuts == [1238, 3094, 6188, 9282, 12375]
    return net, cost


def verify_plan():
    budget = build(meta=True)[1]
    original = json.loads((HERE/"run.json").read_bytes())
    for key in ("parameters", "active", "folded_parameters", "bclr_parameters",
                "distinct_rows", "repeated_rows", "total_flops"):
        assert budget[key] == original[key]
    assert budget["breakdown"] == original["flops_breakdown_per_step"]
    assert budget["reserve"] == original["reserve_per_step"]
    for step, ck in budget["checkpoints"].items():
        assert int(step) == original["checkpoints"][ck]["step"]
        assert int(step)*budget["step"] == original["checkpoints"][ck]["flops"]
    with torch.device("meta"):
        model = Quijote7(Quijote7Config())
        assert sum(p.numel() for p in model.parameters()) == budget["folded_parameters"]
        assert estimate(model, batch=BATCH)["active"] == budget["active"]
    return budget


@torch.no_grad()
def folded(net, ema):
    """Compose the EMA byte CNN with the EMA lookup only. Never edit live parameters."""
    assert set(ema) == set(dict(net.named_parameters()))
    config = net.config.to_dict()
    config.pop("model_type")
    config["shared_dim"] = net.layers[0].up.out_features
    with torch.device("meta"):
        model = Quijote7(Quijote7Config(**config))
    state = {**net.state_dict(), **ema}
    backbone = {k: v for k, v in state.items() if not k.startswith("bclr.")}
    model.load_state_dict(backbone, strict=True, assign=True)
    hook = attach(model)
    model.bclr.to(model.tokens.weight.device)
    model.bclr.load_state_dict({k[5:]: v for k, v in ema.items() if k.startswith("bclr.")})
    table = model.bclr.table()
    assert torch.equal(table[:2], ema["tokens.weight"][:2]) and torch.isfinite(table).all()
    hook.remove()
    del model.bclr
    model.tokens.weight = torch.nn.Parameter(table)
    return model.eval()


@torch.no_grad()
def export_hf(net, ema, path, record):
    temp = path.with_suffix(".tmp")
    if temp.exists() or path.exists():
        raise FileExistsError(path)
    assert sha256(TOKENIZER) == TOKEN_SHA
    ids = torch.tensor([[1, 287, 138, 225, 287, 138, 224, 1, 723, 356, 723, 356]],
                       device=net.tokens.weight.device)
    mode = net.training
    net.eval()
    try:
        reference = torch.func.functional_call(net, ema, (ids,)).logits
        model = folded(net, ema)
        torch.testing.assert_close(model(ids).logits, reference, rtol=1e-5, atol=1e-5)
        cfg = model.config
        assert (cfg.vocab_size, cfg.max_position_embeddings, cfg.eos_token_id, cfg.bos_token_id) == (VOCAB, CTX, 1, 0)
        cfg.auto_map = {"AutoConfig": "quijote7.Quijote7Config", "AutoModelForCausalLM": "quijote7.Quijote7"}
        model.save_pretrained(temp, safe_serialization=True)
        for name in MODEL_FILES:
            shutil.copyfile(HERE/name, temp/name)
        shutil.copyfile(TOKENIZER, temp/"tokenizer.json")
        write_json(temp/"tokenizer_config.json", dict(tokenizer_class="PreTrainedTokenizerFast",
                   eos_token="<eos>", bos_token="<bos>", clean_up_tokenization_spaces=False))
        write_json(temp/"meta.json", dict(record, prefix_token_id=1, contexto=CTX, semilla=SEED,
                   ema=True, bclr_folded=True, revision=REVISION, tokenizer_sha256=sha256(temp/"tokenizer.json"),
                   source_sha256={k: sha256(temp/k) for k in MODEL_FILES},
                   pesos_sha256=sha256(temp/"model.safetensors")))
        temp.replace(path)
    finally:
        net.train(mode)


def log_record(path, record):
    with path.open("a", encoding="utf-8") as log:
        print(json.dumps(record, allow_nan=False), file=log)


def train(out, net, opt, ema, data, rows, labels, budget, resume):
    state = out/"resume.pt"
    begin, elapsed, stop = 0, 0., budget["horizon"]
    events = []

    def observe(module, inputs, outputs):
        if module.training:
            events.append(outputs[2].sum(1))

    def checkpoint(record):
        ck = budget["checkpoints"].get(str(record["updates"]))
        if ck and not (out/ck/"meta.json").is_file():
            export_hf(net, ema, out/ck, dict(record, corte=ck))
            print("Folded EMA verified:", ck, flush=True)

    if resume:
        begin, elapsed, record = restore(state, net, opt, ema, rows, batch=BATCH)
        assert record["updates"] == begin and begin <= stop
        recover_log(out/"log.jsonl", begin)
        checkpoint(record)
    net.chunks.register_forward_hook(observe)
    net.train()
    start_s, last, nats = elapsed, begin, 0.
    torch.cuda.synchronize()
    tick = time.perf_counter()
    for i in range(begin, stop):
        loss, lr, loads = advance(net, opt, ema, data, i, stop, batch=BATCH)
        if i == 0:
            assert all(0 < layer.weight.grad.norm().item() < math.inf for layer in net.bclr.ramas)
        nats = nats + loss
        step = i+1
        ck = budget["checkpoints"].get(str(step))
        if not (ck or step % 100 == 0 or step in (1, 10, 50)):
            continue
        torch.cuda.synchronize()
        interval = time.perf_counter()-tick
        elapsed += interval
        lo, hi = last*BATCH, step*BATCH
        counts = torch.cat(events).cpu().numpy()
        assert counts.shape == (hi-lo,)
        events.clear()
        langs = labels[lo:hi]
        anchors = {name: float(counts[langs == k].mean()/CTX)
                   for k, name in enumerate(LANGS) if np.any(langs == k)}
        record = dict(updates=step, tokens=hi*CTX, flops=step*budget["step"],
                      train_eos=nats.item()/int(data.sizes[lo:hi].sum())/math.log(2),
                      lr=lr, train_s=elapsed, tps=round((hi-lo)*CTX/interval),
                      vram_gib=torch.cuda.max_memory_allocated()/2**30, anchor_fraction=anchors,
                      min_load=loads.min().item(), max_load=loads.max().item(), **row_counts(hi))
        print(json.dumps(record, allow_nan=False), flush=True)
        log_record(out/"log.jsonl", record)
        if ck or step % 1500 == 0:
            net.zero_grad(set_to_none=True)
            record["ids_sha256"] = hashlib.sha256(rows[:hi]).hexdigest()
            save_state(state, net, opt, ema, step, elapsed, record["ids_sha256"], record)
            checkpoint(record)
        last, nats, tick = step, 0., time.perf_counter()
    return dict(begin=begin, end=stop, train_s=elapsed-start_s, cumulative_s=elapsed)


def run(out, resume):
    import triton
    import q7_kernels
    from check_quijote6 import check_hopper
    gpu = require_hopper("H100")
    torch.set_num_threads(3)
    setup = time.perf_counter()
    budget = verify_plan()
    keys, sizes = vocabulary()
    meta = dict(modo="entrenar", escala=RECIPE, piloto=False, semilla=SEED, initial_sha256=INIT,
                depth=18, hierarchy="echo", expertos=64, topk=4, expert_dim=256, shared_dim=512,
                bclr=[3, 5, 7], language_balance=True, lex_dropout=.1, residual_dropout=.03,
                boundary_weight=.03, cooldown="smooth", cooldown_floor=.005, warmup_rows=4096,
                ema_floor=.002, revision=REVISION, tokenizador=TOKEN_SHA, parquet_sha256=SHA,
                keys_sha256=hashlib.sha256(keys.numpy()).hexdigest(), ciclo_filas=LIMIT,
                lote=BATCH, micro=MICRO, budget=budget, gpu=gpu, torch=str(torch.__version__),
                cuda=torch.version.cuda, triton=triton.__version__, transformers=transformers.__version__,
                allocator=os.environ.get("PYTORCH_ALLOC_CONF"),
                code={p.name: sha256(p) for p in sorted(HERE.glob("*.py"))})
    if resume:
        assert json.loads((out/"config.json").read_bytes()) == meta
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out/"config.json", meta)
    # Peak persistent usage: four exports plus two copies of the rolling state.
    existing = sum(p.stat().st_size for p in out.glob("ck_*/model.safetensors"))
    if (out/"resume.pt").is_file():
        existing += (out/"resume.pt").stat().st_size
    if shutil.disk_usage(out).free + existing < 25_000_000_000:
        raise OSError("Need room for five folded EMA files and an atomic optimizer snapshot")
    check_hopper()
    q7_kernels.check()
    rows, labels, wiki = load_rows(budget["tokens"]//CTX)
    assert hashlib.sha256(rows[:LIMIT]).hexdigest() == IDS_SHA
    for data in (rows, labels, wiki):
        assert np.array_equal(data[LIMIT:], data[:len(rows)-LIMIT])
    data = Resident(rows, labels, wiki, sizes, MICRO, "cuda")
    net, actual = build()
    assert actual == budget
    net.keys.copy_(keys)
    initial = hashlib.sha256()
    for name, value in net.state_dict().items():
        initial.update(name.encode())
        initial.update(value.contiguous().numpy())
    assert initial.hexdigest() == INIT
    net.cuda()
    enable_hopper(net, compile_blocks=False, fused=False)
    for layer in net.layers:
        layer.fused = q7_kernels
    opt = ClockOptimizer(net, BATCH)
    ema = {k: p.detach().clone() for k, p in net.named_parameters()}
    torch.cuda.synchronize()
    load_s = time.perf_counter()-setup
    print("Selected initialization, ordered rows, compute and GPU kernels verified", flush=True)
    session = train(out, net, opt, ema, data, rows, labels, budget, resume)
    log_record(out/"sessions.jsonl", dict(session, setup_s=load_s, total_s=time.perf_counter()-setup))
    last = json.loads((out/"log.jsonl").read_bytes().splitlines()[-1])
    assert last["updates"] == session["end"] == budget["horizon"]
    assert last["tokens"] == budget["tokens"] and last["flops"] == budget["total_flops"]
    assert all((out/ck/"meta.json").is_file() for ck in CUTS)
    seconds = session["cumulative_s"]
    # Keep the leaderboard helper's Spanish field names in the run summary.
    write_json(out/"resumen.json", dict(etapa="minigolfo", parcial=False, semilla=SEED, revision=REVISION,
               escala=RECIPE, expertos=64, parametros=budget["parameters"], activos=budget["active"],
               folded_parameters=budget["folded_parameters"], tokens=last["tokens"], pasos=last["updates"],
               flops=last["flops"], flops_6nd_activo=last["updates"]*budget["flops_6nd_active"],
               gpu=gpu, horas_gpu=seconds/3600, tokens_por_s=round(last["tokens"]/seconds),
               vram_max_gb=last["vram_gib"]*2**30/1e9, filas_distintas=budget["distinct_rows"],
               filas_repetidas=budget["repeated_rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with verification enabled")
    if args.out:
        run(args.out, args.resume)
    else:
        print(json.dumps(verify_plan(), indent=2))
