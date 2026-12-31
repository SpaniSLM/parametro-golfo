"""Entrenamiento de Brétema en Minigolfo. Ejecutar desde la raíz con torchrun."""
import argparse
from contextlib import nullcontext
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

from .modeling_bretema import BretemaConfig, BretemaLM, ORDERS
from .transitions import TransitionBank

BITS = 25

DATASET = "rubenfb23/parametro-golfo-train"
REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
BATCH, LENGTH, ROWS = 40, 1000, 500_000
STEPS_PER_PASS = ROWS // BATCH
assert ROWS % BATCH == 0
NS = 3
# Una pareja por presupuesto. Solo cambia la vista léxica dentro de la pareja.
VARIANTS = {
    "a": (16, 256, .00035, .010),
    "b": (16, 256, .00035, .010),
    "c": (24, 192, .00035, .010),
    "d": (24, 192, .00035, .010),
}


def passes(variant):
    return 2 if variant in ("a", "b") else 3


def batch_rows(step):
    start = (step % STEPS_PER_PASS) * BATCH
    return slice(start, start+BATCH)


def shards(step, rank, world):
    # Las cuatro particiones coinciden con los cuatro procesos de la referencia.
    if world not in (1, 2, 4) or not 0 <= rank < world:
        raise ValueError("Distribución inválida")
    batch = batch_rows(step)
    return [slice(batch.start+i, batch.stop, 4) for i in range(rank,4,world)]


def update_stage(previous, start, end, world, seconds, peak):
    if start != (previous[-1]["hasta"] if previous else 0) or end <= start:
        raise ValueError("Secuencia de pasos inválida")
    return previous + [dict(desde=start, hasta=end, gpus=world, segundos=seconds, vram=peak)]



def corpus(rank):
    path = Path(hf_hub_download(DATASET, "data/train-00000-of-00004.parquet",
                                revision=REV, repo_type="dataset"))
    if rank == 0:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                raise ValueError("El parquet no coincide con la revisión oficial")
    table = pq.read_table(path, columns=["tokens", "lang", "source"])
    rows = table["tokens"].combine_chunks().flatten().to_numpy().reshape(-1, LENGTH+1)
    langs = table["lang"].to_pylist()
    assert rows.shape == (ROWS, LENGTH+1)
    assert [langs.count(l) for l in ("es", "ca", "gl", "eu")] == [350000, 50000, 50000, 50000]
    sources = table["source"].to_pylist()
    assert sources.count("wiki") == 100000 and sources.count("web") == 400000
    return rows, np.array([l == "es" for l in langs]), np.array([s == "wiki" for s in sources])


def audit(net, steps):
    params = sum(p.numel() for p in net.parameters())
    dense = sum(p.numel() for k, p in net.named_parameters() if not k.startswith(("mem.", "emb.")))
    tokens = steps*BATCH*LENGTH
    c = net.config
    inactive = c.num_hidden_layers * max(0,c.experts-2) * 2*c.expert_width*c.hidden_size
    active = params-inactive
    dense -= inactive
    # Dos productos por capa causal y un producto completo para la recuperación.
    attn = 6*tokens*(c.num_hidden_layers*c.hidden_size*(LENGTH+1) + c.pointer*LENGTH)
    muon = 0
    for name, p in net.blocks.named_parameters():
        if p.ndim == 2 and not name.endswith((".gate", ".history", ".selector.weight")):
            a, b = sorted(p.shape)
            muon += NS*steps*(6*a*a*b + 4*a**3)
    detail = dict(matrices=6*tokens*dense, atencion_y_recuperacion=attn, muon=muon)
    # Cota conservadora para el direccionamiento, comparación y escritura enteros.
    detail["transiciones"] = 512*tokens
    detail["diferencias"] = 32*tokens*c.num_hidden_layers*c.hidden_size
    detail["enrutamiento"] = 64*tokens*c.num_hidden_layers*c.experts
    detail["vista_lexica"] = 256*tokens
    slots = len(ORDERS) * (1 << BITS)
    if max(sum(detail.values()), 6*tokens*(active+len(ORDERS))) > 3*10**17:
        raise ValueError("Exceso de presupuesto")
    return dict(parametros=params+slots, parametros_neuronales=params,
                celdas_int32=slots, parametros_activos=active+len(ORDERS),
                tokens=tokens, flops_6nd=6*tokens*(active+len(ORDERS)),
                desglose=detail, flops_matriciales=sum(detail.values()))


def optimizers(net, variant):
    groups = {}
    matrices = []
    for name, p in net.named_parameters():
        if name.startswith("blocks.") and p.ndim == 2 and not name.endswith((".gate", ".history", ".selector.weight")):
            matrices.append(p)
            continue
        lr = {"emb": .007, "mem": .006, "readout": .0015, "lex": .001,
              "predecessor": .001, "retrieve": .001, "blend": .001, "router": .001}.get(name.split(".")[0], .005)
        if name.endswith(".selector.weight"):
            lr = VARIANTS[variant][2]
        groups.setdefault(lr, []).append(p)
    adam = torch.optim.AdamW([dict(params=ps, lr=lr) for lr, ps in groups.items()],
                             fused=True, betas=(.9, .99), weight_decay=.01)
    muon = torch.optim.Muon(matrices, lr=VARIANTS[variant][3], momentum=.95, weight_decay=.02, ns_steps=NS)
    for group in adam.param_groups + muon.param_groups:
        group["peak"] = group["lr"]
    return adam, muon


def export(net, path, bank):
    # La rama discreta se ajusta por separado en el mismo lote.
    net.config.transition_bits = bank.bits
    net.register_buffer("transitions", bank.table)
    try:
        net.save_pretrained(path)
    finally:
        del net.transitions
        net.config.transition_bits = 0
    tok = Path("tokenizer/spanislm-16k-baseline/tokenizer.json")
    PreTrainedTokenizerFast(tokenizer_file=str(tok), bos_token="<bos>", eos_token="<eos>",
                            clean_up_tokenization_spaces=False).save_pretrained(path)


def initialize(seed, double_pair, variant):
    experts, width, _, _ = VARIANTS[variant]
    shape = dict(width=448, heads=7, layers=14, mlp=1280) if passes(variant)==2 else dict(
        width=384, heads=6, layers=12, mlp=896)
    # Reutilizar la misma inicialización aleatoria fuera de la memoria léxica.
    torch.manual_seed(seed)
    base = BretemaLM(BretemaConfig(**shape, adaptive_bank=True, lexical=32, experts=experts, expert_width=width))
    base.start()
    if not double_pair:
        return base
    net = BretemaLM(BretemaConfig(**shape, adaptive_bank=True, lexical=32, experts=experts, expert_width=width, double_pair=True, buckets=(65521, 65519)))
    common = {k: v for k, v in base.state_dict().items() if not k.startswith(("mem.", "blend.", "lex."))}
    missing, extra = net.load_state_dict(common, strict=False)
    assert not extra and set(missing) == {"mem.0.weight", "mem.1.weight", "blend.weight", "lex.weight"}
    return net


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--semilla", type=int, default=101)
    parser.add_argument("--pasos", type=int)
    parser.add_argument("--alpha", type=float, default=.5)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--doble-par", action="store_true", help="memoria de parejas de Brétema v2.1")
    parser.add_argument("--variante", required=True, choices=VARIANTS)
    args = parser.parse_args()
    planned = passes(args.variante)*STEPS_PER_PASS
    total = planned if args.pasos is None else args.pasos
    if not 10 <= total <= planned or not 0 <= args.alpha <= 1:
        parser.error("Se esperan 10 pasos hasta el máximo de la variante y alpha entre 0 y 1")
    out = args.salida
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    assert BATCH % world == 0 and int(os.environ.get("RANK", 0)) == rank
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl")
    net = initialize(args.semilla, args.doble_par, args.variante).cuda()
    info = audit(net, total)
    config = dict(doble_par=args.doble_par, dataset=DATASET, revision=REV, sha256=SHA, semilla=args.semilla,
                  lote=BATCH, pasos=total, parcial=args.pasos is not None, alpha=args.alpha,
                  variante="bretema-v9"+args.variante, micro_lote=BATCH//4,
                  filas_distintas=min(total*BATCH, ROWS), filas_repetidas=max(0,total*BATCH-ROWS),
                  vista_alterna=args.variante in ("b","d"), torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  codigo={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in Path(__file__).parent.glob("*.py")})
    if rank == 0:
        print(info, config, flush=True)
        out.mkdir(parents=True, exist_ok=True)
        dest = out/"config_run.json"
        if dest.exists() and json.loads(dest.read_text()) != config:
            raise ValueError("Configuración incompatible")
        dest.write_text(json.dumps(config, indent=2))
    rows, es, wiki = corpus(rank)
    adam, muon = optimizers(net, args.variante)
    ema = copy.deepcopy(net).requires_grad_(False) if rank == 0 else None
    bank = TransitionBank(BITS) if rank == 0 else None
    start, previous = 0, []
    resume = out/"resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Reanudación incompatible")
        for key, obj in (("model", net), ("adam", adam), ("muon", muon), ("ema", ema)):
            if obj is not None:
                obj.load_state_dict(state[key])
        start, previous = state["step"], state["tramos"]
        if start >= total or previous[-1]["hasta"] != start:
            raise ValueError("Estado terminado o incoherente")
        if rank == 0:
            bank.table.copy_(state["transitions"])
        del state
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[rank],
            gradient_as_bucket_view=True) if world > 1 else net
    routes = [block.routes for block in net.blocks]
    cuts = {round(total*p/100): p for p in [10, 25, 50, 75, 100]}
    t0 = mark = time.monotonic()
    losses = torch.zeros((), device="cuda")
    last = start
    for step in range(start, total):
        done = step + 1
        frac = done/total
        factor = min(1., done/min(120, total*.1), .06+.94*(1-frac)/.45)
        for group in adam.param_groups + muon.param_groups:
            group["lr"] = group["peak"]*factor
        muon.param_groups[0]["momentum"] = .85+.1*min(1., done/300)
        alpha = args.alpha*min(1., frac/.6)
        a, b = (4/7)**alpha, 2**alpha
        fraction = .20 + min(.25, max(0., frac-.60))
        net.zero_grad(set_to_none=True)
        net.lexical_pass = step//STEPS_PER_PASS if config["vista_alterna"] else None
        parts = shards(step, rank, world)
        loads = torch.zeros(len(routes), net.config.experts, device="cuda")
        for idx, sl in enumerate(parts):
            ids = torch.from_numpy(rows[sl].astype(np.int64)).cuda()
            factor_source = np.where(wiki[sl], fraction/.20, (1-fraction)/.80)
            weights = torch.tensor(factor_source*np.where(es[sl], a, b)/(.7*a+.3*b),
                                   device="cuda", dtype=torch.float32)
            sync = world == 1 or idx == len(parts)-1
            with nullcontext() if sync else model.no_sync():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(ids[:, :-1], labels=ids[:, 1:], row_weights=weights)
                    objective = (loss+.005*sum(m.balance for m in routes))/len(parts)
                objective.backward()
            losses += loss.detach()/len(parts)
            loads += torch.stack([m.counts for m in routes])
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        muon.step()
        adam.step()
        with torch.no_grad():
            if world>1:
                dist.all_reduce(loads)
            adjustment = (1-loads/loads.mean(1,keepdim=True)).clamp(-1,1)
            adjustment -= adjustment.mean(1,keepdim=True)
            for i, module in enumerate(routes):
                module.offset.add_(adjustment[i], alpha=.025*factor)
                if rank==0:
                    ema.blocks[i].routes.offset.lerp_(module.offset,max(.004,1/done))
        if rank == 0:
            # Una sola escritura por aparición distinta para evitar confirmar
            # una transición únicamente por releer el mismo ejemplo.
            if step < STEPS_PER_PASS:
                bank.update(rows[batch_rows(step)])
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), max(.004, 1/done))
        if done % 25 == 0 or done in cuts or done == 1:
            if world > 1:
                dist.all_reduce(losses)
            mean = losses.item()/(done-last)/world
            if not math.isfinite(mean):
                raise RuntimeError(f"Pérdida no finita en {done}")
            if rank == 0:
                line = dict(paso=done, gpus=world, max_carga=round(float(loads.max()/loads.mean()),4),
                            min_carga=round(float(loads.min()/loads.mean()),4), perdida=round(mean, 5), alpha=alpha,
                            tokens_por_s=round((done-last)*BATCH*LENGTH/(time.monotonic()-mark)),
                            vram_gb=round(torch.cuda.max_memory_allocated()/2**30, 2))
                print(line, flush=True)
                with (out/"log.jsonl").open("a") as log:
                    print(json.dumps(line), file=log)
            last, mark = done, time.monotonic()
            losses.zero_()
        if done in cuts or done % 1250 == 0:
            if rank == 0:
                if done in cuts:
                    export(ema, out/f"ck_{cuts[done]:03d}", bank)
                torch.save(dict(transitions=bank.table, model=net.state_dict(), ema=ema.state_dict(), adam=adam.state_dict(),
                                muon=muon.state_dict(), step=done, config=config,
                                tramos=update_stage(previous,start,done,world,time.monotonic()-t0,
                                                    torch.cuda.max_memory_allocated()/2**30)), out/"resume.tmp")
                (out/"resume.tmp").replace(resume)
            if world > 1:
                dist.barrier()
            if done == int(os.getenv("BRETEMA_STOP", "0")) and done < total:
                if world > 1:
                    dist.destroy_process_group()
                return
    if rank == 0:
        stages = update_stage(previous,start,total,world,time.monotonic()-t0,
                              torch.cuda.max_memory_allocated()/2**30)
        seconds = sum(t["segundos"] for t in stages)
        summary = dict(**config, **info, etapa="minigolfo", tramos=stages,
                       gpus=max(t["gpus"] for t in stages), segundos=seconds,
                       horas_gpu=sum(t["gpus"]*t["segundos"] for t in stages)/3600,
                       tokens_por_s=info["tokens"]/seconds, vram_max_gb=max(t["vram"] for t in stages))
        (out/"resumen.json").write_text(json.dumps(summary, indent=2))
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
