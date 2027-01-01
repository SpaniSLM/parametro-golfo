"""Entrenamiento de Brétema en Minigolfo. Ejecutar desde la raíz con torchrun."""
import argparse
from contextlib import nullcontext
import copy
import hashlib
import fcntl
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
from safetensors.torch import load_file
from transformers import PreTrainedTokenizerFast

from .modeling_bretema import BretemaConfig, BretemaLM, ORDERS
from .transitions import TransitionBank
from .muon import BatchedMuon

BITS = 25

DATASET = "rubenfb23/parametro-golfo-train"
REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
BATCH, LENGTH, ROWS = 40, 1000, 500_000
STEPS_PER_PASS = ROWS // BATCH
assert ROWS % BATCH == 0
NS = 3
STEPS = 18_740
LEX_DROP, RES_DROP, MEM_DECAY = .10, .03, .03
# Expertos disponibles, memoria de 17 bits, tasas del selector y de Muon.
VARIANTS = {
    "a": (32, False, .00035, .010),
    "b": (32, True,  .00035, .010),
    "c": (64, False, .00035, .010),
    "d": (64, True,  .00035, .010),
}


def checkpoints(total):
    return {round(total*p/100): p for p in (10, 25, 50, 75, 100)}


def lexical_mask(ids, step, shard, seed):
    # La misma aparición recibe el mismo sorteo al releer. En la segunda
    # vuelta se intercambia qué tabla se omite. Siempre queda al menos una.
    epoch, pos = divmod(step, STEPS_PER_PASS)
    rng = torch.Generator(device=ids.device)
    rng.manual_seed(seed + 4*pos + shard)
    draw = torch.rand(ids.shape, device=ids.device, generator=rng)
    keep = torch.stack((draw >= LEX_DROP, (draw < LEX_DROP) | (draw >= 2*LEX_DROP)), -1)
    if epoch % 2:
        keep = keep.flip(-1)
    return keep.float() / (1-LEX_DROP)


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
    inactive = c.num_hidden_layers * max(0,c.experts-c.active_experts) * 2*c.expert_width*c.hidden_size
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
    detail["indices_parejas"] = 256*tokens
    detail["regularizacion"] = (64*c.num_hidden_layers*c.hidden_size+128)*tokens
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
        decay = MEM_DECAY if name.startswith("mem.") else .01
        groups.setdefault((lr, decay), []).append(p)
    adam = torch.optim.AdamW([dict(params=ps, lr=lr, weight_decay=wd) for (lr, wd), ps in groups.items()],
                             fused=True, betas=(.9, .99), weight_decay=.01)
    muon = BatchedMuon(matrices, lr=VARIANTS[variant][3], momentum=.95, weight_decay=.02, ns_steps=NS)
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


def initialize(seed, variant):
    experts, wide, _, _ = VARIANTS[variant]
    torch.manual_seed(seed)
    active_experts = 4 if experts == 64 else 2
    net = BretemaLM(BretemaConfig(
        width=512, heads=8, layers=16, mlp=1408, adaptive_bank=True,
        lexical=16 if wide else 32, experts=experts, expert_width=384//active_experts, active_experts=active_experts,
        double_pair=True, wide_pairs=wide, buckets=(131072, 131072) if wide else (65521, 65519),
    ))
    # Cada matriz parte de una semilla derivada de su nombre. Ampliar tablas o
    # añadir expertos no cambia el punto de partida de las demás capas.
    with torch.no_grad():
        for name, module in net.named_modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
                digest = hashlib.sha256(f"{seed}/{name}".encode()).digest()
                torch.random.default_generator.manual_seed(int.from_bytes(digest[:8], "little"))
                net._init_weights(module)
    net.start()
    return net


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def restore_export(path, expected, ema, bank):
    # Las tablas y la media móvil se conservan una sola vez en el corte HF.
    if fingerprint(path) != expected:
        raise ValueError("Los pesos del corte de reanudación no coinciden")
    weights = load_file(path)
    bank.table.copy_(weights.pop("transitions"))
    ema.load_state_dict(weights)


def save_resume(state, path):
    # En los ensayos simultáneos se comparte un cerrojo para que solo una
    # escritura atómica necesite espacio temporal en cada instante.
    lock = os.environ.get("BRETEMA_LOCK", str(path.with_suffix(".lock")))
    with open(lock, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--semilla", type=int, default=101)
    parser.add_argument("--pasos", type=int)
    parser.add_argument("--alpha", type=float, default=.25)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--variante", required=True, choices=VARIANTS)
    args = parser.parse_args()
    planned = STEPS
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
    net = initialize(args.semilla, args.variante).cuda()
    info = audit(net, total)
    config = dict(doble_par=True, indices_17_bits=net.config.wide_pairs, dataset=DATASET, revision=REV, sha256=SHA, semilla=args.semilla,
                  expertos=net.config.experts, active_experts=net.config.active_experts, ancho_experto=net.config.expert_width,
                  dropout_lexico=LEX_DROP, dropout_residual=RES_DROP, wd_memoria=MEM_DECAY,
                  lote=BATCH, pasos=total, parcial=args.pasos is not None, alpha=args.alpha,
                  variante="bretema-v10"+args.variante, micro_lote=BATCH//4,
                  filas_distintas=min(total*BATCH, ROWS), filas_repetidas=max(0,total*BATCH-ROWS),
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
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
    cuts = checkpoints(total)
    resume = out/"resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if state["config"] != config:
            raise ValueError("Reanudación incompatible")
        for key, obj in (("model", net), ("adam", adam), ("muon", muon)):
            if obj is not None:
                obj.load_state_dict(state[key])
        start, previous = state["step"], state["tramos"]
        if start >= total or previous[-1]["hasta"] != start:
            raise ValueError("Estado terminado o incoherente")
        if rank == 0:
            restore_export(out/f"ck_{cuts[start]:03d}"/"model.safetensors",
                           state["sha256_export"], ema, bank)
        del state
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[rank],
            gradient_as_bucket_view=True) if world > 1 else net
    routes = [block.routes for block in net.blocks]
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
        parts = shards(step, rank, world)
        loads = torch.zeros(len(routes), net.config.experts, device="cuda")
        for idx, sl in enumerate(parts):
            ids = torch.from_numpy(rows[sl].astype(np.int64)).cuda()
            factor_source = np.where(wiki[sl], fraction/.20, (1-fraction)/.80)
            weights = torch.tensor(factor_source*np.where(es[sl], a, b)/(.7*a+.3*b),
                                   device="cuda", dtype=torch.float32)
            # La partición global es independiente del número de GPU.
            shard = sl.start % 4
            mask = lexical_mask(ids[:, :-1], step, shard, args.semilla)
            torch.cuda.manual_seed(args.semilla + 4*(STEPS+step) + shard)
            sync = world == 1 or idx == len(parts)-1
            with nullcontext() if sync else model.no_sync():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(ids[:, :-1], labels=ids[:, 1:], row_weights=weights,
                                 lexical_mask=mask, residual_drop=RES_DROP)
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
        if done in cuts:
            if rank == 0:
                destination = out/f"ck_{cuts[done]:03d}"
                export(ema, destination, bank)
                save_resume(dict(sha256_export=fingerprint(destination/"model.safetensors"),
                                model=net.state_dict(), adam=adam.state_dict(),
                                muon=muon.state_dict(), step=done, config=config,
                                tramos=update_stage(previous,start,done,world,time.monotonic()-t0,
                                                    torch.cuda.max_memory_allocated()/2**30)), resume)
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
