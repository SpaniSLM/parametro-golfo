"""Contrastar el presupuesto con operaciones observadas en PyTorch, sin llamar a cost() ni plan()."""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from .modeling_doryneon import (
    BlockReadout,
    Dory2GatedDeltaProduct,
    DoryNeonConfig,
    DoryNeonForCausalLM,
    HybridAttention,
    SparseExperts,
)
from .train import optimizers

LIMIT = 300_000_000_000_000_000


def check(ok, why):
    if not ok:
        raise ValueError(f"No concuerda el contador de FLOPs de {why}")


def optimizer_flops(cfg):
    """Contar mm y addmm de un paso real del código de Muon solo con las formas."""
    with torch.device("meta"):
        opt = optimizers(DoryNeonForCausalLM(cfg))[0]
        for group in opt.param_groups:
            for p in group["params"]:
                p.grad = torch.zeros_like(p)
        with FlopCounterMode(display=False) as counter:
            opt.step()
    return counter.get_total_flops()


@torch.no_grad()
def trace(model, loops, conditioned):
    """Ejecutar el modelo a anchura real. Solo se acorta la secuencia de la prueba de formas."""
    count = Counter()
    cfg = model.config
    length = cfg.max_position_embeddings
    x = torch.arange(16).reshape(2, 8)
    dispatch = SparseExperts.dispatch

    def routes(layer, inputs, idx, counts):
        check(idx.shape == (x.numel(), cfg.top_k_experts) and counts.sum().item() == idx.numel(), "rutas")
        assignments = idx.shape[1]
        count["expertos"] += 6 * assignments * (layer.up[0].numel() + layer.down[0].numel())
        count["mezclas"] += 3 * inputs.shape[1] * 2 * assignments
        return dispatch(layer, inputs, idx, counts)

    def visit(layer, inputs, output):
        if isinstance(layer, nn.Linear):
            if inputs[0].ndim == 1:
                count["por_microlote"] += 6 * layer.weight.numel()
            else:
                check(output.numel() == x.numel() * layer.out_features, "proyecciones")
                count["lineales"] += 6 * layer.weight.numel()
        elif isinstance(layer, nn.Conv1d):
            check(output.shape[-1] == x.shape[1], "convoluciones")
            count["convoluciones"] += 6 * layer.weight.numel()
        elif isinstance(layer, Dory2GatedDeltaProduct):
            state = layer.num_v_heads * layer.head_v_dim * layer.head_k_dim
            count["gdp"] += 3 * (4 * layer.num_householder + 2) * state
        elif isinstance(layer, HybridAttention):
            # Dos productos por par, multiplicación y suma, tres pasadas equivalentes.
            if layer.shared_kv:
                count["atencion_global"] += 12 * layer.h * layer.d * (length * (length + 1) // 2) // length
            else:
                count["atencion_local"] += 12 * layer.h * layer.d * length
        elif isinstance(layer, BlockReadout):
            count["mezclas"] += 3 * 4 * len(inputs) * layer.query.numel()

    handles = [m.register_forward_hook(visit) for m in model.modules()]
    try:
        with patch.object(SparseExperts, "dispatch", routes):
            model(x, num_loops=loops, use_loop_conditioning=conditioned)
    finally:
        for handle in handles:
            handle.remove()
    return count


def recount(info, traces, muon, logs, timeline=None):
    check(info["presupuesto"] == LIMIT and info["contexto"] == 1000 and info["lote"] == 128, "MiniGolfo")
    check(muon == info["muon_flops_paso"], "Muon")
    rng = random.Random(info["semilla"] + 1000)
    total, rows, cuts = Counter(), Counter(), {}
    start_mixed = None
    target = iter((10, 25, 50, 75))
    percent = next(target)
    records = {row["paso"]: row for row in logs}
    check(
        len(records) == len(logs)
        and list(records) == sorted(records)
        and all(1 <= i <= info["pasos"] for i in records),
        "los índices de registro",
    )
    for i in range(1, info["pasos"] + 1):
        previous = total.total()
        mixed = previous >= LIMIT * info["switch"]
        if mixed and not start_mixed:
            start_mixed = i
        k = rng.randrange(1, 5) if mixed else 1
        groups = [(128, 1)] if k == 1 else [(16, 1), (112, k)]
        for n, depth in groups:
            rows[str(depth)] += n
            mb = info["microbatch_loop" if depth > 1 else "microbatch"]
            chunks = (n + mb - 1) // mb
            for key, v in traces[depth, mixed].items():
                total[key] += v * (chunks if key == "por_microlote" else n * 1000)
        total["muon"] += muon
        flops = total.total()
        base = total["lineales"] + total["convoluciones"] + total["expertos"]
        check(flops <= LIMIT and 128 * i <= 500000, f"los límites antes del paso {i}")
        values = {"paso": i, "tokens": 128000 * i, "flops": flops, "flops_6nd": base}
        if i in records:
            check(dict(**values, mixed=mixed).items() <= records[i].items(), f"la traza del paso {i}")
        if timeline is not None:
            timeline.append(
                {
                    **values,
                    "flops_paso": flops - previous,
                    "condicionamiento": int(mixed),
                    **{f"filas_k{j}": sum(n for n, depth in groups if depth == j) for j in range(1, 5)},
                    "contrastado_con_log": int(i in records),
                }
            )
        if percent and flops >= LIMIT * percent // 100:
            cuts[f"ck_{percent:03d}"] = dict(**values, k=4 if mixed else 1)
            percent = next(target, None)
    cuts["ck_100"] = dict(**values, k=4 if mixed else 1)
    check(cuts == info["cortes"] and len(cuts) == 5, "los cortes")
    check(dict(rows) == info["filas_por_k"], "las profundidades")
    check(all(info[key] == values[key] for key in ("flops", "flops_6nd", "tokens")), "los totales")
    return {
        "presupuesto": LIMIT,
        "flops": flops,
        "flops_6nd": base,
        "margen": LIMIT - flops,
        "fraccion": flops / LIMIT,
        "desglose": dict(total),
        "cortes": cuts,
        "primer_paso_mixto": start_mixed,
        "filas_por_k": dict(rows),
        "registros_verificados": len(logs),
        "ultimo_paso_registrado": max(records, default=0),
    }


def audit(run, csv_path=None):
    final = (run / "resumen.json").is_file()
    info = json.loads((run / ("resumen.json" if final else "plan.json")).read_text())
    check(not info["parcial"], "una ejecución íntegra")
    torch.manual_seed(info["semilla"])
    cfg = DoryNeonConfig()
    net = DoryNeonForCausalLM(cfg)
    traces = {(1, False): trace(net, 1, False)}
    traces.update({(k, True): trace(net, k, True) for k in range(1, 5)})
    logs = [json.loads(s) for s in (run / "log.jsonl").read_text().splitlines()]
    timeline = []
    result = recount(info, traces, optimizer_flops(cfg), logs, timeline)
    if final:
        expected = {
            1,
            5,
            10,
            *range(25, info["pasos"] + 1, 25),
            *(v["paso"] for v in info["cortes"].values()),
        }
        check(expected == {x["paso"] for x in logs}, "la cobertura del registro")
    if csv_path:
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=timeline[0])
            writer.writeheader()
            writer.writerows(timeline)
    result["estado"] = "completo" if final else "plan"
    result["costes_observados"] = {f"k{k}_cond{int(c)}": dict(v) for (k, c), v in traces.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--csv", type=Path, help="Desglose reconstruido lote a lote")
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.csv), indent=2))
