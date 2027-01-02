"""Inspección descriptiva del MoE en CPU y FP32 con filas del prefijo de entrenamiento."""

import argparse
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

import torch
from safetensors.torch import load_file

from .modeling_doryneon import DoryNeonConfig, DoryNeonForCausalLM, SparseExperts
from .train import load_rows


@torch.inference_mode()
def measure(model, rows):
    """Medir las rutas y comparar vueltas del núcleo sobre exactamente los mismos tokens."""
    cfg = model.config
    k = cfg.top_k_experts
    routes = {}
    overlap = Counter()
    seen = Counter()
    last = {}
    states = []
    norms = torch.zeros(cfg.n_recurrent_loops, 2, dtype=torch.float64)
    attention = torch.zeros(3, dtype=torch.float64)

    def store_previous(module, args):
        # La primera entrada de cada actualización es el estado de la vuelta anterior.
        states.append(args[0])

    def read_blocks(module, args):
        prefix, state, last_block = args
        states.append(state)
        if len(states) != cfg.n_recurrent_loops + 1:
            raise ValueError("Número de actualizaciones inesperado")
        for i, (before, after) in enumerate(pairwise(states)):
            norms[i, 0] += before.double().square().sum()
            norms[i, 1] += (after - before).double().square().sum()
        states.clear()
        blocks = (prefix, state - prefix, last_block - state)
        scores = torch.stack([(module.norm(x) * module.query).sum(-1) for x in blocks], -1)
        attention.add_(scores.float().softmax(-1).double().sum((0, 1)))

    def record(index):
        def hook(module, inputs, logits):
            seen[index] += 1
            key = (index, seen[index])
            if not torch.isfinite(logits).all():
                raise ValueError(f"Enrutador no finito en {key}")
            selected = logits.float().softmax(-1).topk(k, dim=-1).indices
            totals = torch.bincount(selected.flatten(), minlength=cfg.experts)
            routes[key] = routes.get(key, 0) + totals.cpu()
            if index in last:
                same = (selected[:, :, None] == last[index][:, None, :]).any(-1)
                overlap[key] += int(same.sum().item())
            last[index] = selected

        return hook

    handles = [
        layer.op.router.register_forward_hook(record(i + 1))
        for i, layer in enumerate(model.layers)
        if isinstance(layer.op, SparseExperts)
    ]
    handles.append(model.update.register_forward_pre_hook(store_previous))
    handles.append(model.readout.register_forward_pre_hook(read_blocks))
    try:
        for x in rows.split(2):
            last.clear()
            seen.clear()
            hidden, _ = model.hidden(x)
            if not torch.isfinite(hidden).all():
                raise ValueError("Estado oculto no finito")
    finally:
        for handle in handles:
            handle.remove()
    result = []
    assigned = k * rows.numel()
    for (layer, loop), counts in routes.items():
        if counts.sum().item() != assigned:
            raise ValueError(f"Faltan asignaciones en la capa {layer}, vuelta {loop}")
        share = counts.double() / assigned
        probs = share[share > 0]
        result.append(
            {
                "capa": layer,
                "vuelta": loop,
                "asignaciones": counts.tolist(),
                "fraccion_min": float(share.min()),
                "fraccion_max": float(share.max()),
                "expertos_efectivos_por_entropia": float((-(probs * probs.log()).sum()).exp()),
                "fraccion_repetida": overlap[layer, loop] / assigned if loop > 1 else None,
            }
        )
    return {
        "filas": len(rows),
        "tokens": rows.numel(),
        "k": cfg.n_recurrent_loops,
        "asignaciones_por_visita": assigned,
        "visitas": result,
        "cambio_relativo_l2_por_vuelta": (norms[:, 1] / norms[:, 0]).sqrt().tolist(),
        "attnres_peso_medio_entrada_nucleo_salida": (attention / rows.numel()).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--filas", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.filas <= 128:
        parser.error("Se usa únicamente el primer lote, de 1 a 128 filas")
    cfg = DoryNeonConfig.from_pretrained(args.checkpoint, local_files_only=True)
    net = DoryNeonForCausalLM(cfg)
    net.load_state_dict(load_file(args.checkpoint / "model.safetensors"), strict=True)
    rows = torch.from_numpy(load_rows()[: args.filas, :-1].copy()).long()
    print(json.dumps(measure(net.eval(), rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
