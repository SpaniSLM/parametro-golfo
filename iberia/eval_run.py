# SPDX-License-Identifier: Apache-2.0
"""Official evaluation and disjoint internal validation. Official runner adapted
from Golfo MoE and MorfMoRE (FranciscoAndreo), Apache-2.0."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from evals.bpb_heldout.tools.bpb_ponderado import MANIFEST, PESOS, validar_bpb

from .budget import CUTS, ROOT
from .data import LANGS, SHARES, Prefix
from .modeling_iberia import content_positions


def evaluate(run, output, batch_size="auto"):
    run, output = run.resolve(), output.resolve()
    summary = json.loads((run / "resumen.json").read_text(encoding="utf-8"))
    if summary["parcial"]:
        raise ValueError("A complete production run is required")
    base = ROOT / "evals/bpb_heldout"
    frozen = json.loads(MANIFEST.read_text(encoding="utf-8"))
    scores = {}
    for pct in (100, *CUTS[:-1]):
        name = f"ck_{pct:03d}"
        dst = output / name
        model = run / name
        args = f"pretrained={model},prefix_token_id=1,trust_remote_code=True,max_length=1000"
        results = list(dst.rglob("results_*.json"))
        if not results:
            dst.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [sys.executable, "-m", "lm_eval", "--model", "hf", "--model_args", args,
                 "--tasks", "spanislm_bpb_heldout", "--include_path", str(base / "tasks"),
                 "--batch_size", str(batch_size), "--output_path", str(dst)],
                cwd=ROOT, check=True,
            )
            results = list(dst.rglob("results_*.json"))
        if len(results) != 1:
            raise ValueError(f"Expected one result under {dst}")
        raw = json.loads(results[0].read_text(encoding="utf-8"))
        values = validar_bpb(raw, frozen)
        recorded = raw["config"]["model_args"]
        if isinstance(recorded, str):
            recorded = dict(kv.split("=", 1) for kv in recorded.split(",") if "=" in kv)
        if (Path(recorded.get("pretrained", "")).resolve() != model
                or str(recorded.get("max_length")) != "1000"
                or str(recorded.get("trust_remote_code")).lower() != "true"):
            raise ValueError(f"Result belongs to another checkpoint: {dst}")
        scores[name] = {
            "tokens": summary["tokens"] * pct // 100, **values,
            "ponderado": sum(PESOS[lang] * values[lang] for lang in PESOS),
        }
        table = ["| Corte | Tokens | ES | CA | GL | EU | Ponderado |", "|---|---:|---:|---:|---:|---:|---:|"]
        for ck, row in sorted(scores.items()):
            cols = " | ".join(f"{row[key]:.6f}" for key in (*PESOS, "ponderado"))
            table.append(f"| {ck} | {row['tokens']} | {cols} |")
        (output / "tabla_bpb.md").write_text("\n".join(table) + "\n", encoding="utf-8")
        (output / "evolucion_bpb.json").write_text(
            json.dumps(dict(sorted(scores.items())), indent=2) + "\n", encoding="utf-8"
        )
    return scores


def draft(run, output, name):
    """Keep the official BPB filtering and replace only the dense-model defaults."""
    dst = output.resolve() / "borrador" / name
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "leaderboard/preparar_envio.py"),
            "--nombre",
            name,
            "--run",
            str(run.resolve()),
            "--eval",
            str(output.resolve()),
            "--salida",
            str(dst),
        ],
        cwd=ROOT,
        check=True,
    )
    summary = json.loads((run / "resumen.json").read_text(encoding="utf-8"))
    path = dst / "envio.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["parametros"]["activos"] = summary["parametros_activos"]
    for key in ("flops", "como_se_cuentan_los_flops", "hiperparametros"):
        result[key] = summary[key]
    result["hiperparametros"]["preset"] = summary["variante"]
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


POSITIONS = (1, 4, 8, 16, 32, 128)


def mutual_information(counts):
    """I(row language, selected expert) in nats for each independent bank."""
    p = counts.double() / counts.sum((1, 2), keepdim=True).clamp_min(1)
    independent = p.sum(1, keepdim=True) * p.sum(2, keepdim=True)
    return (p * (p.clamp_min(1e-30).log() - independent.clamp_min(1e-30).log())).sum((1, 2)).tolist()


def aggregate(nll, sizes):
    cells = np.divide(nll, np.log(2)*sizes, out=np.full((4, 2), np.nan), where=sizes > 0)

    def number(x):
        return float(x) if np.isfinite(x) else None

    def sources(row):
        return {"web": number(row[0]), "wiki": number(row[1]), "mean": number(row.mean())}

    weighted = sources(np.array(SHARES) @ cells)
    return {"by_language": {key: sources(row) for key, row in zip(LANGS, cells)},
            "weighted": weighted, "equal_languages": sources(cells.mean(0)), "BPB_proxy": weighted["mean"]}


@torch.inference_mode()
def proxy(checkpoint, output, data_dir=None, cache_dir=ROOT / "resultados/iberia/cache",
          max_rows=None, batch_size=1, *, val_start=None, val_split=None):
    if batch_size < 1:
        raise ValueError("Invalid batch size")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(checkpoint, trust_remote_code=True).to(device).eval()
    c = model.config
    if c.model_type != "iberia" or c.max_position_embeddings != 1000:
        raise ValueError("Expected a production Iberia checkpoint")
    if val_split is None and val_start is None and getattr(c, "lexical_mode", None) == "compact_asym":
        val_split = "shard0"
    prefix = Prefix.validation(data_dir, cache_dir, max_rows, val_start=val_start, val_split=val_split,
                               train_rows=getattr(c, "training_rows", 0))
    output.mkdir(parents=True, exist_ok=True)
    nll, sizes = np.zeros((4, 2)), np.zeros((4, 2), dtype=np.int64)
    routes = torch.zeros(c.num_hidden_layers, 4, c.moe_experts, device=device, dtype=torch.long)
    acc = torch.zeros(len(POSITIONS), 2, dtype=torch.long, device=device)
    tmp = output / "rows.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as rows:
        for start in range(prefix.start, prefix.rows, batch_size):
            end = min(start + batch_size, prefix.rows)
            data = torch.as_tensor(prefix.batch(start, end), device=device)
            meta = prefix.meta_batch(start, end)
            lang = torch.tensor(meta[:, 0], dtype=torch.long, device=device)
            byte_count = prefix.bytes_batch(start, end)
            ids = data[:, :-1]
            with torch.autocast("cuda", torch.bfloat16, enabled=device == "cuda"):
                logp, _, _, _, logits, selected = model.predict(ids, data[:, 1:])
            losses = (
                -logp.squeeze(-1).double()
                .masked_fill((data[:, 1:] == 0) | (data[:, 1:] == 1), 0)
                .sum(1).cpu().numpy()
            )
            if not np.isfinite(losses).all():
                raise FloatingPointError(f"Non-finite proxy NLL at row {start}")
            index = torch.stack(selected).reshape(c.num_hidden_layers, len(ids), -1)
            index = index + c.moe_experts * lang[None, :, None]
            routes.flatten(1).scatter_add_(1, index.flatten(1), torch.ones_like(index).flatten(1))
            if logits is not None:
                correct = logits[..., :4].argmax(-1) == lang[:, None]
                positions = content_positions(ids)
                for k, pos in enumerate(POSITIONS):
                    mask = positions == pos
                    acc[k, 0].add_((mask & correct).sum())
                    acc[k, 1].add_(mask.sum())
            for i, ((language, wiki), size, value) in enumerate(zip(meta, byte_count, losses)):
                nll[language, wiki] += value
                sizes[language, wiki] += int(size)
                record = {"row": start+i, "lang": LANGS[language], "wiki": bool(wiki),
                          "nll": float(value), "bytes": int(size)}
                rows.write(json.dumps(record, allow_nan=False) + "\n")
    tmp.replace(output / "rows.jsonl")
    summary = aggregate(nll, sizes)
    summary.update(checkpoint=str(checkpoint), start=prefix.start, end=prefix.rows,
                   router_mi_nats=mutual_information(routes), lang_accuracy={
                       str(pos): {"n": total, "accuracy": correct/total if total else None}
                       for pos, (correct, total) in zip(POSITIONS, acc.tolist())
                   } if c.use_lang_state else None)
    (output / "proxy.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("official", "proxy"), required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size")
    parser.add_argument("--max-rows", "--val-rows", type=int)
    parser.add_argument("--val-start", type=int)
    parser.add_argument("--val-split", choices=("shard0", "legacy"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "resultados/iberia/cache")
    parser.add_argument("--draft", metavar="NOMBRE")
    args = parser.parse_args()
    if args.mode == "proxy":
        if args.checkpoint is None or args.draft or args.run:
            parser.error("Proxy mode requires --checkpoint and cannot prepare a submission")
        result = proxy(args.checkpoint, args.out, args.data_dir, args.cache_dir, args.max_rows,
                       int(args.batch_size or 1), val_start=args.val_start, val_split=args.val_split)
        print(json.dumps(result, indent=2))
    else:
        if (args.run is None or args.max_rows is not None or args.checkpoint
                or args.val_start is not None or args.val_split):
            parser.error("Official mode requires --run with all five checkpoints")
        evaluate(args.run, args.out, args.batch_size or "8")
        if args.draft:
            draft(args.run, args.out, args.draft)


if __name__ == "__main__":
    main()
