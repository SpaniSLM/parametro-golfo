"""Token-averaged layer alignment diagnostics (Bayat et al., Eqs. 8–9)."""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from .data import VAL_START, ROWS, load_rows


def interior_pearson(series):
    """Return null for insufficient layers or zero variance."""
    y = torch.tensor(series[1:-1], dtype=torch.float64)
    if len(y) < 2:
        return None
    r = torch.corrcoef(torch.stack((torch.arange(len(y), dtype=y.dtype), y)))[0, 1].item()
    return r if math.isfinite(r) else None


@torch.no_grad()
def measure_novelty(model, input_ids, attention_mask=None, batch_size=4):
    if batch_size <= 0 or input_ids.ndim != 2 or not input_ids.numel():
        raise ValueError("Expected a non-empty token batch and positive batch_size")
    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise ValueError("Invalid mask shape")
    device = next(model.parameters()).device
    sums = torch.zeros(2, len(model.blocks), device=device, dtype=torch.float64)
    count = input_ids.numel() if attention_mask is None else int(attention_mask.bool().sum())
    if not count:
        raise ValueError("No unmasked tokens")

    def observe(i, before, after, mlp):
        h = before.float()
        for row, update in enumerate((after.float() - h, mlp.float())):
            rho = F.cosine_similarity(update, h, dim=-1)
            if mask is not None:
                rho = rho.masked_fill(~mask, 0)
            sums[row, i] += rho.sum(dtype=torch.float64)

    was_training = model.training
    model.eval()
    try:
        for i in range(0, len(input_ids), batch_size):
            sl = slice(i, i + batch_size)
            mask = None if attention_mask is None else attention_mask[sl].to(device).bool()
            model.hidden(input_ids[sl].to(device), attention_mask=mask, observer=observe)
    finally:
        model.train(was_training)
    block, mlp = (sums / count).tolist()
    return {"tokens": count, "rho_block": block, "rho_mlp": mlp,
            "pearson_block": interior_pearson(block), "pearson_mlp": interior_pearson(mlp)}


def validation_batch(rows):
    # Rows from interleaved streams can start in a document seen during training.
    # Drop that continuation, even on rows with no EOS in the input window.
    ids = torch.tensor(rows[:, :-1], dtype=torch.long)
    mask = ids.eq(1).cumsum(-1).gt(0)
    keep = mask.any(dim=-1)
    return ids[keep], mask[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    summary = json.loads((args.checkpoint.parent / "resumen.json").read_text())
    if summary["filas"] > VAL_START:
        raise ValueError("The validation slice overlaps training")
    rows = load_rows(args.data_path, VAL_START, ROWS)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, trust_remote_code=True).to(args.device)
    ids, mask = validation_batch(rows)
    result = measure_novelty(model, ids, mask)
    result["validation_rows"] = [VAL_START, ROWS]
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
