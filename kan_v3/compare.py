"""Recompute all scores and differences from the official per-cut JSONs."""

import csv
import json
from decimal import Decimal
from pathlib import Path

from evals.bpb_heldout.tools.bpb_ponderado import MANIFEST, PESOS, validar_bpb

ROOT = Path("resultados/kan_v3")


def scores(path):
    values = validar_bpb(
        json.loads(path.read_text(), parse_float=Decimal),
        json.loads(MANIFEST.read_text()),
    )
    values["weighted"] = sum(Decimal(str(w)) * values[k] for k, w in PESOS.items())
    return values


def compare():
    with (ROOT / "comparison.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "percent",
                "metric",
                "baseline",
                "v1",
                "v2",
                "v3",
                "v3_minus_baseline",
                "v3_minus_v1",
                "v3_minus_v2",
                "v1_minus_baseline",
                "v2_minus_baseline",
                "v2_minus_v1",
            ]
        )
        for p in (10, 25, 50, 75, 100):
            ck = f"ck_{p:03}"
            base = scores(Path("leaderboard/referencia/baseline/bpb") / (ck + ".json"))
            [one] = (ROOT.parent / "kan_minigolfo/eval_bpb" / ck).rglob(
                "results_*.json"
            )
            [two] = (ROOT.parent / "kan_v2" / "eval_bpb" / ck).rglob("results_*.json")
            [three] = (ROOT / "eval_bpb" / ck).rglob("results_*.json")
            v1, v2, v3 = scores(one), scores(two), scores(three)
            for k, a in base.items():
                b, c = v1[k], v2[k]
                d = v3[k]
                writer.writerow(
                    [p, k, a, b, c, d, d - a, d - b, d - c, b - a, c - a, c - b]
                )


if __name__ == "__main__":
    compare()
