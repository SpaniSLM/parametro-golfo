"""Compare the last two complete 50-step windows at the same compute limit."""

import json
from pathlib import Path
from statistics import harmonic_mean, mean

root = Path("resultados/kan_v3/pilot")
records = list(map(json.loads, (root / "s101/log.jsonl").read_text().splitlines()))
runs = {
    name: [x for x in records if x["name"] == name] for name in ("v2", "low", "high")
}
budget = runs["low"][-2]["flops"]
results = {}
for name, run in runs.items():
    assert [r["step"] for r in run] == list(range(50, 551, 50)) + [551]
    tail = run[-3:-1]
    end = run[-1] if name == "v2" else run[-2]
    # The extra v2 step aligns cumulative FLOPs to within 0.003%.
    assert abs(end["flops"] / budget - 1) < 0.00003
    losses = sum(x["loss"] * 50 for x in tail)
    steps = 100
    if name == "v2":
        losses += end["loss"]
        steps += 1
    results[name] = {
        "peak": end["peak"],
        "step": end["step"],
        "flops": end["flops"],
        "matched_loss": losses / steps,
        "same_rows_loss": mean(x["loss"] for x in tail),
        "tok_s": harmonic_mean(x["tok_s"] for x in tail),
        "mean_grad": mean(x["grad"] for x in tail),
        "max_grad": max(x["max_grad"] for x in tail),
        "clipped": sum(x["clipped"] for x in tail),
        "seconds": run[-1]["seconds"],
        "peak_gib": run[-1]["peak_gib"],
    }
best = min(("low", "high"), key=lambda k: results[k]["matched_loss"])
passed = all(
    results[best][k] < results["v2"][k] - 0.01
    for k in ("matched_loss", "same_rows_loss")
)
summary = {"runs": results, "selected": best if passed else None}
print(json.dumps(summary, indent=2))
(root / "selection.json").write_text(json.dumps(summary, indent=2))
assert passed, "No clear pilot improvement"
