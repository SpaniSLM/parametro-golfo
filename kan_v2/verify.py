"""Recompute the signed-off local results from the transferred files."""

import hashlib
import json
import subprocess
import sys

import torch
from transformers import AutoModelForCausalLM

from evals.bpb_heldout.tools.bpb_ponderado import MANIFEST, PESOS, validar_bpb

from .audit import BATCH, T, audit
from .train import OUT, diagnostic


def read(path):
    return json.loads(path.read_text())


def main():
    root = OUT.parent
    jid = (root / "job-id").read_text().strip()
    manifest = read(root / f"manifest-{jid}.json")
    assert manifest["done"] and manifest["stage"] == "completed"
    for name, (size, sha) in manifest["files"].items():
        path = root / name
        with path.open("rb") as f:
            assert (
                path.stat().st_size == size
                and hashlib.file_digest(f, "sha256").hexdigest() == sha
            ), name
    report = audit()
    summary = read(OUT / "resumen.json")
    assert read(OUT / "audit.json") == report
    assert all(summary[k] == v for k, v in report.items())
    records = {
        r["step"]: r
        for r in map(json.loads, (OUT / "log.jsonl").read_text().splitlines())
    }
    results = {}
    for ck, step in report["cuts"].items():
        assert records[step]["tokens"] == step * BATCH * T
        path = OUT / ck
        net = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)
        assert sum(p.numel() for p in net.parameters()) == report["params"]
        assert all(torch.isfinite(p).all() for p in net.parameters())
        diag = diagnostic(net)
        assert abs(diag["curve_rmse"] - read(path / "curves.json")["curve_rmse"]) < 1e-5
        with torch.no_grad():
            assert torch.isfinite(net(torch.tensor([[1, 2, 3]])).logits).all()
        dest = root / "eval_bpb" / ck
        subprocess.run(
            [sys.executable, "evals/bpb_heldout/tools/bpb_ponderado.py", str(dest)],
            check=True,
        )
        [file] = dest.rglob("results_*.json")
        data = read(file)
        assert ck in str(data["config"]["model_args"])
        scores = validar_bpb(data, read(MANIFEST))
        weighted = sum(scores[k] * v for k, v in PESOS.items())
        results[ck] = dict(
            step=step,
            tokens=step * BATCH * T,
            **scores,
            weighted=weighted,
            delta=weighted - 1.1688,
            rmse=diag["curve_rmse"],
        )
    (root / "scores.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    main()
