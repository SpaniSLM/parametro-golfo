"""Verificación local de pesos, presupuesto, examen y diferencias sin redondear."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from evals.bpb_heldout.tools.bpb_ponderado import MANIFEST, PESOS, validar_bpb

from .audit import BATCH, CUTS, T, audit
from .train import ROOT, SHA


def read(path):
    return json.loads(path.read_text())


def scores(file):
    values = validar_bpb(read(file), read(MANIFEST))
    values["weighted"] = sum(values[k] * w for k, w in PESOS.items())
    return values


def checkpoint(root, ck):
    [file] = (root / "eval_bpb" / ck).rglob("results_*.json")
    args = str(read(file)["config"]["model_args"])
    assert ck in args and root.name in args
    return file


def verify_control(root):
    variant = root.name
    out = root / "s101"
    report = audit(variant)
    summary = read(out / "resumen.json")
    assert read(out / "audit.json") == report
    assert all(summary[k] == v for k, v in report.items())
    assert summary["seed"] == 101 and summary["sha256"] == SHA
    assert summary["revision"] == "afaac338583a34e7437504a26f2bfb12f7424285"
    records = {
        r["step"]: r
        for r in map(json.loads, (out / "log.jsonl").read_text().splitlines())
    }
    assert max(records) == report["steps"]
    result = {}
    for ck, step in report["cuts"].items():
        assert records[step]["tokens"] == step * BATCH * T
        path = out / ck
        assert (path / "model.py").read_bytes() == Path(__file__).with_name(
            "model.py"
        ).read_bytes()
        net = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)
        assert net.config.variant == variant and net.config.hidden == report["hidden"]
        assert sum(p.numel() for p in net.parameters()) == report["params"]
        assert all(torch.isfinite(p).all() for p in net.parameters())
        with torch.no_grad():
            assert torch.isfinite(net(torch.tensor([[1, 2, 3]])).logits).all()
        file = checkpoint(root, ck)
        subprocess.run(
            [sys.executable, "evals/bpb_heldout/tools/bpb_ponderado.py", str(file)],
            check=True,
        )
        result[ck] = {"step": step, "tokens": step * BATCH * T, **scores(file)}
    (root / "scores.json").write_text(json.dumps(result, indent=2))


def compare():
    table = {}
    for cut in CUTS:
        ck = f"ck_{cut:03}"
        table[ck] = row = {
            "gpt": scores(Path("leaderboard/referencia/baseline/bpb") / f"{ck}.json")
        }
        for name, path in [
            ("relu2", ROOT / "relu2"),
            ("swiglu", ROOT / "swiglu"),
            ("kan", ROOT.parent / "kan_minigolfo"),
        ]:
            row[name] = scores(checkpoint(path, ck))
        for name in ("gpt", "relu2", "swiglu"):
            row[f"kan_minus_{name}"] = {
                k: v - row[name][k] for k, v in row["kan"].items()
            }
    (ROOT / "comparison.json").write_text(json.dumps(table, indent=2))
    print(json.dumps(table, indent=2))


def main():
    jid = (ROOT / "job-id").read_text().strip()
    manifest = read(ROOT / f"manifest-{jid}.json")
    assert manifest["done"] and manifest["stage"] == "completed"
    for name, (size, sha) in manifest["files"].items():
        path = ROOT / name
        with path.open("rb") as f:
            assert (
                path.stat().st_size == size
                and hashlib.file_digest(f, "sha256").hexdigest() == sha
            ), name
    for variant in ("relu2", "swiglu"):
        verify_control(ROOT / variant)
    compare()


if __name__ == "__main__":
    main()
