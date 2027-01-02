"""Add the trained calibrator to ck_100 only. Earlier checkpoints are unchanged."""
from pathlib import Path
import argparse
import json
import shutil
import tempfile

import numpy as np
from safetensors.torch import load_file
import torch

from embalar import link_or_copy, module, dump, sha, load
from coste_foco import ROWS, validate_budget
from excluir import interval
from foco import Focus
from formas import populate
from secuencial import paired


def combine(parent, code):
    return (parent.rstrip()+b"\n\n"+code.rstrip()+
            b"\n\n\nclass IberiaMareaFoco(FocusMixin, IberiaMareaLector):\n    pass\n")


def check_panel(trial, parent, summary):
    report = load(trial/"report.json")
    if (sha(trial/"focus.safetensors") != report["sha256"] or
            sha(trial/"prequential.npz") != report["prequential"] or
            sha(parent/"ck_100"/"model-00001-of-00003.safetensors") != report["receipt"]["neural_sha"]):
        raise ValueError("Incorrect sources")
    lo, hi = interval(summary)
    if report["receipt"]["panel"] != [lo, hi] or report["exclusion"]["rows"] != 500000-ROWS:
        raise ValueError("Invalid training slice")
    with np.load(trial/"prequential.npz", allow_pickle=False) as data:
        if not np.array_equal(data["ids"], np.arange(lo, hi)):
            raise ValueError("Incorrect row order")
        stats = paired(data["nll"], data["size"], data["groups"])
    if not stats["apto"] or not report["calibration"]["apto"]:
        raise ValueError("Insufficient independent pre-update evidence")
    tensors = load_file(str(trial/"focus.safetensors"))
    focus = Focus()
    if any(not k.startswith("focus.") for k in tensors):
        raise ValueError("Not a focus shard")
    focus.load_state_dict({k[6:]:v for k,v in tensors.items()}, strict=True)
    reference = populate(Focus(), parent/"ck_100"/"tokenizer.json")
    if (not torch.equal(reference.forms, focus.forms) or
        not torch.equal(reference.symbol_ids, focus.symbol_ids) or
        not all(p.isfinite().all() for p in focus.parameters())):
        raise ValueError("Invalid calibrator")
    count = sum(p.numel() for p in focus.parameters())
    if (count != report["params"] or
            validate_budget(summary, count, report["compute"]["per_row_count"]) != report["compute"]):
        raise ValueError("Incorrect budget")
    return report


def add_shard(base, out, weights, code):
    out.mkdir()
    cfg = load(base/"config.json")
    if cfg["architectures"] != ["IberiaMareaLector"] or cfg["memory_rows"] != 500000:
        raise ValueError("Expected the original reader at 500,000 rows")
    cfg.update(architectures=["IberiaMareaFoco"])
    cfg["auto_map"]["AutoModelForCausalLM"] = "modeling_marea.IberiaMareaFoco"
    manifest = load(base/"model.safetensors.index.json")
    names = sorted(set(manifest["weight_map"].values()))
    if names != [f"model-{i:05d}-of-00003.safetensors" for i in (1,2,3)]:
        raise ValueError("Incorrect input shards")
    by_name = {old:old.replace("00003.safetensors", "00004.safetensors") for old in names}
    for old, new in by_name.items():
        link_or_copy(base/old, out/new)
    dest = "model-00004-of-00004.safetensors"
    link_or_copy(weights, out/dest)
    additions = load_file(str(weights))
    mapping = {k:by_name[v] for k,v in manifest["weight_map"].items()}
    if set(additions) & set(mapping):
        raise ValueError("Duplicate tensor")
    mapping.update({k:dest for k in additions})
    manifest["metadata"]["total_size"] += sum(a.numel()*a.element_size() for a in additions.values())
    manifest["weight_map"] = mapping
    dump(out/"model.safetensors.index.json", manifest)
    dump(out/"config.json", cfg)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(base/name, out/name)
    (out/"modeling_marea.py").write_bytes(code)


def assemble(parent, trial, summary, out, reference, reader, focus):
    if out.exists():
        raise FileExistsError(out)
    info = check_panel(trial, parent, summary)
    base_code = module(reference, reader)
    deployed = combine(base_code, focus.read_bytes())
    original = load(parent/"huellas.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".focus-") as tmp:
        dst = Path(tmp)/out.name
        dst.mkdir()
        for ck in ("ck_010","ck_025","ck_050","ck_075","ck_100"):
            old, new = parent/ck, dst/ck
            if (old/"modeling_marea.py").read_bytes() != base_code:
                raise ValueError("Unknown frozen model")
            if not all(sha(old/key) == val for key,val in original[ck].items()):
                raise ValueError("Changed original checkpoint")
            graph = load(parent/(ck+"_graph.json"))
            if ck == "ck_100":
                add_shard(old, new, trial/"focus.safetensors", deployed)
                graph.update(module_sha256=sha(new/"modeling_marea.py"), focus_sha256=info["sha256"])
            else:
                new.mkdir()
                for name in original[ck]:
                    link_or_copy(old/name, new/name)
            dump(dst/(ck+"_graph.json"), graph)
        dump(dst/"focus.json", info)
        dst.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "trial", "out", "summary"):
        p.add_argument("--"+key, type=Path, required=True)
    for key, name in (("reference", "modeling_marea"), ("reader", "lectura"), ("focus", "foco")):
        p.add_argument("--"+key, type=Path, default=Path(__file__).with_name(name+".py"))
    a = p.parse_args()
    assemble(a.parent, a.trial, load(a.summary), a.out, a.reference, a.reader, a.focus)
