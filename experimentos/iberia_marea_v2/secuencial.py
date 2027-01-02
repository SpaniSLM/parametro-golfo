"""One chronological continuation for Focus. Score each row before updating.

Language and source are used only to weight the training objective and to
report paired differences. They are never features of the language model.
"""
from pathlib import Path
import argparse
import copy
import json
import math
import os
import time

import numpy as np
from safetensors.torch import save_file
import torch

from coste_foco import ROWS, BATCH, SEED, load_net, extract, evaluate, validate_budget
from excluir import interval, read_data, replace_index
from foco import Focus
from formas import populate
from train import compute_row_weights
from vocabulario import tokens, sha


def paired(nll, size, groups, draws=4000):
    """Fixed second half only. Paired, stratified bootstrap of ratios of sums."""
    if nll.shape != (ROWS, 2) or not np.isfinite(nll).all() or size.shape != (ROWS,):
        raise ValueError("Invalid losses")
    rng = np.random.default_rng(SEED)
    values = np.zeros((draws+1, 4, 2))
    n = []
    for group in range(8):
        mask = (groups == group) & (np.arange(ROWS) >= ROWS//2)
        count = int(mask.sum())
        if not count or (size[mask] <= 0).any():
            raise ValueError("Empty stratum or row")
        n.append(count)
        sample = rng.integers(count, size=(draws,count))
        freq = np.zeros((draws+1, count))
        freq[0] = 1.
        np.add.at(freq[1:], (np.arange(draws)[:, None], sample), 1)
        values[:, group//2] += .5*(freq@nll[mask]) / ((freq@size[mask,None])*math.log(2.))
    global_ = (values*np.array([.4,.2,.2,.2])[None,:,None]).sum(1)
    delta = np.diff(global_, axis=1).ravel()*1000.
    by_lang = np.diff(values[0], axis=1).ravel()*1000.
    lo, hi = np.percentile(delta[1:], [2.5, 97.5])
    return dict(control=global_[0,0], calibrated=global_[0,1], delta_mbpb=delta[0],
                n=n, languages_mbpb=dict(zip(("es","ca","gl","eu"), by_lang)), ci95=[lo,hi],
                apto=bool(delta[0] <= -.15 and hi < 0 and (by_lang < 0).sum() >= 3))


def rate(step):
    x = (step - 48.) / (ROWS//BATCH - 48.)
    if step <= 48:
        return .0016*step/48.
    return .0002 + .0007*(1. + math.cos(math.pi*x))


def snapshot(out, focus, ema, opt, stats, step, elapsed, receipt):
    payload = dict(step=step, elapsed=elapsed, receipt=receipt, nll=stats[:step*BATCH],
                   focus=focus.state_dict(), ema=ema.state_dict(), opt=opt.state_dict())
    torch.save(payload, out/"state.tmp")
    os.replace(out/"state.tmp", out/"state.pt")


def run(a):
    device = "cuda"
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    if (out/"report.json").exists() or (out/"focus.safetensors").exists():
        raise FileExistsError("Continuation already completed")
    summary = json.loads(a.summary.read_text(encoding="utf-8"))
    budget = json.loads(a.budget.read_text(encoding="utf-8"))
    data, lang, wiki = read_data(a.cache)
    if sha(a.model/"tokenizer.json") != sha(a.cache/"tokenizer.json"):
        raise ValueError("Different tokenizers")
    lo, hi = interval(summary)
    bb, _ = tokens(a.model/"tokenizer.json")
    lengths = np.asarray([0, 0] + [len(s) for s in bb[2:]], dtype=np.int64)
    group = (2*lang[lo:hi]+wiki[lo:hi]).astype("i4")
    weights = compute_row_weights(lang[lo:hi], wiki[lo:hi], .90, .78, 4.0)
    net, mod = load_net(a.model)
    proof = replace_index(net, a.index, summary)
    net.to(device)
    torch.manual_seed(SEED)
    focus = populate(Focus(), a.model/"tokenizer.json").to(device)
    ema = copy.deepcopy(focus).eval().requires_grad_(False)
    params = sum(p.numel() for p in focus.parameters())
    check = validate_budget(summary, params, budget["per_row_count"])
    if (budget["reader_sha"] != sha(a.model/"modeling_marea.py") or
            any(budget[k] != v for k,v in check.items())):
        raise ValueError("Invalid compute certificate")
    opt = torch.optim.AdamW(focus.parameters(), lr=rate(1), betas=(.9, .98),
                            weight_decay=.04, eps=1.e-8, foreach=False)
    receipt = dict(seed=SEED, panel=[lo,hi], index_sha=sha(a.index/"exclusion.json"),
                   code_sha=sha(Path(__file__)), budget_sha=sha(a.budget),
                   neural_sha=sha(a.model/"model-00001-of-00003.safetensors"))
    nll = np.empty((ROWS, 2))
    nll[:] = np.nan
    completed, elapsed = 0, 0.
    if (out/"state.pt").exists():
        saved = torch.load(out/"state.pt", map_location="cpu", weights_only=False)
        if saved["receipt"] != receipt:
            raise ValueError("Incompatible continuation")
        completed, elapsed = saved["step"], saved["elapsed"]
        nll[:completed*BATCH] = saved["nll"]
        focus.load_state_dict(saved["focus"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
    torch.cuda.synchronize()
    start = time.monotonic()
    for step in range(completed+1, ROWS//BATCH+1):
        opt.zero_grad(set_to_none=True)
        for group_opt in opt.param_groups:
            group_opt["lr"] = rate(step)
        for i in range((step-1)*BATCH, step*BATCH):
            row = torch.as_tensor(data[lo+i].astype("i8"), device=device)
            features, q = extract(mod, net, focus, row[None,:-1])
            # Both scores use parameters from strictly earlier minibatches.
            with torch.no_grad():
                base, predicted = evaluate(ema, features, q, row[1:])
                nll[i] = torch.stack([base, predicted]).cpu().numpy()
            _, loss = evaluate(focus, features, q, row[1:])
            (loss*(float(weights[i])/(1000*BATCH))).backward()
            del q, features, loss
        torch.nn.utils.clip_grad_norm_(focus.parameters(), .10, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for a0, a1 in zip(ema.parameters(), focus.parameters()):
                a0.lerp_(a1, max(.01, 1./step))
        if step == 1 or step%64 == 0 or step == ROWS//BATCH:
            torch.cuda.synchronize()
            dt = elapsed + time.monotonic()-start
            snapshot(out, focus, ema, opt, nll, step, dt, receipt)
            print("step", step, "/", ROWS//BATCH, "rows", step*BATCH, "s", round(dt,1),
                  "peak GB", round(torch.cuda.max_memory_allocated()/1.e9, 3), flush=True)
    size = lengths[data[lo:hi,1:]].sum(1)
    stats = paired(nll, size, group)
    save_file({"focus."+k:v.detach().contiguous().cpu() for k,v in ema.state_dict().items()},
              str(out/"focus.safetensors"), metadata={"format":"pt"})
    np.savez(out/"prequential.npz", nll=nll, size=size, groups=group, ids=np.arange(lo, hi))
    report = dict(receipt=receipt, exclusion=proof, seconds=dt, gpu=torch.cuda.get_device_name(),
                  peak_bytes=int(torch.cuda.max_memory_allocated()), calibration=stats,
                  sha256=sha(out/"focus.safetensors"), prequential=sha(out/"prequential.npz"),
                  params=params, compute=check)
    (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "cache", "summary", "index", "out", "budget"):
        p.add_argument("--"+key, type=Path, required=True)
    run(p.parse_args())
