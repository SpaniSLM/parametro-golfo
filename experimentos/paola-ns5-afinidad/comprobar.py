"""Check the frozen ck_100 on synthetic inputs. Review modeling code before use."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM

from construir import MODEL, CLASS, SUPPORT, RECIPE, RULE, TOK, sha, check_index, require


def net_load(path, device):
    torch.manual_seed(20270101)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    model, info = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=True,
        output_loading_info=True, dtype=torch.float32, use_safetensors=True)
    require(not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
            "Tensor mismatch")
    model.requires_grad_(False).eval().to(device)
    mod = sys.modules[type(model).__module__]
    require(sha(Path(mod.__file__)) == sha(path / MODEL), "Wrong dynamic module")
    require(sum(p.numel() for p in model.parameters()) == 1994857022, "Network size")
    return model


def inputs():
    generator = torch.Generator(device="cpu").manual_seed(1201)
    x = torch.randint(2, 16384, (1, 191), generator=generator)
    x[:, ::17] = 1
    y = torch.randint(2, 16384, (1, 1000), generator=generator)
    y[:, 0] = 1
    y[:, 70:130] = y[:, 5:65]
    return {"short": (x, 76), "full": (y, 613), "repeated": (y[:, :113].repeat(1, 8), 249)}


def diff(a, b):
    return float((a - b).abs().max())


@torch.inference_mode()
def check(net, device):
    flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    report = {}
    for length in (0, 1001):
        try:
            net(torch.ones((1, length), device=device, dtype=torch.long))
        except ValueError:
            continue
        raise ValueError("Invalid length accepted")
    single = net(torch.ones((1, 1), device=device, dtype=torch.long)).logits
    require(single.shape == (1, 1, 16384) and torch.isfinite(single).all(), "Single token")
    for name, (row, t) in inputs().items():
        x = row.to(device)
        changed = x.clone()
        changed[:, t:] = (x[:, t:] + 317) % 16382 + 2
        y = net(x).logits
        require(y.shape == (*x.shape, 16384) and torch.isfinite(y).all(), "Output shape")
        norm = float(y.logsumexp(-1).abs().max())
        require(norm < 1.e-5, "Not log probabilities")
        alt = net(changed).logits
        affected = diff(y[:, t:], alt[:, t:])
        stats = {"future": diff(y[:, :t], alt[:, :t]), "norm": norm}
        del alt
        require(affected > .01, "Ineffective perturbation")
        stats["truncated"] = diff(y[:, :t], net(x[:, :t]).logits)
        stats["batch"] = diff(y, net(torch.cat((changed, x))).logits[1:])
        pred = net(x, labels=changed)
        stats["labels"] = diff(y, pred.logits)
        loss = torch.nn.functional.nll_loss(y[:, :-1].reshape(-1, 16384), changed[:, 1:].reshape(-1))
        require(torch.isfinite(loss) and diff(loss, pred.loss) < 1.e-6, "Loss")
        require(max(stats.values()) < 1.e-5, f"Prefix, labels or batch mismatch {stats}")
        print(name, stats, flush=True)
        report[name] = stats
        del y, pred
    require(flags == (torch.are_deterministic_algorithms_enabled(),
                      torch.is_deterministic_algorithms_warn_only_enabled()), "Global mode changed")
    require(hashlib.sha256(net.corpus.cpu().numpy()).hexdigest() == net.config.prefix_sha256, "Prefix hash")
    return report


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--model", type=Path, required=True)
    cmd.add_argument("--device", default="cuda")
    cmd.add_argument("--report", type=Path)
    args = cmd.parse_args()
    require(sha(args.model / "tokenizer.json") == TOK, "Tokenizer")
    check_index(args.model / SUPPORT)
    net = net_load(args.model, args.device)
    require(type(net).__name__ == CLASS and net.config.affinity == RECIPE
            and net.config.lexical_rule == RULE and net.config.prefix_length == 500500000, "Recipe")
    result = check(net, args.device)
    if args.report:
        with args.report.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2, allow_nan=False)
    print("OK", flush=True)
