"""Quijote V5 updates, recovery and EMA export.

Training utilities adapted from Pícaro (ArthurOstapenko, b42cb26, Apache-2.0).
Changes include grouped dispatch, full-batch router bias updates, state
recovery against the consumed prefix and standalone HF export.
"""
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import torch

from protocol import BATCH, CTX, REVISION, sha256, write_json
from quijote5 import Block


ROOT = Path(__file__).resolve().parent
SEED = 101


def require_hopper(expected=None):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("V5 requires exactly one visible NVIDIA H100 or H200")
    name = torch.cuda.get_device_name(0)
    model = re.search(r"\b(H100|H200)\b", name)
    if not model or "MIG" in name or torch.cuda.get_device_capability(0) != (9, 0):
        raise RuntimeError(f"V5 requires a full H100 or H200 (SM90); detected: {name}")
    if expected and model[0] != expected:
        raise RuntimeError(f"Expected {expected}; detected: {name}")
    return name


def enable_hopper(net, compile_blocks, fused=True):
    from torch.nn.attention.varlen import varlen_attn
    import q5_hopper
    if not hasattr(torch.nn.functional, "grouped_mm"):
        raise RuntimeError("PyTorch with native grouped_mm is required")
    if fused and net.config.topk != 2:
        raise ValueError("Fused dispatch only supports top-2 routing")
    for layer in net.layers:
        layer.flash = varlen_attn
        layer.grouped = torch.nn.functional.grouped_mm
        layer.fused = q5_hopper if fused else None
    net.fast_block = (torch.compile(Block.forward, fullgraph=True) if compile_blocks
                      else Block.forward)
    net.kernels = q5_hopper


@torch.no_grad()
def balance(net, loads, progress):
    # Apply one bias update after summing assignments across all microbatches.
    loads = loads.float()
    delta = (loads.mean(1, keepdim=True) - loads).sign()
    delta -= delta.mean(1, keepdim=True)
    gamma = .005 * max(0., min(1., (.9-progress)/.1))
    torch._foreach_add_([layer.router_bias for layer in net.layers], delta.unbind(), alpha=gamma)


def update(net, opt, ema, data, i, horizon, by_language, *, batch=BATCH, compiled=False):
    lo, hi = i*batch, (i+1)*batch
    micro = data.micro
    if batch % micro or hi > len(data.rows) or i >= horizon:
        raise ValueError("Step outside the available prefix")
    net.zero_grad(set_to_none=True)
    gpu = data.rows.is_cuda
    progress = (i+1)/horizon
    ramp = min(1., progress/.55)
    weights = (1.-ramp) + ramp*data.weights[lo:hi]
    weights = weights / weights.mean()
    z_loss = 1e-4 * (1.-.5*max(0., (progress-.6)/.4))
    nats, loads = 0., 0
    for start in range(lo, hi, micro):
        rows = data.rows[start:start+micro].int()
        factor = data.factor[start:start+micro] if by_language else None
        cu = data.cu[start//micro] if gpu else None
        if compiled and gpu:
            torch._dynamo.mark_dynamic(cu, 0)
        with torch.autocast("cuda", torch.bfloat16, enabled=gpu):
            loss, nll, routed = net.objective(rows, weights[start-lo:start-lo+micro],
                                               cu, factor, z_loss)
        (loss*(micro/batch)).backward()
        nats = nats + nll.sum()
        loads = loads + routed
    total = data.factor[lo:hi].sum() if by_language else batch
    slots = total * (rows.size(1)-1) * net.config.topk
    grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
    ok = torch.isfinite(grad_norm) & torch.isfinite(nats) & (loads.sum(1) == slots).all()
    torch._assert_async(ok, "Invalid V5 loss, gradient or assignment count")
    lr = opt.step(i, horizon)
    balance(net, loads, progress)
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.values()), list(net.parameters()), max(1./(i+1), .002))
    return nats, lr, loads


def export_hf(net, ema, tokenizer, path, meta):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    if tmp.exists():
        raise FileExistsError(f"Review incomplete export: {tmp}")
    net.config.auto_map = {"AutoConfig": "quijote5.Quijote5Config",
                           "AutoModelForCausalLM": "quijote5.Quijote5"}
    if set(ema) != set(dict(net.named_parameters())):
        raise ValueError("Incomplete EMA weights")
    net.save_pretrained(tmp, state_dict={**net.state_dict(), **ema}, safe_serialization=True)
    shutil.copyfile(tokenizer, tmp/"tokenizer.json")
    shutil.copyfile(ROOT/"quijote5.py", tmp/"quijote5.py")
    write_json(tmp/"tokenizer_config.json", dict(tokenizer_class="PreTrainedTokenizerFast",
               eos_token="<eos>", bos_token="<bos>", clean_up_tokenization_spaces=False))
    write_json(tmp/"meta.json", dict(meta, prefix_token_id=1, context_length=CTX, seed=SEED,
               ema=True, revision=REVISION, tokenizer_sha256=sha256(tmp/"tokenizer.json"),
               code_sha256=sha256(tmp/"quijote5.py"), weights_sha256=sha256(tmp/"model.safetensors")))
    tmp.replace(path)


def save_state(path, net, opt, ema, step, elapsed, prefix_sha, record=None):
    temp = path.with_suffix(".tmp")
    torch.save(dict(net=net.state_dict(), optim=opt.state_dict(), ema=ema,
                    step=step, elapsed=elapsed, prefix_sha=prefix_sha, record=record), temp)
    temp.replace(path)


def restore(path, net, opt, ema, rows, batch=BATCH):
    # Windows locks mapped AdamW tensors, preventing replacement of the rolling snapshot.
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=os.name != "nt")
    start = state["step"]
    if start*batch > len(rows) or hashlib.sha256(rows[:start*batch]).hexdigest() != state["prefix_sha"]:
        raise ValueError("Resume prefix checksum mismatch")
    net.load_state_dict(state["net"])
    opt.load_state_dict(state["optim"])
    for key, tensor in ema.items():
        tensor.copy_(state["ema"][key])
    return start, state["elapsed"], state["record"]


def recover_log(path, step):
    """Keep only complete records covered by the last durable snapshot."""
    if not path.exists():
        return
    valid, orphan = [], []
    for line in path.read_bytes().splitlines(keepends=True):
        try:
            committed = json.loads(line)["updates"] <= step
        except (ValueError, KeyError):
            committed = False
        (valid if committed else orphan).append(line)
    if orphan:
        path.with_name(f"interrupted_{time.time_ns()}.jsonl").write_bytes(b"".join(orphan))
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(b"".join(valid))
        tmp.replace(path)
