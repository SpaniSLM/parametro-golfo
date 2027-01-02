"""Useful causal FLOPs, following the Minigolfo PR #159 convention (Iznardo).

Count forward and backward GEMMs with math SDPA. Deduct only the upper
triangle of transformer attention, retaining the full pointer score matrix.
No discount for document boundaries. Add manually implemented convolution,
one lexical hash per token, and optimizer work. Like the reference convention,
softmax, loss, norms, indexing and other model elementwise work are excluded.
"""

import json

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from .configuration_mome import PRESETS, MoMEGolfoConfig
from .modeling_mome import MoMEGolfoForCausalLM, MoMEValueBlock
from .optim import MoMEOptimizer, is_memory

MINIGOLFO_CAP = 300_000_000_000_000_000


def count_model_params(model):
    total = sum(p.numel() for p in model.parameters())
    tables = sum(p.numel() for name, p in model.named_parameters() if is_memory(name))
    routers = active = 0
    for module in model.modules():
        if isinstance(module, MoMEValueBlock):
            routers += sum(p.numel() for sub in (module.router, module.value_gate) for p in sub.parameters())
            # Count K reads per KV head and per use even if indices coincide.
            active += (
                module.heads * module.topk * model.config.hidden_size // model.config.num_attention_heads
            )
    return {
        "total": total,
        "active_per_token": total - tables + active,
        "mome_memory_total": tables,
        "mome_memory_active_per_token": active,
        "backbone_dense": total - tables - routers,
        "router_and_gate": routers,
    }


def audit_flops(model, steps, batch, seq_len=1000, opt=None, device="cpu"):
    if min(steps, batch, seq_len) < 1:
        raise ValueError("Expected positive steps, batch and sequence length")
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("Audit before accumulating gradients")
    if opt is None:
        opt = MoMEOptimizer(model)
    cfg = model.config
    params = count_model_params(model)
    tokens = steps * batch * seq_len
    training = model.training
    model.eval()
    try:
        ids = torch.arange(seq_len + 1, device=device)[None] % (cfg.vocab_size - 2) + 2
        with (
            torch.enable_grad(),
            torch.autocast(torch.device(device).type, enabled=False),
            sdpa_kernel(SDPBackend.MATH),
            FlopCounterMode(display=False) as counter,
        ):
            model(ids[:, :-1], targets=ids[:, 1:]).backward()
    finally:
        model.zero_grad(set_to_none=True)
        model.train(training)
    measured = int(counter.get_total_flops())
    # Independent formula catches backend/counter changes and missing gradients.
    matrices = model.emb.weight.numel() + sum(
        m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear)
    )
    attn = 12 * cfg.hidden_size * cfg.num_hidden_layers * seq_len**2
    pointer = 6 * cfg.pointer_dim * seq_len**2 if cfg.use_pointer_head else 0
    expected = matrices * 6 * seq_len + attn + pointer
    if measured != expected:
        raise RuntimeError(f"FlopCounterMode counted {measured} FLOPs per row, expected {expected}")
    upper = 6 * cfg.hidden_size * cfg.num_hidden_layers * seq_len * (seq_len - 1)
    causal = (measured - upper) * steps * batch
    conv = 6 * tokens * sum(p.numel() for n, p in model.named_parameters() if ".canon." in n)
    hashing = 16 * tokens if cfg.bigram_layers else 0
    optimizer = opt.total_flops(steps)
    extended = causal + conv + hashing + optimizer
    six_nd = 6 * params["active_per_token"] * tokens
    reported = max(six_nd, extended)
    return {
        "params": params,
        "steps": steps,
        "batch": batch,
        "seq_len": seq_len,
        "tokens": tokens,
        "flops_6nd_active": six_nd,
        "flops_extended_causal": extended,
        "flops_reported": reported,
        "within_minigolfo_cap": reported <= MINIGOLFO_CAP,
        "breakdown": {
            "row_flops_math": measured,
            "row_upper_sdpa": upper,
            "model_and_attn": causal,
            "canon_6n": conv,
            "bigram_hash": hashing,
            "optimizer": optimizer,
            "optimizer_details": opt.flop_breakdown(steps),
        },
    }


if __name__ == "__main__":
    for preset in PRESETS:
        model = MoMEGolfoForCausalLM(MoMEGolfoConfig(preset))
        print(preset, json.dumps(audit_flops(model, 3906, 128)), flush=True)
        del model
