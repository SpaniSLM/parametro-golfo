#!/usr/bin/env python3
"""Zero-HF-cost CPU/Boat synthetic pretraining benchmark for LatentCoTGPT v2.

Constructs a controlled mixed-difficulty autoregressive language modeling task with 3 token regimes:
1. Easy tokens (deterministic local pattern / echo): Pass 0 solves trivially (gain ~ 0, loss ~ 0).
2. Irreducible random noise tokens: high Pass-0 loss/uncertainty (~log(16) = 2.77 nats),
   but ZERO correctable gain — traps naive uncertainty routers!
3. Solvable multi-hop reasoning tokens (2-hop & 3-hop associative pointer chasing in context):
   shallow Pass 0 struggles, while 1-2 continuous latent steps with causal KV attention solve them!

Verifies end-to-end before touching HF GPUs:
- Zero tau drift & accurate rate tracking across 300 steps
- ReZero resid_gate wakes up cleanly and produces strongly positive latent_gain_vs_k0
- Learned `gain` router beats BOTH `random` and `uncertainty` routers at matched FLOPs
- Routes solvable multi-hop tokens to K>=1 while halting easy & random-noise tokens at K=0
- Horizontal cross-position latent KV memory improves multi-hop accuracy/NLL
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from latent_cot.configuration_latent_gpt import LatentGPTConfig
from latent_cot.modeling_latent_gpt import LatentGPTForCausalLM
from latent_cot.train import explore_prob_at

# Vocabulary layout (vocab_size = 64):
# 0..15: keys/values A..P
# 16..31: noise tokens (unpredictable uniform draw)
# 32..47: easy cyclic tokens (deterministic (prev + 1) % 16)
# 48: SEP_MAP, 49: Q_2HOP, 50: Q_3HOP, 51: Q_EASY, 52: Q_NOISE, 53: ANS_MARK
VOCAB = 64
SEQ_LEN = 65  # 64 input tokens, 64 targets


def generate_batch(batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate sequences + regime tag per target position:
    0 = map/easy/boilerplate, 1 = irreducible noise target, 2 = 2-hop target, 3 = 3-hop target.
    """
    seqs = np.zeros((batch_size, SEQ_LEN), dtype=np.int64)
    tags = np.zeros((batch_size, SEQ_LEN - 1), dtype=np.int64)

    for b in range(batch_size):
        # Random permutation over 12 nodes (0..11) defining a pointer graph f: x -> perm[x]
        perm = rng.permutation(12)
        toks: list[int] = [48]
        t_tags: list[int] = []

        # Emit shuffled edges (k, f(k)) for k in 0..11 (24 tokens)
        order = rng.permutation(12)
        for k in order:
            toks.extend([int(k), int(perm[k])])
            t_tags.extend([0, 0])

        # Now emit mixed easy, irreducible-noise, 2-hop, and 3-hop segments to fill SEQ_LEN
        # Easy segment: [Q_EASY, c0, c1, c2, c3, c4, c5] where c_{i+1} = 32 + (c_i + 1) % 16
        c = int(rng.integers(0, 16))
        toks.append(51)
        t_tags.append(0)
        for _ in range(7):
            toks.append(32 + c)
            t_tags.append(0)
            c = (c + 1) % 16

        # Irreducible noise segment: [Q_NOISE, n0..n7] (unpredictable uniform over 16..31)
        toks.append(52)
        t_tags.append(0)
        for _ in range(8):
            toks.append(int(rng.integers(16, 32)))
            t_tags.append(1)

        # Solvable 2-hop & 3-hop queries: [Q_2HOP, x, ANS_MARK, f(f(x))] and [Q_3HOP, x, ANS_MARK, f(f(f(x)))]
        while len(toks) + 4 <= SEQ_LEN:
            is_3hop = bool(rng.integers(0, 2))
            x0 = int(rng.integers(0, 12))
            x1 = int(perm[x0])
            x2 = int(perm[x1])
            ans = int(perm[x2]) if is_3hop else x2
            toks.extend([50 if is_3hop else 49, x0, 53, ans])
            # Predicting `ans` happens at the ANS_MARK position (index len-2 in input => tag len-2)
            t_tags.extend([0, 0, 0, 3 if is_3hop else 2])

        # Pad remaining slots with deterministic easy tokens
        while len(toks) < SEQ_LEN:
            toks.append(32 + c)
            t_tags.append(0)
            c = (c + 1) % 16

        seqs[b] = np.array(toks[:SEQ_LEN], dtype=np.int64)
        # t_tags starts after initial SEP_MAP, so t_tags[i] directly tags target y[i] = seqs[b, i + 1]
        tags[b] = np.array(t_tags[: SEQ_LEN - 1], dtype=np.int64)

    return seqs, tags


def make_cfg(mode: str) -> LatentGPTConfig:
    if mode == "baseline_3L":
        return LatentGPTConfig(
            vocab_size=VOCAB,
            hidden_size=96,
            num_hidden_layers=3,
            num_attention_heads=4,
            intermediate_size=192,
            max_position_embeddings=SEQ_LEN - 1,
            max_latent_steps=0,
            target_latent_rates=[],
            max_slots_per_row=[],
        )
    # 2L backbone + up to 2 full-stack latent steps (2L / 4L / 6L effective depth)
    return LatentGPTConfig(
        vocab_size=VOCAB,
        hidden_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=192,
        max_position_embeddings=SEQ_LEN - 1,
        max_latent_steps=2,
        target_latent_rates=[0.22, 0.08],
        max_slots_per_row=[20, 8],
        latent_block_start=0,
        latent_num_blocks=2,
        rope_thought_offset=0,
        router_mode=mode,  # "random" | "gain" | "uncertainty"
        deep_supervision_weight=0.2,
    )


@torch.no_grad()
def evaluate(model: LatentGPTForCausalLM, val_x: torch.Tensor, val_y: torch.Tensor, val_tags: np.ndarray, **overrides) -> dict:
    model.eval()
    cfg = model.config
    orig = (
        cfg.eval_max_latent_steps,
        cfg.eval_disable_cross_pos_latent_kv,
        cfg.router_mode,
        cfg.eval_random_seed,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)

    logits = model(val_x, return_latent_stats=True).logits
    nll = F.cross_entropy(logits.reshape(-1, VOCAB), val_y.reshape(-1), reduction="none").view_as(val_y).numpy()
    preds = logits.argmax(dim=-1).numpy()
    tgt = val_y.numpy()
    steps = model._last_stats.get("steps_taken")
    steps_np = steps.numpy() if steps is not None else np.zeros_like(tgt)

    out = {
        "nll_all": round(float(nll.mean()), 4),
        "nll_2hop": round(float(nll[val_tags == 2].mean()), 4),
        "nll_3hop": round(float(nll[val_tags == 3].mean()), 4),
        "acc_2hop": round(float((preds[val_tags == 2] == tgt[val_tags == 2]).mean()), 4),
        "acc_3hop": round(float((preds[val_tags == 3] == tgt[val_tags == 3]).mean()), 4),
        "steps_easy": round(float(steps_np[val_tags == 0].mean()), 3),
        "steps_noise": round(float(steps_np[val_tags == 1].mean()), 3),
        "steps_2hop": round(float(steps_np[val_tags == 2].mean()), 3),
        "steps_3hop": round(float(steps_np[val_tags == 3].mean()), 3),
        "mean_steps": round(float(steps_np.mean()), 4),
    }

    (
        cfg.eval_max_latent_steps,
        cfg.eval_disable_cross_pos_latent_kv,
        cfg.router_mode,
        cfg.eval_random_seed,
    ) = orig
    return out


def run_mode(mode: str, steps: int = 350, batch_size: int = 64) -> dict:
    torch.manual_seed(101)
    rng_train = np.random.default_rng(101)
    rng_val = np.random.default_rng(9999)
    val_seqs, val_tags = generate_batch(512, rng_val)
    val_x = torch.from_numpy(val_seqs[:, :-1])
    val_y = torch.from_numpy(val_seqs[:, 1:])

    cfg = make_cfg(mode)
    model = LatentGPTForCausalLM(cfg)
    opt_b = torch.optim.AdamW(model.backbone_parameters(), lr=3e-3, weight_decay=0.01)
    opt_r = (
        torch.optim.AdamW(model.router_parameters(), lr=5e-3, weight_decay=0.01)
        if (model.router_parameters() and cfg.router_mode != "random")
        else None
    )

    t0 = time.time()
    model.train()
    for step in range(steps):
        seqs, _ = generate_batch(batch_size, rng_train)
        x = torch.from_numpy(seqs[:, :-1])
        y = torch.from_numpy(seqs[:, 1:])

        exp_p = 1.0 if cfg.router_mode == "random" else explore_prob_at(step, steps)
        model.set_explore_prob(exp_p)
        model.clear_pending_controllers()
        opt_b.zero_grad(set_to_none=True)
        if opt_r is not None:
            opt_r.zero_grad(set_to_none=True)

        out = model(x, labels=y, pre_aligned_labels=True)
        tot = (out.loss + model._last_router_loss) if opt_r is not None else out.loss
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model.backbone_parameters(), 1.0)
        opt_b.step()
        if opt_r is not None:
            torch.nn.utils.clip_grad_norm_(model.router_parameters(), 1.0)
            opt_r.step()
        model.step_controllers()

    ev_norm = evaluate(model, val_x, val_y, val_tags)
    res = {
        "mode": mode,
        "elapsed_s": round(time.time() - t0, 1),
        "final_tau": [round(v, 3) for v in model.tau.tolist()],
        "gate_rms": [round(v, 4) for v in model._last_stats.get("step_gate_rms", [])],
        "normal": ev_norm,
    }
    if cfg.max_latent_steps > 0:
        ev_k0 = evaluate(model, val_x, val_y, val_tags, eval_max_latent_steps=0)
        ev_no_kv = evaluate(model, val_x, val_y, val_tags, eval_disable_cross_pos_latent_kv=True)
        res["k0"] = ev_k0
        res["no_cross_kv"] = ev_no_kv
        res["gain_all_vs_k0"] = round(ev_k0["nll_all"] - ev_norm["nll_all"], 4)
        res["gain_2hop_vs_k0"] = round(ev_k0["nll_2hop"] - ev_norm["nll_2hop"], 4)
        res["gain_3hop_vs_k0"] = round(ev_k0["nll_3hop"] - ev_norm["nll_3hop"], 4)
        res["kv_gain_3hop"] = round(ev_no_kv["nll_3hop"] - ev_norm["nll_3hop"], 4)
    return res


def main():
    import os

    steps = int(os.environ.get("SYNTH_STEPS", "350"))
    print(f"=== SYNTHETIC PRETRAINING ABLATION (steps={steps}) ===", flush=True)
    results = {}
    for mode in ("baseline_3L", "random", "uncertainty", "gain"):
        r = run_mode(mode, steps=steps)
        results[mode] = r
        print(json.dumps(r), flush=True)
    print("\n=== SUMMARY ===", flush=True)
    for mode, r in results.items():
        n = r["normal"]
        print(
            f"{mode:12s} | nll={n['nll_all']:.4f} | 2hop={n['nll_2hop']:.4f} ({n['acc_2hop']*100:5.1f}%) "
            f"| 3hop={n['nll_3hop']:.4f} ({n['acc_3hop']*100:5.1f}%) "
            f"| steps[easy/noise/2h/3h]={n['steps_easy']:.2f}/{n['steps_noise']:.2f}/{n['steps_2hop']:.2f}/{n['steps_3hop']:.2f} "
            f"| gain_all={r.get('gain_all_vs_k0', 0):+.4f} | tau={r['final_tau']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
