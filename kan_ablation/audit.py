"""Integer accounting, dense square attention even with causal SDPA."""

import json

from .model import ControlConfig

LIMIT = 300_000_000_000_000_000
BATCH = 64
T = 1000
CUTS = (10, 25, 50, 75, 100)
NS = 5


def audit(variant):
    cfg = ControlConfig(variant=variant)
    d, m, l, v = cfg.width, cfg.hidden, cfg.layers, cfg.vocab_size
    h = d // 64
    shapes = [(3 * d, d), (d, d), (m, d), (d, m)]
    gated = variant == "swiglu"
    if gated:
        shapes.append((m, d))
    matrices = l * sum(a * b for a, b in shapes)
    adam = v * d + d + l * h
    forward = dict(
        embedding_and_input_norm=12 * d,
        attention_projections=l * 8 * d * d,
        qk_av=l * 4 * T * d,
        softmax_scale_mask=l * 16 * h * T,
        rms_rope_gain_residual=l * 64 * d,
        ffn_projections=l * (6 if gated else 4) * d * m,
        **{variant: l * (12 if gated else 4) * m},
        final_norm=12 * d,
        lm_head=2 * v * d,
        cross_entropy=16 * v,
    )
    # Per matrix and iteration: XX^T, Gram squared, polynomial times X.
    ns = l * NS * sum(4 * a * b * min(a, b) + 2 * min(a, b) ** 3 for a, b in shapes)
    step = {k: 3 * BATCH * T * n for k, n in forward.items()}
    step.update(
        muon_matmul=ns,
        muon_scalar=matrices * (24 + 8 * NS),
        adamw=32 * adam,
        clip=8 * (adam + matrices),
        overhead=10_000_000,
    )
    cost = sum(step.values())
    cuts = {f"ck_{p:03}": min(500000 // BATCH, LIMIT * p // (100 * cost)) for p in CUTS}
    steps = cuts["ck_100"]
    return {
        "variant": variant,
        "hidden": m,
        "params": matrices + adam,
        "active": matrices + adam,
        "forward_per_token": forward,
        "per_step": step,
        "cost": cost,
        "cuts": cuts,
        "steps": steps,
        "tokens": steps * BATCH * T,
        "totals": {k: n * steps for k, n in step.items()},
        "flops": cost * steps,
    }


if __name__ == "__main__":
    for name in ("relu2", "swiglu"):
        print(json.dumps(audit(name), indent=2))
