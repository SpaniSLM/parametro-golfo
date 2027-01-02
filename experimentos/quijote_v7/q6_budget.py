"""V6 plans use the same cap and global batch as V5, including all repeated rows."""
import torch

from protocol import BATCH, CTX, REFERENCE
from q5_budget import estimate as estimate_backbone
from q5_data import row_counts
from quijote6 import CONTINUATION_MODES, Quijote6


DEPTHS = (16, 18, 20, 24)


def estimate(net, batch=BATCH, t=CTX, cap=REFERENCE):
    # V5 enumerates *all* linear modules, optimizer groups and EMA parameters,
    # so the three additional projections already cost full resolution here.
    budget = estimate_backbone(net, batch, t, cap)
    c, work = net.config, budget["breakdown"]
    tokens = batch*t
    work["dropout_and_balance"] = tokens*(16*c.num_hidden_layers*c.hidden_size +
                                          16*len(c.buckets) + 8*c.num_hidden_layers*c.topk)
    if net.chunks is not None:
        # Charge a full square, even though Hopper only receives anchors.
        # Both controls pay exactly the same upper bound, including backward.
        width = 2*c.head_dim
        work["chunk_attention"] = 12*width*tokens*t
        work["chunk_recompute"] = 2*width*tokens*t
        work["chunk_softmax"] = 12*2*tokens*t
        work["chunk_routing"] = tokens*(128*width + 32*c.hidden_size + 128)
        if c.hierarchy in CONTINUATION_MODES:
            work["observed_transitions"] = tokens*(16*t + 16)
    step = max(budget["flops_6nd_active"], sum(work.values())) + budget["reserve"]
    end = cap//step
    cuts = {str((cap*p+100*step-1)//(100*step)): f"ck_{p:03d}" for p in (10, 25, 50, 75)}
    cuts[str(end)] = "ck_100"
    if len(cuts) != 5 or any(not 1 <= int(k) <= end for k in cuts):
        raise ValueError("Insufficient budget for five distinct checkpoints")
    budget.update(step=step, horizon=end, checkpoints=cuts, total_flops=end*step,
                  tokens=end*tokens, **row_counts(end*batch))
    return budget


def plan(config):
    with torch.device("meta"):
        net = Quijote6(config)
    return estimate(net)
