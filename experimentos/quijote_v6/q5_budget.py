"""Static V5 cost: routed expert lengths always sum to batch × context × top-k."""
import torch
from protocol import BATCH, CTX, REFERENCE
from q5_data import row_counts
from q5_optim import optim_flops
from quijote5 import Quijote5, Quijote5Config


def configuration():
    """Quijote V5 Large, seed 101."""
    return Quijote5Config(num_hidden_layers=16, hidden_size=640, num_attention_heads=10,
                          num_key_value_heads=5, experts=16, expert_dim=832, lex_dim=96)


def estimate(net, batch=BATCH, t=CTX, cap=REFERENCE):
    c = net.config
    tokens = batch*t
    total = sum(p.numel() for p in net.parameters())
    hidden = c.num_hidden_layers * 2*c.hidden_size*c.expert_dim*(c.experts-c.topk)
    lexical = net.lexicon.weight.numel() - len(c.buckets)*c.lex_dim
    # One row per sparse lookup. Count the entire token embedding and output head.
    active = total - hidden - lexical
    q = c.num_attention_heads*c.head_dim
    weights = sum(m.weight.numel() for m in net.modules() if isinstance(m, torch.nn.Linear))
    weights += c.num_hidden_layers*(2*c.hidden_size*c.expert_dim*c.topk + c.num_attention_heads**2)
    muon, misc, adam = optim_flops(net)
    # Causal bound ignoring document boundaries. FlashAttention recomputes
    # Q @ Kᵀ in the backward pass (one extra dot product per pair and head).
    pairs = c.num_hidden_layers*tokens*(t+1)//2
    breakdown = dict(
        linear=6*weights*tokens,
        attention=12*q*pairs,
        flash_recompute=2*q*pairs,
        attention_softmax=12*c.num_attention_heads*pairs,
        pointer=6*c.pointer*tokens*t,
        canon=6*2*4*c.num_hidden_layers*c.hidden_size*tokens,
        normuon=muon, adamw=adam, ema=3*total,
        # Allowances for reductions, normalization, gates and elementwise work
        # outside the matrix multiplication counter.
        normuon_misc=misc,
        block_misc=128*c.hidden_size*c.num_hidden_layers*tokens,
        indices=32*len(c.buckets)*tokens,
        routing=c.num_hidden_layers*tokens*(64*c.experts + 8*c.topk*c.hidden_size))
    six = 6*active*tokens
    # Add retrieval, copy and vocabulary reductions even if 6ND dominates.
    extra = (160*t + 16*c.vocab_size)*tokens
    step = max(six, sum(breakdown.values())) + extra
    horizon = cap // step
    if horizon <= 0:
        raise ValueError("The budget cannot accommodate a single batch")
    cuts = {str((cap*pct+100*step-1)//(100*step)): f"ck_{pct:03d}" for pct in (10, 25, 50, 75)}
    cuts[str(horizon)] = "ck_100"
    return dict(parameters=total, active=active, flops_6nd_active=six,
                breakdown=breakdown, reserve=extra, step=step, horizon=horizon,
                cap=cap, total_flops=horizon*step, tokens=horizon*tokens, checkpoints=cuts,
                **row_counts(horizon*batch))


def plan(config):
    # Count shapes without allocating the weights.
    with torch.device("meta"):
        model = Quijote5(config)
    return estimate(model)
