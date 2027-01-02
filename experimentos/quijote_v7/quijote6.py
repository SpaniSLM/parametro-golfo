"""Quijote V6: narrow MoE with an optional, single-scale H-Net residual.

The full-resolution path extends Quijote V5 (Pícaro, ArthurOstapenko,
b42cb26, Apache-2.0). Boundary routing is inspired by Hwang, Wang and Gu,
arXiv:2507.07955. See README.md for differences and credits.
"""
import torch
import torch.nn.functional as F
from torch import nn

try:
    from .quijote5 import Block, Quijote5, Quijote5Config, norm, past, rotate
except ImportError:
    if __package__:
        raise
    from quijote5 import Block, Quijote5, Quijote5Config, norm, past, rotate


CONTINUATION_MODES = ("echo", "rupture")
MODES = ("off", "fixed", "learned", *CONTINUATION_MODES)
DEFAULT_MODE = "learned"


def continuation_signal(ids, starts):
    """Classify the *observed* transition into i, never the prediction at i+1.

    -1: this pair has occurred; +1: the predecessor had a different
    continuation; 0: no evidence. Both endpoints must be in this document.
    """
    pos = torch.arange(ids.size(1), device=ids.device)
    history = (pos < pos[:, None]) & (pos > starts.unsqueeze(-1))
    prev = F.pad(ids[:, :-1], (1, 0), value=-1)
    matches = history & (prev[:, :, None] == prev[:, None, :])
    repeated = (matches & (ids[:, :, None] == ids[:, None, :])).any(-1)
    return matches.any(-1).float() - 2*repeated.float()


class Quijote6Config(Quijote5Config):
    model_type = "quijote6"

    def __init__(self, hidden_size=512, num_hidden_layers=18, num_attention_heads=6,
                 num_key_value_heads=3, experts=32, expert_dim=512, hierarchy=DEFAULT_MODE,
                 lex_dropout=.10, residual_dropout=.03, boundary_weight=.03, **kwargs):
        super().__init__(hidden_size=hidden_size, num_hidden_layers=num_hidden_layers,
                         num_attention_heads=num_attention_heads, num_key_value_heads=num_key_value_heads,
                         experts=experts, expert_dim=expert_dim, **kwargs)
        if hierarchy not in MODES or num_hidden_layers % 2:
            raise ValueError("V6 needs an even depth and a supported hierarchy")
        if not (0 <= lex_dropout < 1 and 0 <= residual_dropout < 1 and 0 <= boundary_weight):
            raise ValueError("Invalid regularization")
        self.hierarchy = hierarchy
        self.lex_dropout = lex_dropout
        self.residual_dropout = residual_dropout
        self.boundary_weight = boundary_weight


class ChunkResidual(nn.Module):
    """Encode anchor states, attend to earlier anchors and hold the latest result.

    The fixed control has exactly the same trainable projections. The two
    halves of the input projection double as adjacent boundary features.
    """

    def __init__(self, config):
        super().__init__()
        self.mode = config.hierarchy
        self.dim = config.head_dim
        width = 2*self.dim
        self.compress = nn.Linear(config.hidden_size, width, bias=False)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.project = nn.Linear(width, config.hidden_size, bias=False)
        self.gate = nn.Parameter(torch.full((config.hidden_size,), -2.))
        for layer in (self.compress, self.qkv, self.project):
            nn.init.normal_(layer.weight, std=.02)

    def boundaries(self, z, age, signal=None):
        if self.mode == "fixed":
            return age.remainder(2) == 0, None
        left, right = z.float().chunk(2, dim=-1)
        similarity = F.cosine_similarity(left[:, :-1], right[:, 1:], dim=-1)
        prob = F.pad((.5 - .5*similarity).clamp(0, 1), (1, 0), value=1.)
        if self.mode in CONTINUATION_MODES:
            # Opposite priors with identical trainable parameters and compute.
            shift = .125 if self.mode == "rupture" else -.125
            prob = (prob + shift*signal).clamp(0, 1)
        prob = prob.masked_fill(age == 0, 1.)
        return prob > .5, prob

    def mix(self, z, cos, sin, *, mask=None, flash=None, cu=None, length=None):
        shape = (*z.shape[:-1], 3, 2, self.dim)
        q, k, v = self.qkv(norm(z)).view(shape).unbind(-3)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if cu is None:
            a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                               v.transpose(1, 2), attn_mask=mask[:, None])
            a = a.transpose(1, 2)
        else:
            a = flash(q, k, v, cu, cu, length, length, is_causal=True)
        return self.project(norm(z + a.flatten(-2)))

    def forward(self, x, starts, cos, sin, mask, cu=None, flash=None, ids=None):
        b, t, d = x.shape
        pos = torch.arange(t, device=x.device)
        z = self.compress(norm(x))
        signal = continuation_signal(ids, starts) if self.mode in CONTINUATION_MODES else None
        take, prob = self.boundaries(z, pos - starts, signal)
        if cu is None:
            # HF reference: even a non-anchor query has a legal key (the
            # document start). Only anchor outputs survive the gather.
            events = self.mix(z, cos, sin, mask=mask & take[:, None, :])
            last = torch.where(take, pos, 0).cummax(1).values
            delta = events.gather(1, last.unsqueeze(-1).expand(-1, -1, d))
        else:
            # One content-dependent compaction per forward. The inclusive
            # prefix count also maps each original token back to its anchor.
            flat = take.flatten()
            counts = flat.cumsum(0, dtype=torch.int32)
            ix = flat.nonzero().flatten()
            offsets = F.pad(counts.index_select(0, cu[1:]-1), (1, 0))
            phase = ix.remainder(t)
            events = self.mix(z.flatten(0, 1).index_select(0, ix), cos[phase], sin[phase],
                              flash=flash, cu=offsets, length=t)
            delta = events.index_select(0, counts-1).view(b, t, d)

        penalty = x.new_zeros(())
        if self.training and prob is not None:
            # Hard decisions in the forward pass. Backpropagate through the
            # probability of the chosen action, including a decision to hold.
            confidence = torch.where(take, prob, 1-prob)
            delta = delta * (1 + (confidence - confidence.detach())).unsqueeze(-1)
            rate = (take.float() + (prob - prob.detach())).mean(1)
            penalty = (rate - .5).square().mean()
        return x + self.gate.sigmoid()*delta, penalty, take


class Quijote6(Quijote5):
    config_class = Quijote6Config

    def __init__(self, config):
        super().__init__(config)
        # Initialize after the backbone so all variants share its seed.
        self.chunks = None if config.hierarchy == "off" else ChunkResidual(config)

    def encode(self, ids, cu, factor):
        t = ids.size(1)
        if not 1 <= t <= self.config.max_position_embeddings:
            raise ValueError("Context length out of range")
        if cu is not None and self.fast_block is None:
            raise ValueError("Packed attention has not been configured")
        pos = torch.arange(t, device=ids.device, dtype=torch.int32)
        starts = torch.where(ids == 1, pos, 0).cummax(1).values
        valid = tuple(pos - starts >= i for i in (1, 2, 3))
        mask = None if cu is not None else ((pos[None, :] <= pos[:, None]) &
                                            (pos[None, :] >= starts.unsqueeze(-1)))
        x = norm(self.tokens(ids))
        x = x + self.lag[0]*past(x, 1, valid[0]) + self.lag[1]*past(x, 2, valid[1])
        lex = norm(self.lexicon(self.lex_indices(ids, valid)))
        gates = F.dropout((self.lex_gate(x) - 1.5).sigmoid(), self.config.lex_dropout, self.training)
        initial, hints = self.lex_proj((lex*gates.unsqueeze(-1)).flatten(2)).split(
            (x.size(-1), self.config.rank), -1)
        start = x = x + initial
        skips, loads, losses = [], [], []
        v0 = None
        penalty = x.new_zeros(())
        depth = len(self.layers)
        run = Block.forward if cu is None else self.fast_block
        history = starts if cu is not None and self.layers[0].fused is not None else valid
        cos, sin = self.cos[:t], self.sin[:t]
        for i, block in enumerate(self.layers):
            if self.chunks is not None and i == depth//2:
                x, penalty, _ = self.chunks(x, starts, cos, sin, mask, cu, block.flash, ids)
            j = depth-1-i
            if j < depth//2:
                x = x + self.skip[j]*skips[j]
            y, v0, aux, load = run(block, x, start, hints, history, cos, sin, v0, mask, cu, factor)
            if self.training and self.config.residual_dropout:
                y = x + F.dropout(y-x, self.config.residual_dropout)
            x = y
            if i < depth//2:
                skips.append(x)
            losses.append(aux)
            loads.append(load)
        penalties = .005*torch.stack(losses).mean() + self.config.boundary_weight*penalty
        return norm(x), mask, starts, penalties, torch.stack(loads)

    def objective(self, rows, row_weights, cu=None, factor=None, z_loss=1e-4):
        ids, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
        nll, log_z, penalties, loads = self.branches(ids, y, cu, factor)
        loss = (nll.mean(1)*row_weights).mean() + penalties + z_loss*log_z.square().mean()
        return loss, nll.detach(), loads
