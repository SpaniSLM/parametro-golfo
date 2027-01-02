"""Experimental causal read and copy modules for MoME, with no model imports.

Use positions, valid, allow = layout(ids, attention_mask, eos=1, need_mask=True).
Compute lengths = suffix_lengths(ids, allow, valid) once per forward if using both
modules. Pass lengths=lengths to the reader and the head. No persistent cache.

    x = reader(x, ids, emb.weight, allow, positions, valid, lengths=lengths)
    # ... remaining blocks and final norm ...
    logp = head(h, F.linear(h, emb.weight), ids, allow, positions, valid,
                targets, lengths=lengths)

As in CausalCopyPointerHead, targets are already shifted. Reduce -logp.mean()
for unpadded training. The target path returns B*T values. Dense attention still
costs O(B*T*T) and exact LM normalization reads all B*T*V supplied logits.
"""

import torch
import torch.nn.functional as F
from torch import nn


@torch.compiler.disable
def suffix_lengths(ids, allow, valid, max_order=8):
    """Exact capped suffix lengths for query t and earlier end s, zero elsewhere.

    Double the known span on each diagonal. Only a full match of the current
    span can extend into the previous span. The EOS prefix is unique within
    each document, so a strict equal pair can never straddle its boundary.
    """
    if not 1 <= max_order <= 255:
        raise ValueError("max_order must fit in a positive byte")
    match = ids[:, :, None].eq(ids[:, None, :])
    match &= allow.tril(-1)
    match &= valid[:, :, None]
    lengths = match.to(torch.uint8)
    span = 1
    while span < min(max_order, ids.size(1)):
        current = lengths[:, span:, span:]
        previous = lengths[:, :-span, :-span]
        # Cap before adding, including the final 128 + 128 byte overflow.
        if 2 * span > max_order:
            previous = previous.clamp_max(max_order - span)
        current.copy_(torch.where(current == span, current + previous, current))
        span *= 2
    return lengths


class CausalROSAReader(nn.Module):
    """Read the most recent continuation of the longest matching suffix."""

    def __init__(self, d, max_order=8):
        super().__init__()
        if not 1 <= max_order <= 255:
            raise ValueError("Expected max_order in [1, 255]")
        self.max_order = max_order
        self.length_gate = nn.Parameter(torch.zeros(max_order + 1, d))
        self.recency_gate = nn.Parameter(torch.zeros(d))

    def forward(self, x, ids, emb_weight, allow, positions, valid, *, lengths=None):
        """Shared lengths must be capped at exactly this reader's max_order."""
        if lengths is None:
            lengths = suffix_lengths(ids, allow, valid, self.max_order)
        # max returns the first tie, so search from the right. With no match
        # gather the query itself and set its residual to exactly zero.
        order, reverse_index = lengths.flip(-1).max(-1)
        query = torch.arange(ids.size(1), device=ids.device)
        source = torch.where(order > 0, ids.size(1) - reverse_index, query)
        token = ids.gather(1, source)
        distance = positions - positions.gather(1, source) + 1
        gate = F.embedding(order.long(), self.length_gate)
        gate = gate + distance.float().log1p().unsqueeze(-1) * self.recency_gate
        gate = gate.tanh() * (order > 0).unsqueeze(-1)
        return x + (gate * F.embedding(token, emb_weight)).to(x.dtype)


def _log_frequency(ids, allow, valid):
    """[b,t,s] = log(1 + count of ids[s] in its document through t).

    Count along the contiguous time axis before transposing. Symmetrizing
    the document mask includes occurrences *before* s, even for s == t.
    """
    same = ids[:, :, None].eq(ids[:, None, :])
    same &= allow | allow.mT
    same &= valid[:, None, :]
    return same.cumsum(-1, dtype=torch.float32).log1p_().mT


class _TargetLogProb(torch.autograd.Function):
    """Row-tiled LM log-softmax + gather, recomputing probabilities in backward.

    Saving the supplied logits by reference avoids retaining a second [B,T,V]
    log-softmax. Only the required logits gradient has that shape in backward.
    """

    @staticmethod
    def forward(ctx, logits, targets):
        ctx.save_for_backward(logits, targets)
        ctx.rows = min(1024, (targets.numel() + 1) // 2)
        chunks = logits.flatten(0, 1).split(ctx.rows)
        labels = targets.reshape(-1, 1).split(ctx.rows)
        values = [
            z.float().log_softmax(-1).gather(1, y) for z, y in zip(chunks, labels)
        ]
        return torch.cat(values).view(*targets.shape, 1)

    @staticmethod
    def backward(ctx, grad):
        logits, targets = ctx.saved_tensors
        result = torch.empty_like(logits, memory_format=torch.contiguous_format)
        rows = ctx.rows
        for z, y, g, out in zip(
            logits.flatten(0, 1).split(rows),
            targets.reshape(-1, 1).split(rows),
            grad.reshape(-1, 1).split(rows),
            result.flatten(0, 1).split(rows),
        ):
            delta = z.float().softmax(-1).neg_()
            delta.scatter_add_(1, y, torch.ones_like(g))
            out.copy_(delta.mul_(g))
        return result, None


def _attention(scores, mask):
    # A finite sentinel gives uniform rows when the entire branch is absent.
    # Their gate is exactly zero, including in the backward pass.
    return scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1)


class AdaptiveMultiBranchHead(nn.Module):
    """LM, four unigram heads, two neural induction heads, and exact 1..6-grams."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.hidden_size
        self.head_dim = cfg.pointer_dim
        self.qk = nn.Linear(d, 2 * 6 * self.head_dim, bias=False)
        self.head_mix = nn.Linear(d, 6)
        self.gate = nn.Linear(d, 4)
        self.order_scores = nn.Linear(d, 6)
        self.dist_slope = nn.Parameter(torch.tensor([-1.5, -0.5, 0.0, 0.5, -1.0, 0.5]))
        self.freq_slope = nn.Parameter(torch.tensor([-0.5, 0.0, 0.25, 0.5]))
        self.suffix_slope = nn.Parameter(torch.tensor(0.0))
        for layer in (self.head_mix, self.gate, self.order_scores):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.head_mix.bias)
        with torch.no_grad():
            self.gate.bias.copy_(torch.tensor([0.0, -3.0, -3.0, -3.0]))
            self.order_scores.bias.copy_(torch.tensor([0.0, 1.5, 3.0, 4.5, 6.0, 7.5]))

    def _pointer(self, q, k, mask, weights, slope, log_dist, frequency=None):
        scores = (q @ k.mT).float() * self.head_dim**-0.5
        scores = torch.addcmul(
            scores, -F.softplus(slope.float())[None, :, None, None], log_dist
        )
        if frequency is not None:
            scores = torch.addcmul(
                scores, self.freq_slope.float()[None, :, None, None], frequency[:, None]
            )
        attn = _attention(scores, mask[:, None])
        mix = weights.softmax(-1).transpose(1, 2).unsqueeze(-1)
        return (attn * mix).sum(1)

    def forward(
        self, h, lm_logits, ids, allow, positions, valid, targets=None, *, lengths=None
    ):
        """Return [B,T,V] or [B,T,1] log probabilities, as in the MoME pointer.

        Use right/left padded sequences. Shared suffix lengths require cap >= 6.
        """
        if lengths is None:
            lengths = suffix_lengths(ids, allow, valid, 6)
        exact = lengths > 0
        has_match = exact.any(-1)
        can_induce = valid & (positions > 0)
        strict = allow.tril(-1) & can_induce[:, :, None]
        available = torch.stack(
            (torch.ones_like(valid), valid, can_induce, has_match), -1
        )
        log_gate = (
            self.gate(h).float().masked_fill(~available, -torch.inf).log_softmax(-1)
        )
        _, unigram, induction, suffix = log_gate.exp().split(1, -1)

        # Distance is independent of the batch for contiguous left/right padding.
        t = torch.arange(ids.size(1), device=ids.device, dtype=torch.float32)
        log_dist = (t[:, None] - t).clamp_min_(0).log1p_()
        q, k = self.qk(h).unflatten(-1, (2, 6, self.head_dim)).unbind(2)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        weights = self.head_mix(h).float()
        copy = self._pointer(
            q[:, :4],
            k[:, :4],
            allow,
            weights[..., :4],
            self.dist_slope[:4],
            log_dist,
            _log_frequency(ids, allow, valid),
        )
        fuzzy = self._pointer(
            q[:, 4:], k[:, 4:], strict, weights[..., 4:], self.dist_slope[4:], log_dist
        )

        # Order n scores all continuations whose longest matching suffix is n.
        # This is equivalent to cumulative per-order bonuses, with one gather.
        order_scores = F.pad(self.order_scores(h).float(), (1, 0))
        scores = order_scores.gather(-1, lengths.clamp_max(6).long())
        scores = scores - F.softplus(self.suffix_slope.float()) * log_dist
        continuation = fuzzy * induction + _attention(scores, exact) * suffix

        # Shift probabilities, not token ids. All three branches now point at
        # ids[s], requiring only one scatter (or a row reduction in training).
        mass = copy * unigram + F.pad(continuation[:, :, :-1], (1, 0))
        if targets is None:
            lm = lm_logits.float().log_softmax(-1)
            prob = torch.zeros_like(lm).scatter_add_(
                -1, ids[:, None, :].expand_as(mass), mass
            )
        else:
            lm = _TargetLogProb.apply(lm_logits, targets)
            prob = (mass * ids[:, None, :].eq(targets[:, :, None])).sum(
                -1, keepdim=True
            )
        log_copy = (
            prob.clamp_min(torch.finfo(prob.dtype).tiny)
            .log()
            .masked_fill(prob == 0, -torch.inf)
        )
        return torch.logaddexp(lm + log_gate[..., :1], log_copy)
