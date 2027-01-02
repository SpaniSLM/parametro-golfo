"""Causal competition among the 32 most probable symbols, with a fixed tail.

The *only* trainable part of the second stage is Focus. Its inputs describe
the current distribution, the observed prefix and the frozen model's own
dictionaries. No likelihood of a target is needed to score a candidate.
"""
import torch
from torch import nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput


def recent(x, ids):
    """Occurrence and distance features. x is one row. Include x[t], never x[t+1]."""
    p = torch.arange(x.numel(), device=x.device)
    start = torch.where(x <= 1, p, -1).cummax(0).values
    visible = (p[None] <= p[:, None]) & (p[None] > start[:, None])
    hits = ids[:, :, None].eq(x) & visible[:, None]
    count = hits.sum(-1, dtype=torch.int32)
    # A masked maximum can be obtained from the first True in reversed order.
    distance = hits.flip(-1).to(torch.uint8).argmax(-1) + (p + 1 - x.numel())[:, None]
    recency = torch.where(count > 0, (distance.float().clamp_min(0) + 1.).rsqrt(), 0.)
    return count.float().log1p(), recency, (count > 0).float()


def competition(logp, ids, symbols, matrices):
    """Rival weights and lexical pressure, at one position at a time."""
    k = ids.size(-1)
    diag = torch.eye(k, dtype=torch.bool, device=ids.device)[None]
    other = (~diag).float()
    weights = logp.exp()[:, None] * other
    features = []
    bias = torch.zeros_like(weights)
    # Equal surface, equal first or last three bytes, or equal first byte.
    for j, scale in enumerate((1.5, 1., .5, .25)):
        a = symbols[ids, j]
        same = (a[:, None] == a[:, :, None]) & (a[:, :, None] != 0)
        features.append((same * weights).sum(-1).sqrt())
        bias.add_(same.float(), alpha=scale)
    for m in matrices:
        # Accumulate cosine similarities without crossing a row or position.
        e = m[ids]
        dist = torch.bmm(e, e.mT)
        features.extend(((dist * weights).sum(-1), (dist * other).amax(-1)))
        bias.add_(dist, alpha=1.5)
    rivals = (.65 * logp[:, None] + bias).masked_fill(diag, -torch.inf).softmax(-1)
    return torch.stack(features, -1), rivals


@torch.no_grad()
def focus_inputs(net, focus, x, parts, q):
    """Build frozen features for a *single* context. No target argument."""
    if x.size(0) != 1 or q.shape[:2] != x.shape or q.dtype != torch.float32:
        raise ValueError("Expected one FP32 context")
    x, q = x[0], q[0]
    lp, ids = q.topk(32, dim=-1, sorted=True)
    p = lp.exp()
    t, k = ids.shape
    src = torch.stack([u[0].gather(1, ids) for u in parts], -1)
    initial = src.sum(-1).clamp_min(1.e-30)
    ratios = src / initial[..., None]
    masses = torch.stack([u[0].sum(-1) for u in parts], -1)
    mass = p.sum(-1, keepdim=True)
    top = lp[:, :1]
    gap = (top - lp[:, 1:2]).clamp_max(12.)
    entropy = -(q.exp() * q).sum(-1, keepdim=True)
    rank = torch.arange(k, device=ids.device, dtype=torch.float32).expand(t, k)
    previous = recent(x, ids)
    freq = net.hist.float().sum(0).log1p()
    matrix = tuple(F.normalize(z.float(), dim=1) for z in
                   (net.tokens.weight, net.head.weight, net._compose_morph_matrix()))
    lexical, rivals = competition(lp, ids, focus.symbol_ids, matrix)
    globals_ = torch.cat((mass, top / 4., gap / 4., entropy / 4., masses,
                          focus.forms[x, :4], x[:, None].le(1).float()), -1)
    local = torch.stack((p, (lp / 6.).clamp_min(-4.), ((lp - top) / 5.).clamp_min(-4.),
                         (lp - initial.log()).clamp(-4., 4.), rank.log1p(), rank.eq(0).float(),
                         *previous, freq[ids] / 10., net.lex_inner[ids].float(),
                         net.lex_id[ids].ne(0).float(), ids.eq(x[:, None]).float()), -1)
    # 13 local + 13 global + 10 lexical + 4 ratios + 4 source probabilities
    # + 12 shape indicators = 56 quantities, in addition to the projections.
    raw = torch.cat((local, globals_[:, None].expand(t, k, -1), lexical, ratios,
                     src.sqrt(), focus.forms[ids]), -1)
    return ids, lp, raw, rivals, matrix


class Focus(nn.Module):
    """Compare a candidate with its weighted rivals and with the entire list."""

    def __init__(self):
        super().__init__()
        self.register_buffer("forms", torch.zeros(16384, 12))
        self.register_buffer("symbol_ids", torch.zeros(16384, 4, dtype=torch.int32))
        self.proj = nn.ModuleList(nn.Linear(width, out, bias=False)
                                  for width, out in ((512, 16), (512, 16), (48, 8)))
        self.node = nn.Linear(96, 64)
        self.compare = nn.Linear(64 * 3, 64)
        self.update = nn.Linear(64, 32)
        self.logit = nn.Linear(32, 1, bias=False)
        nn.init.zeros_(self.logit.weight)

    def forward(self, ids, lp, raw, rivals, matrix):
        # The embeddings are frozen. Only their small projections are trained.
        z = [(layer(table) * (table.shape[1] ** .5))[ids]
             for layer, table in zip(self.proj, matrix)]
        a = F.silu(self.node(torch.cat([raw, *z], -1)))
        competitor = torch.bmm(rivals, a)
        average = torch.bmm(lp[:, None].softmax(-1), a)
        b = self.compare(torch.cat((a, a - competitor, a - average), -1))
        value = self.logit(F.silu(self.update(a + F.silu(b)))).squeeze(-1)
        shift = 1.5 * (value / 1.5).tanh()
        # Subtract the change in log Z on this support only. No mass comes
        # from or goes to the tail. Initial zero weights are an exact identity.
        changed = lp + shift
        return changed - (changed.logsumexp(-1, keepdim=True) - lp.logsumexp(-1, keepdim=True))


class FocusMixin:
    """Final checkpoint only. Keep the unmodified reader at the earlier cuts."""

    def __init__(self, config):
        super().__init__(config)
        self.focus = Focus()

    def forward(self, input_ids, labels=None, neural_only=False, **kwargs):
        length = input_ids.size(1)
        capacity = self.config.max_position_embeddings
        if not 0 < length <= capacity:
            raise ValueError("Input length outside the configured context window")
        lex = {k: getattr(self, k) for k in self.config.lexical_shapes}
        rows = []
        for x in input_ids.split(1, dim=0):
            if length < capacity:
                x = F.pad(x, (0, capacity - length), value=self.config.eos_token_id)
            parts = self.row_distribution(x, neural_only)
            q = read_text(x, parts, lex, self.config.lexical_profile)
            if not neural_only:
                if "older_keys" in lex:
                    q = recall_older(x, q, lex, self.config.memory_rows)
                args = focus_inputs(self, self.focus, x, parts, q)
                q = q[0].scatter(-1, args[0], self.focus(*args))[None]
                del args
            rows.append(q[:, :length].contiguous())
            del parts, q
        logits = rows[0] if len(rows) == 1 else torch.cat(rows, 0)
        loss = None
        if labels is not None:
            loss = F.nll_loss(logits[:, :-1].reshape(-1, logits.size(-1)),
                              labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logits)
