"""Causal scores for a frozen concordance and a ByteLevel word graph."""
import torch
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput


def word_keys(x, ids, inner):
    h = ids[x]
    k = h.clone()
    ok = h.ne(0) & inner[x]
    for i in range(1, 4):
        prev = F.pad(x, (i, 0), value=0)[:, :x.size(1)]
        ok = ok & ids[prev].ne(0)
        if i <= 2:
            k = k | ((ids[prev] * ok.long()) << (14 * i))
        else:
            k = k | (ok.long() << 42)
        ok = ok & inner[prev]
    return k


def attested(x, lex, limit):
    """Fixed-cap sparse representation of word edges. Token zero denotes a stop."""
    keys, ends = lex["lex_keys"], lex["lex_ends"]
    k = word_keys(x, lex["lex_id"], lex["lex_inner"])
    ix = torch.searchsorted(keys, k).clamp_max(keys.numel()-1)
    right = ends[ix].long()
    left = torch.where(ix == 0, 0, ends[(ix-1).clamp_min(0)].long())
    offsets = left[..., None] + torch.arange(limit, device=x.device)
    valid = (keys[ix] == k)[..., None] & (offsets < right[..., None])
    take = torch.where(valid, offsets, 0)
    symbols = lex["lex_values"][take].long()
    counts = lex["lex_counts"][take].float() * valid.float()
    return symbols, counts


def forbidden(x, lex):
    packed = lex["forbid"][x]
    shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
    return ((packed[..., None] >> shifts) & 1).reshape(*x.shape, -1).bool()


def spelling(x, lex, cap=256, floor=1., exponent=0.):
    """Additive bonuses up to a row-wise constant. No target is consulted."""
    ids, counts = attested(x, lex, cap)
    bonus = (counts >= floor).float()
    if exponent:
        bonus = bonus * ((counts.log1p()/4.).clamp_max(1.) ** exponent)
    stop = torch.where(ids[..., 0] == 0, bonus[..., 0], 0.)
    dense = -stop[..., None] * lex["lex_inner"].float()
    dense.scatter_add_(-1, ids, torch.where(ids > 0, bonus, 0.))
    return dense


def past_weights(x, evidence, prior, power):
    """The posterior at t depends only on observed losses up to t-1.

    A row starts fresh. EOS also starts a fresh segment. Centering against
    the first code cancels terms common to all candidates in the softmax.
    """
    centered = evidence - evidence[..., :1]
    past = F.pad(centered[:, :-1].double().cumsum(1), (0, 0, 1, 0))
    pos = torch.arange(x.size(1), device=x.device)
    starts = torch.where(x <= 1, pos, 0).cummax(-1).values
    past = past - past.gather(1, starts[..., None].expand_as(past))
    return (power * past + past.new_tensor(prior).log()).softmax(-1).float()


def seen_tokens(x, base):
    """Binary occurrence, counting only j after the separator and j <= t."""
    t = x.size(1)
    pos = torch.arange(t, device=x.device)
    starts = torch.where(x <= 1, pos, 0).cummax(-1).values
    visible = (pos[None,None,:] <= pos[:,None]) & (pos[None,None,:] > starts[...,None])
    result = torch.zeros_like(base)
    return result.scatter_add_(-1, x[:,None].expand(-1,t,-1), visible.float()).clamp_max_(1.)


def domain_table(hist):
    """Eight fixed training histograms plus one neutral column."""
    total = hist.float().sum(0) + 1.
    general = total / total.sum()
    smooth = hist.float() + 10000. * general
    ratio = (smooth / smooth.sum(-1, keepdim=True)).log() - general.log()
    return torch.cat([torch.zeros_like(ratio[:1]), ratio.clamp(-4., 4.)], 0).T.contiguous()


def read_text(x, parts, lex, profile):
    """One finite mixture. The candidate scores are normalized over the vocabulary.

    Code is evaluated in two passes so the full product of candidate axes
    never needs to be stored for every token and vocabulary entry at once.
    """
    # (memory scale, direct copy, indirect copy, word bonus, prior)
    bank = [
        (1.0, 1.0, 1.0, 0.5, 0.3),
        (0.5, 1.0, 1.0, 0.5, 0.2),
        (0.5, 0.5, 1.0, 0.5, 0.15),
        (0.5, 1.0, 0.5, 0.5, 0.1),
        (1.0, 1.0, 1.0, 0.0, 0.05),
        (1.0, 1.0, 1.0, 1.0, 0.05),
        (0.25, 1.0, 1.0, 0.5, 0.1),
        (0.5, 0.5, 0.5, 0.5, 0.05),
    ]
    if profile != "low_r0.4":
        raise ValueError("Unsupported text profile")
    temperatures = [(0.9, 0.1), (0.95, 0.2), (1.0, 0.4), (1.05, 0.2), (1.1, 0.1)]
    domain_prior = [.5] + [.5/8]*8
    seen_prior = [.65, .35]
    rate = 0.4
    domain = domain_table(lex["hist"]) * .075
    tilt = domain.exp()
    # We model continuation inside a text. Keep a finite probability on
    # separators and invalid byte boundaries, even when they are unlikely.
    boundary = forbidden(x, lex).float().mul_(-5.545177444479562)
    boundary[..., :2] = -5.545177444479562
    bonus = spelling(x, lex)
    base, direct, following, memory = parts
    seen = seen_tokens(x, base)
    delta = 0.16183424272828312  # exp(.15) - 1
    # Observations are collected only to score past codes. past_weights
    # drops the last column and delays these quantities by one position.
    observed = F.pad(x[:, 1:], (0, 1))
    seen_y = seen.gather(-1, observed[..., None])
    tilt_y = domain[observed]

    def logits(m, d, c, strength):
        p = base.add(memory, alpha=m).add_(direct, alpha=d).add_(following, alpha=c)
        return p.clamp_min_(1.e-30).log_().add_(boundary).add_(bonus, alpha=strength)

    prior = []
    likelihood = []
    normalizers = []
    for m, d, c, strength, weight in bank:
        z = logits(m, d, c, strength)
        for inverse, prior_t in temperatures:
            pp = (z * inverse).softmax(-1)
            norm = pp @ tilt
            updated = norm + delta * ((pp * seen) @ tilt)
            normalizers.append((norm, updated))
            raw = pp.gather(-1, observed[..., None]).clamp_min(1.e-35).log() + tilt_y
            likelihood.extend([raw - norm.log(), raw + .15*seen_y - updated.log()])
            prior.extend([weight * prior_t * a * b for a in seen_prior for b in domain_prior])
    weights = past_weights(x, torch.cat(likelihood, -1), prior, rate)
    result = torch.zeros_like(base)
    i = 0
    shift = 1. + delta * seen
    for m, d, c, strength, _ in bank:
        z = logits(m, d, c, strength)
        for inverse, _ in temperatures:
            pp = (z * inverse).softmax(-1)
            norm, updated = normalizers[i]
            w0, w1 = weights[..., 18*i:18*(i+1)].split(9, -1)
            correction = (w0 / norm) @ tilt.T
            correction.addcmul_(shift, (w1 / updated) @ tilt.T)
            result.addcmul_(pp, correction)
            i += 1
    result.clamp_min_(1.e-35).log_()
    return result - result.logsumexp(-1, keepdim=True)


def past_window(x, value, width):
    """Sum value[i] for i < t, within the row, the document and the window."""
    pos = torch.arange(x.size(1), device=x.device)
    starts = torch.where(x <= 1, pos, 0).cummax(-1).values
    earliest = torch.maximum(starts, pos - width)
    prefix = F.pad(value[:, :-1].double().cumsum(1), (1, 0))
    return prefix - prefix.gather(1, earliest)


def archive_matches(x, keys, tags, slots=128):
    """Query older witnesses only. No target, user state or external data."""
    def past(i):
        return F.pad(x, (i, 0))[:, :x.size(1)]

    key = torch.zeros_like(x, dtype=torch.int64)
    valid = torch.ones_like(x, dtype=torch.bool)
    for i in range(8):
        tok = past(i)
        valid = valid & tok.gt(1)
        key = (key * 20011 + tok) & ((1 << 48) - 1)
    left = torch.searchsorted(keys, key << 14)
    right = torch.searchsorted(keys, (key + 1) << 14)
    count = (right - left) * valid
    offsets = torch.arange(slots, device=x.device)
    keep = (offsets < count[..., None])
    take = left[..., None] + count.clamp_min(slots)[..., None] * offsets // slots
    take = torch.where(keep, take, 0)
    proposed = keys[take] & 16383
    packed = tags[take]
    lengths = keep.int() * 8
    pos = 8
    for part, end in enumerate((10, 12, 16, 22, 32)):
        v = torch.zeros_like(key)
        for i in range(pos, end):
            tok = past(i)
            valid = valid & tok.gt(1)
            v = (v * 257 + tok) & 0x7fffffff
        pos = end
        keep = keep & valid[..., None] & (((packed >> (6 * part)) & 63) == (1 + v % 63)[..., None])
        lengths = torch.where(keep, end, lengths)
    longest = lengths.amax(-1)
    mask = lengths.eq(longest[..., None]) & longest[..., None].ge(8)
    return longest.long(), proposed, mask


def archive_weight(x, lp, length, proposed, mask, rows, minimum=8):
    """Fixed prior inspired by #283; every transition is delayed by one token."""
    obs = F.pad(x[:, 1:], (0, 1))
    seen_lp = lp.gather(-1, obs[..., None]).squeeze(-1).double()
    denom = mask.sum(-1).clamp_min(1).double()
    hits = ((proposed == obs[..., None]) & mask).sum(-1)
    delta = hits.double() / denom / seen_lp.exp().clamp_min(1.e-35) - 1.
    evidence = torch.where((length >= minimum) & (obs > 1),
                           torch.log1p(delta * .1).clamp(-.11, 4.), 0.)
    recent = past_window(x, evidence, 32).clamp(-3., 6.)
    # Surprise of the already observed suffix, with no cross-EOS evidence.
    mass = past_window(x, -seen_lp, length)
    size = seen_lp.new_tensor(rows * 1000).log()
    surprise = (mass + denom.log() - size).clamp(-14., 12.)
    linear = .30 * surprise + .30 * (length.double() - 4.).clamp_max(20.) - 3.3 + .5 * recent
    return linear.sigmoid().clamp_max(.93) * length.ge(minimum)


def short_matches(x, lex, eligible, slots=128):
    """Use a sparse trigram directory and three binary searches within each group.

    Within a group the records are ordered by context, then by continuation.
    The fourth to sixth tokens are exact. The seventh uses a seven-bit tag.
    """
    keys = lex["short_keys"]
    stops = lex["short_ends"]
    records = lex["short_records"]
    if not keys.numel():
        z = torch.zeros_like(x)
        return z, z[..., None], z[..., None].bool()
    past = [F.pad(x, (i, 0))[:, :x.size(1)].long() for i in range(7)]
    tri = (past[0] << 28) | (past[1] << 14) | past[2]
    ix = torch.searchsorted(keys, tri).clamp_max(keys.numel()-1)
    valid = eligible & keys[ix].eq(tri)
    for symbol in past[:5]:
        valid = valid & symbol.gt(1)
    lo = torch.where(ix == 0, 0, stops[(ix-1).clamp_min(0)]).long()
    hi = stops[ix].long()
    # Omit the low 14 bits (the predicted token) in every comparison.
    five = (past[3] << 35) | (past[4] << 21)
    six = five | (past[5] << 7)
    seven = six | (past[6] % 127 + 1)
    queries = torch.stack((five, five+(1 << 21), six, six+128, seven, seven+1), -1)
    left = lo[..., None].expand_as(queries)
    right = hi[..., None].expand_as(queries)
    # A group cannot be longer than the entire frozen table. Fixed iteration
    # count avoids host synchronization and input-dependent execution.
    for _ in range(records.numel().bit_length()):
        center = (left+right) >> 1
        less = (records[center.clamp_max(records.numel()-1)] >> 14) < queries
        active = left < right
        left = torch.where(active & less, center+1, left)
        right = torch.where(active & ~less, center, right)
    begin, stop = left[..., ::2], left[..., 1::2]
    ok5 = valid & stop[..., 0].gt(begin[..., 0])
    ok6 = ok5 & past[5].gt(1) & stop[..., 1].gt(begin[..., 1])
    ok7 = ok6 & past[6].gt(1) & stop[..., 2].gt(begin[..., 2])
    ix = (ok6.long() + ok7.long())[..., None]
    start = begin.gather(-1, ix)
    count = (stop.gather(-1, ix)-start)*ok5[..., None]
    offsets = torch.arange(slots, device=x.device)
    keep = offsets < count
    addresses = start + offsets * count.clamp_min(slots) // slots
    ids = records[torch.where(keep, addresses, 0)] & 16383
    return (5+ix.squeeze(-1))*ok5, ids, keep


def blend(x, lp, length, proposed, mask, rows, minimum):
    """Mix a normalized distribution of matching training continuations."""
    weight = archive_weight(x, lp, length, proposed, mask, rows, minimum)
    # The scatter counts integers. Float32 addition is exact for 128 votes.
    counts = torch.zeros_like(lp)
    counts.scatter_add_(-1, proposed, mask.float())
    per_vote = weight / mask.sum(-1).clamp_min(1)
    p = lp.exp().mul_((1. - weight).float()[..., None])
    p.addcmul_(counts, per_vote.float()[..., None])
    p.clamp_min_(1.e-35).log_()
    return torch.where(length[..., None].ge(minimum), p - p.logsumexp(-1, keepdim=True), lp)


def recall_older(x, lp, lex, rows):
    """Always give precedence to the frozen long-match rule."""
    keys, tags = lex["older_keys"], lex["older_tags"]
    if keys.numel():
        length, proposed, mask = archive_matches(x, keys, tags)
        lp = blend(x, lp, length, proposed, mask, rows, 8)
    else:
        length = torch.zeros_like(x)
    if "short_keys" not in lex or not lex["short_keys"].numel():
        return lp
    shorter = short_matches(x, lex, length.eq(0))
    return blend(x, lp, *shorter, rows, 5)


class ReadoutMixin:
    """Inference-only extension of the trained model. No learned parameters."""

    def __init__(self, config):
        super().__init__(config)
        types = {"forbid": torch.uint8, "lex_id": torch.int64, "lex_inner": torch.bool,
                 "lex_keys": torch.int64, "lex_ends": torch.int32,
                 "lex_values": torch.int16, "lex_counts": torch.int32, "hist": torch.int64,
                 "older_keys": torch.int64, "older_tags": torch.int32,
                 "short_keys": torch.int64, "short_ends": torch.int32, "short_records": torch.int64}
        if set(config.lexical_shapes) != set(types):
            raise ValueError("Incorrect word graph schema")
        for k, dtype in types.items():
            self.register_buffer(k, torch.empty(config.lexical_shapes[k], dtype=dtype))

    def row_distribution(self, x, neural_only):
        """FP32 sources, with double-precision accumulation of colliding votes.

        A token can be copied from multiple positions. The order of floating
        point atomic additions on a GPU is not fixed, so guard those three
        reductions before returning to FP32 for the normalized scores.
        """
        h, w_lm, mos, w_mos, pi, ptr, null, suffix, cont, branches = self.distributions(
            x, aux=False, use_grouped_mm=False
        )
        l1, z1, l2, z2 = self._compute_gen_logprobs_chunk(h, w_lm, mos, w_mos, pi)
        p = pi[..., :1] * l1.softmax(-1) + pi[..., 1:] * l2.softmax(-1)
        wg = branches[..., :1]
        direct = torch.zeros_like(ptr[:, 0])
        for i in range(4):
            wi = branches[..., 1+i:2+i]
            wg = wg + wi * null[:, i].unsqueeze(-1)
            if i < 3:
                direct = direct + wi * ptr[:, i]
        following = branches[..., 4:5] * ptr[:, 3]
        for j, weights in enumerate(suffix):
            following = following + branches[..., 5+j:6+j] * weights
        # A separate accumulation per source gives deterministic reductions
        # and lets the finite reader apply different strengths to each one.
        def collect(index, weight):
            bucket = torch.zeros_like(p, dtype=torch.float64)
            bucket.scatter_add_(-1, index, weight.double())
            return bucket.float()

        base = p * wg
        copied = collect(x[:, None].expand_as(direct), direct)
        continued = collect(cont[:, None].expand_as(following), following)
        if not neural_only:
            mem = self.memory
            n, support, proposed, votes, mask = lookup_memory(x, mem.keys, mem.ends, mem.values)
            observed = F.pad(x[:, 1:], (0, 1))
            hits = (mask & votes[..., None, :].eq(observed[..., None, None])).sum(-1)
            lp, obs_lp = proposal_and_observation(l1, z1, l2, z2, pi, proposed, observed).unbind(-1)
            history = previous_observations(x, hits, n, obs_lp)
            w = mem(x, h, branches, n, support, history, lp).exp()
            base.mul_(w[..., :1])
            copied.mul_(w[..., :1])
            continued.mul_(w[..., :1])
            weights = w[..., 1:] / n.float().clamp_min(1.)
            mass = (mask * weights[..., None]).sum(-2)
            memory = collect(votes, mass)
        else:
            memory = torch.zeros_like(base)
        return base, copied, continued, memory

    def forward(self, input_ids, labels=None, neural_only=False, **kwargs):
        length = input_ids.size(1)
        capacity = self.config.max_position_embeddings
        if not 0 < length <= capacity:
            raise ValueError("Input length outside the configured context window")
        lex = {k: getattr(self, k) for k in self.config.lexical_shapes}
        rows = []
        # A fixed shape avoids a change of GEMM tiling when another example
        # is batched or a prefix is shortened. All future positions, including
        # the added separators, are invisible to earlier predictions.
        for x in input_ids.split(1, dim=0):
            if length < capacity:
                x = F.pad(x, (0, capacity - length), value=self.config.eos_token_id)
            parts = self.row_distribution(x, neural_only)
            result = read_text(x, parts, lex, self.config.lexical_profile)
            if not neural_only:
                result = recall_older(x, result, lex, self.config.memory_rows)
            rows.append(result[:, :length].contiguous())
            del parts, result
        logits = rows[0] if len(rows) == 1 else torch.cat(rows, 0)
        loss = None
        if labels is not None:
            loss = F.nll_loss(logits[:, :-1].reshape(-1, logits.size(-1)),
                              labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logits)
