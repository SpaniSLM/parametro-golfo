"""One decoder trunk, with independent MoE and causal-copy switches."""

import hashlib

import torch
import torch.nn.functional as F
from torch import nn

EOS = 1


def rotary(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return (x.float() * cos + torch.cat((-right, left), dim=-1).float() * sin).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, width, heads, kv_heads):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, width // heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.o = nn.Linear(width, width, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        q = self.q(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(rotary(q, cos, sin), rotary(k, cos, sin), v,
                                           is_causal=True, enable_gqa=self.heads != self.kv_heads)
        return self.o(y.transpose(1, 2).reshape(b, t, d))


class FeedForward(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down(self.up(x).relu().square())


def expert_mm(x, bank, ends):
    if x.is_cuda:
        return F.grouped_mm(x.to(torch.bfloat16).contiguous(), bank.to(torch.bfloat16).mT, offs=ends)
    chunks = x.split(torch.diff(ends, prepend=ends.new_zeros(1)).tolist(), dim=0)
    return torch.cat([F.linear(chunk, weight) for chunk, weight in zip(chunks, bank)], dim=0)


class Experts(nn.Module):
    def __init__(self, width, expert_width, shared_width, experts, top_k):
        super().__init__()
        self.experts, self.top_k = experts, top_k
        self.router = nn.Linear(width, experts, bias=False)
        self.register_buffer('routing_bias', torch.zeros(experts))
        self.shared = FeedForward(width, shared_width)
        self.expert_up = nn.Parameter(torch.empty(experts, expert_width, width))
        self.expert_down = nn.Parameter(torch.empty(experts, width, expert_width))

    def forward(self, x):
        flat = x.flatten(0, 1)
        # Compute routing scores and normalization in FP32, even under autocast.
        with torch.autocast(x.device.type, enabled=False):
            logits = F.linear(flat.float(), self.router.weight.float())
            probabilities = logits.softmax(dim=-1)
            chosen = (logits + self.routing_bias).topk(self.top_k, dim=-1).indices
            gate = probabilities.gather(-1, chosen)
            gate = gate / gate.sum(-1, keepdim=True).clamp_min(1e-12)
        routes = chosen.flatten()
        counts = torch.zeros(self.experts, device=x.device, dtype=torch.int32).scatter_add_(
            0, routes, torch.ones_like(routes, dtype=torch.int32))
        ends = counts.cumsum(0, dtype=torch.int32)
        order = routes.argsort()
        grouped = flat.index_select(0, order // self.top_k)
        routed = expert_mm(grouped, self.expert_up, ends).relu().square()
        routed = expert_mm(routed, self.expert_down, ends)
        routed = torch.empty_like(routed).index_copy(0, order, routed).view(flat.size(0), self.top_k, -1)
        mixed = (routed * gate.to(routed.dtype).unsqueeze(-1)).sum(dim=1).view_as(x)
        balance = self.experts * (counts.float() * probabilities.mean(dim=0)).sum() / routes.numel()
        return self.shared(x) + mixed, balance, counts


class Block(nn.Module):
    def __init__(self, width, heads, kv_heads, dense_width, expert_width, shared_width, experts, top_k, moe):
        super().__init__()
        self.moe = moe
        self.attn_norm = nn.RMSNorm(width, eps=1e-5)
        self.ffn_norm = nn.RMSNorm(width, eps=1e-5)
        self.attn = Attention(width, heads, kv_heads)
        self.ffn = (Experts(width, expert_width, shared_width, experts, top_k) if moe
                    else FeedForward(width, dense_width))

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        normalized = self.ffn_norm(x)
        if self.moe:
            y, aux, counts = self.ffn(normalized)
            return x + y, aux, counts
        return x + self.ffn(normalized), None, None


def copy_mask(ids):
    eos = ids.eq(EOS)
    segment = eos.long().cumsum(1)
    t = torch.arange(ids.size(1), device=ids.device)
    return ((segment[:, :, None] == segment[:, None, :]) & (t[:, None] >= t[None, :]) & ~eos[:, None, :])


class CopyHead(nn.Module):
    def __init__(self, width, copy_dim):
        super().__init__()
        self.scale = copy_dim ** -0.5
        self.qk = nn.Linear(width, 2 * copy_dim, bias=False)
        self.gate = nn.Linear(width, 1)

    def scores(self, hidden, ids):
        q, k = self.qk(hidden).chunk(2, dim=-1)
        return ((q @ k.transpose(1, 2)) * self.scale).float(), self.gate(hidden).float(), copy_mask(ids)

    def target_nll(self, hidden, ids, targets, nll):
        scores, gate, valid = self.scores(hidden, ids)
        gate = gate.squeeze(-1)
        hits = valid & ids[:, None, :].eq(targets[:, :, None])
        copy_logp = scores.masked_fill(~hits, -1e9).logsumexp(-1) - scores.masked_fill(~valid, -1e9).logsumexp(-1)
        copy_logp = torch.where(hits.any(-1), copy_logp, -torch.inf)
        mixed = torch.logaddexp(F.logsigmoid(-gate) - nll, F.logsigmoid(gate) + copy_logp)
        return -torch.where(valid.any(-1), mixed, -nll)

    def log_probs(self, hidden, ids, logits):
        scores, gate, valid = self.scores(hidden, ids)
        weights = scores.masked_fill(~valid, -1e9).softmax(-1).masked_fill(~valid, 0)
        copy_probs = torch.zeros_like(logits, dtype=torch.float32)
        copy_probs.scatter_add_(-1, ids[:, None, :].expand_as(weights), weights)
        copy_logp = copy_probs.masked_fill(copy_probs == 0, 1).log().masked_fill(copy_probs == 0, -torch.inf)
        vocab_logp = logits.float().log_softmax(-1)
        mixed = torch.logaddexp(F.logsigmoid(-gate) + vocab_logp, F.logsigmoid(gate) + copy_logp)
        return torch.where(valid.any(-1, keepdim=True), mixed, vocab_logp)


class Decoder(nn.Module):
    def __init__(self, *, moe=False, copy=False, vocab=16384, width=640, layers=12, heads=10, kv_heads=5,
                 dense_width=3072, expert_width=1024, shared_width=1024, experts=16, top_k=2,
                 context=1000, copy_dim=64, seed=101):
        super().__init__()
        self.use_moe, self.use_copy = moe, copy
        self.embedding = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, heads, kv_heads, dense_width, expert_width,
                                          shared_width, experts, top_k, moe) for _ in range(layers))
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.copy_head = CopyHead(width, copy_dim) if copy else None
        inv = 10000 ** (-torch.arange(0, width // heads, 2, dtype=torch.float32) / (width // heads))
        angle = torch.outer(torch.arange(context, dtype=torch.float32), inv)
        angle = torch.cat((angle, angle), dim=-1)
        self.register_buffer('cos', angle.cos(), persistent=False)
        self.register_buffer('sin', angle.sin(), persistent=False)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.is_meta:
                    continue
                # Identically named trunk parameters start identically in all arms.
                rng = torch.Generator(device=p.device).manual_seed(
                    seed ^ int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), 'little'))
                if name == 'copy_head.gate.bias':
                    p.fill_(-2)
                elif name == 'copy_head.gate.weight':
                    p.zero_()
                elif p.ndim >= 2:
                    residual = name.endswith(('attn.o.weight', 'down.weight', 'expert_down'))
                    p.normal_(0, 0.02 / ((2 * layers) ** 0.5 if residual else 1), generator=rng)
                else:
                    p.fill_(1)

    def trunk(self, ids):
        t = ids.size(1)
        x = self.embedding(ids)
        aux, loads = [], []
        for block in self.blocks:
            x, loss, counts = block(x, self.cos[:t], self.sin[:t])
            if self.use_moe:
                aux.append(loss)
                loads.append(counts)
        return self.norm(x), aux, loads

    def forward(self, ids, targets):
        hidden, aux, loads = self.trunk(ids)
        logits = F.linear(hidden, self.embedding.weight)
        nll = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction='none').view_as(targets)
        if self.copy_head is not None:
            nll = self.copy_head.target_nll(hidden, ids, targets, nll)
        balance = torch.stack(aux).mean() if self.use_moe else nll.new_zeros(())
        return nll.mean(), balance, torch.stack(loads) if self.use_moe else None

    def prediction_scores(self, ids):
        hidden, _, _ = self.trunk(ids)
        logits = F.linear(hidden, self.embedding.weight)
        return self.copy_head.log_probs(hidden, ids, logits) if self.copy_head is not None else logits

    @torch.no_grad()
    def update_router(self, loads, rate):
        for block, count in zip(self.blocks, loads):
            bias = block.ffn.routing_bias
            count = count.float()
            bias.add_((count.mean() - count).sign(), alpha=rate)
            bias.sub_(bias.mean()).clamp_(-2, 2)
