"""V7 input residual, fine-grained routing and step schedule.

The optimizer extends Quijote V5's adaptation of FrontierOptim (Pícaro,
ArthurOstapenko, b42cb26, Apache-2.0). See README.md for design references.
"""
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from protocol import VOCAB
from q5_data import byte_pieces
from q5_optim import Optim5
from q5_training import SEED, update


class ByteResidual(nn.Module):
    """Compose the input vocabulary once per training forward, never across pieces."""
    def __init__(self, embedding):
        super().__init__()
        # Do not register the same table twice or move it to another optimizer group.
        self.base = SimpleNamespace(emb=embedding)
        vocab, width = embedding.weight.shape
        assert vocab == VOCAB
        channels = 64
        pieces = byte_pieces()[2:]
        # Radius 3 + 1. Four padding positions isolate neighbouring vocabulary items.
        stream = [256] * 4
        for raw in pieces:
            stream.extend(raw)
            stream.extend([256] * 4)
        ids = torch.tensor(stream, dtype=torch.long)
        self.register_buffer("ids", ids, persistent=False)
        self.register_buffer("valid", (ids != 256).nonzero().flatten(), persistent=False)
        self.register_buffer("lengths", torch.tensor(list(map(len, pieces))), persistent=False)
        self.bytes_emb = nn.Embedding(257, channels, padding_idx=256)
        # Preserve parameter names and the original initialization RNG sequence.
        # The single-scale first convolution was replaced after creating the branches.
        self.cnn = nn.Sequential(nn.Conv1d(channels, channels, 3, padding=1, bias=False),
                                 nn.GELU(),
                                 nn.Conv1d(channels, channels, 3, padding=1, bias=False),
                                 nn.GELU())
        self.proj = nn.Linear(channels, width, bias=False)
        self.ramas = nn.ModuleList(nn.Conv1d(channels, c, k, padding=k//2, bias=False)
                                   for c, k in [(16, 3), (32, 5), (16, 7)])
        self.cnn[0] = nn.Identity()
        nn.init.normal_(self.proj.weight, std=.02 / channels**.5)
        self.extra_flops = 3 * (len(ids)*(16*channels**2 + 16*channels)
                                + len(self.valid)*channels
                                + (vocab-2)*(2*channels*width + channels + width))

    def table(self):
        x = self.bytes_emb(self.ids).T.unsqueeze(0)
        x = torch.cat([branch(x) for branch in self.ramas], dim=1)
        y = self.cnn(x).squeeze(0).T.index_select(0, self.valid)
        pooled = torch.segment_reduce(y.float(), "mean", lengths=self.lengths)
        w = self.base.emb.weight
        return torch.cat((w[:2], w[2:] + self.proj(pooled)), dim=0)


def attach(net):
    net.bclr = ByteResidual(net.tokens)

    def compose(module, inputs, output):
        return F.embedding(inputs[0], net.bclr.table())

    return net.tokens.register_forward_hook(compose)


@torch.no_grad()
def split_experts(net):
    """Split every expert into its two channel halves; retain the shared FFN."""
    cfg = net.config
    d, w, n = cfg.hidden_size, cfg.expert_dim, cfg.experts
    assert w % 2 == 0 and cfg.topk == 2
    cfg.experts, cfg.expert_dim, cfg.topk = 2*n, w//2, 4
    for layer in net.layers:
        layer.experts, layer.topk = 2*n, 4
        layer.expand = nn.Parameter(layer.expand.reshape(2*n, w//2, d))
        layer.reduce = nn.Parameter(layer.reduce.reshape(n, d, 2, w//2).transpose(1, 2).reshape(2*n, d, w//2))
        router = nn.Linear(d, 2*n, bias=False)
        nn.init.normal_(router.weight, std=.02)
        router.weight[::2].copy_(layer.router.weight)
        layer.router = router
        layer.router_bias = layer.router_bias.repeat_interleave(2)
        assert layer.up.out_features == layer.down.in_features == w


class ClockOptimizer(Optim5):
    def __init__(self, net, batch):
        super().__init__(net, batch)
        self.batch = batch
        group, = (g for g in self.adam.param_groups if any(p is net.lexicon.weight for p in g["params"]))
        assert len(group["params"]) == 1
        group["weight_decay"] = .03

    def scale(self, i, steps):
        p = max(0., (i/(steps-1)-.6)/.4)
        return min(1., (i+1)*self.batch/4096) * (.005 + .995*(1.-math.sqrt(p)))


def advance(net, opt, ema, data, i, horizon, *, batch):
    # Dropout draws are independent of log, export and restart boundaries.
    torch.manual_seed(SEED + i)
    return update(net, opt, ema, data, i, horizon, by_language=True, batch=batch)
