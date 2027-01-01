# SPDX-License-Identifier: Apache-2.0
"""Referencia del siguiente token a partir de lotes ya entrenados."""

import numpy as np
import torch

from .modeling_innovation import TOP, V

TAU = 8.0


class Book:
    """Streaming counts on CPU. Only O(V * TOP) coefficients travel to the GPU.

    Two backends give identical counts and tie breaking. The full run holds a 1 GiB
    int32 histogram in RAM. Small tests use sorted sparse keys.
    """

    def __init__(self, dense=False):
        self.pos = 0
        self.uni = np.zeros(V, np.int64)
        self.counts = np.zeros(V * V, np.int32) if dense else None
        self.keys = []

    def advance(self, rows, end):
        if not self.pos <= end <= len(rows):
            raise ValueError("Prefijo no monótono o incompleto")
        for a in range(self.pos, end, 1024):
            chunk = rows[a : min(a + 1024, end)]
            x = chunk[:, :-1].astype(np.int32)
            y = chunk[:, 1:]
            self.uni += np.bincount(y.ravel(), minlength=V)
            codes = (x * V + y).ravel()
            if self.counts is None:
                self.keys.append(codes)
            else:
                np.add.at(self.counts, codes, 1)
        self.pos = end

    def leaders(self):
        # Descending count, ascending token in ties. Discard singletons.
        ids = np.zeros((V, TOP), np.int64)
        hits = np.zeros((V, TOP), np.float64)
        totals = np.zeros(V, np.float64)
        if self.counts is None:
            if self.keys:
                key, c = np.unique(np.concatenate(self.keys), return_counts=True)
                x, y = key // V, key % V
                totals = np.bincount(x, weights=c, minlength=V)
                keep = c > 1
                x, y, c = x[keep], y[keep], c[keep]
                p = np.lexsort((y, -c, x))
                x, y, c = x[p], y[p], c[p]
                if len(x):
                    j = np.arange(len(x))
                    rank = j - np.maximum.accumulate(np.where(np.r_[True, x[:-1] != x[1:]], j, 0))
                    ok = rank < TOP
                    ids[x[ok], rank[ok]] = y[ok]
                    hits[x[ok], rank[ok]] = c[ok] - 1
        else:
            t = torch.from_numpy(self.counts).view(V, V)
            # Float64 represents the encoded integers exactly (< 2^44).
            rank = torch.arange(V, dtype=torch.float64)
            for a in range(0, V, 256):
                r = slice(a, a + 256)
                part = t[r]
                totals[r] = part.sum(1).numpy()
                ix = (part.double().mul_(V).sub_(rank)).topk(TOP, dim=1).indices
                h = (part.gather(1, ix) - 1).clamp_min_(0)
                ids[r] = ix.masked_fill(h == 0, 0).numpy()
                hits[r] = h.numpy()
        hits[:2] = 0.0
        return ids, hits, totals

    def reference(self):
        u = (self.uni + 0.5) / (self.uni.sum() + V * 0.5)
        ids, hits, total = self.leaders()
        mass = hits / (total[:, None] + TAU)
        rest = 1.0 - mass.sum(1)
        if not np.all(rest > 0):
            raise ValueError("Referencia sin soporte completo")
        # pi(y|x) = rest[x] * u[y] + mass[x,y]. The row constant
        # log(rest[x]) cancels in softmax, even with a context-only exponent.
        bump = np.log1p(mass / (rest[:, None] * u[ids]))
        logs = np.log(u)
        return {"ids": ids, "mass": mass, "rest": rest, "u": u, "logu": logs - logs.mean(), "lift": bump}


def refresh_step(completed):
    if completed < 1:
        return 0
    return (1 << (completed.bit_length() - 1)) if completed < 256 else (completed // 256) * 256
