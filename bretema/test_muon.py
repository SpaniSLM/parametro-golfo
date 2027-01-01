import copy
import unittest

import torch

from .muon import BatchedMuon


class MuonTest(unittest.TestCase):
    def test_batch(self):
        torch.manual_seed(101)
        xs = [torch.randn(*dims) for dims in [(48, 24), (24, 48), (32, 32)]*4]
        ys = copy.deepcopy(xs)
        reference = torch.optim.Muon(xs, ns_steps=3, lr=.01, weight_decay=.02)
        grouped = BatchedMuon(ys, ns_steps=3, lr=.01, weight_decay=.02)
        for step in range(4):
            for i, (x, y) in enumerate(zip(xs, ys)):
                x.grad = y.grad = torch.randn_like(x) if i else torch.zeros_like(x)
            for opt in (reference, grouped):
                opt.param_groups[0]["momentum"] = .85 + step*.02
                opt.step()
            for x, y in zip(xs, ys):
                torch.testing.assert_close(x, y, rtol=0, atol=1e-6)
                torch.testing.assert_close(reference.state[x]["momentum_buffer"],
                                           grouped.state[y]["momentum_buffer"])
            if step == 1:
                saved = grouped.state_dict()
                grouped = BatchedMuon(ys)
                grouped.load_state_dict(saved)
