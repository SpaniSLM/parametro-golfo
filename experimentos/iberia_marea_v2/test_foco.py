"""Small independent checks of support, history, causal competition and gradients."""
from pathlib import Path
import unittest

import torch
from torch import nn

from foco import Focus, recent, focus_inputs
from formas import populate


class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(16384, 512)
        self.head = nn.Linear(512, 16384, bias=False)
        self.m = torch.randn(16384, 48)
        self.lex_inner = torch.arange(16384) % 2 == 0
        self.lex_id = torch.arange(16384)
        self.hist = torch.randint(0, 100000, (8, 16384))

    def _compose_morph_matrix(self):
        return self.m


class TestFoco(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        cls.net = Dummy()
        cls.seq = torch.tensor([[2, 4, 5, 2, 3, 1, 4, 6, 8, 4]])
        cls.parts = [(torch.randn(1, 10, 16384) * 2.).softmax(-1) / 4. for _ in range(4)]
        cls.q = sum(cls.parts).log()

    def test_recent(self):
        ids = torch.tensor([2, 4, 1, 8]).expand(10, -1)
        x = self.seq[0]
        a, b, c = recent(x, ids)
        for t, row in enumerate(ids.tolist()):
            start = max([-1] + [j for j in range(t+1) if x[j] <= 1])
            for i, value in enumerate(row):
                ix = [j for j in range(start+1, t+1) if x[j] == value]
                self.assertAlmostEqual(a[t,i].exp().item()-1., len(ix), places=5)
                self.assertEqual(c[t,i].item(), float(bool(ix)))
                self.assertAlmostEqual(b[t,i].item(), (1+t-ix[-1])**(-.5) if ix else 0., places=6)

    def test_normalization_and_gradient(self):
        focus = Focus()
        args = focus_inputs(self.net, focus, self.seq, self.parts, self.q)
        ids, original = args[:2]
        self.assertTrue(torch.equal(focus(*args), original))
        opt = torch.optim.AdamW(focus.parameters(), lr=.01)
        for _ in range(3):
            opt.zero_grad()
            loss = -focus(*args)[:, 1].mean()
            loss.backward()
            for p in focus.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
            self.assertTrue(all(p.grad is None for p in self.net.parameters()))
            opt.step()
        changed = focus(*args)
        self.assertFalse(torch.equal(changed, original))
        torch.testing.assert_close(original.exp().sum(-1), changed.exp().sum(-1), atol=1e-6, rtol=0.)
        pred = self.q[0].scatter(1, ids, changed)
        outside = torch.ones_like(pred, dtype=torch.bool).scatter_(1, ids, False)
        self.assertTrue(torch.equal(pred[outside], self.q[0][outside]))
        self.assertTrue(pred.logsumexp(-1).abs().max() < 2e-6)

    def test_no_future(self):
        focus = Focus()
        nn.init.normal_(focus.logit.weight)
        args = focus_inputs(self.net, focus, self.seq, self.parts, self.q)
        seq = self.seq.clone()
        seq[:, 5:] = 999
        ps = [u.clone() for u in self.parts]
        for p in ps:
            p[:, 5:] = p[:, 5:].roll(300, -1)
        alt = focus_inputs(self.net, focus, seq, ps, sum(ps).log())
        self.assertTrue(torch.equal(focus(*args)[:5], focus(*alt)[:5]))
        self.assertTrue(torch.equal(args[2][:5], alt[2][:5]))

    def test_forms(self):
        import os
        tok = os.environ.get("FOCO_TOKENIZER")
        if not tok:
            self.skipTest("set FOCO_TOKENIZER to the repository tokenizer.json")
        a = populate(Focus(), Path(tok))
        b = populate(Focus(), Path(tok))
        self.assertTrue(torch.equal(a.forms, b.forms))
        self.assertTrue(torch.equal(a.symbol_ids, b.symbol_ids))
        self.assertTrue(torch.isfinite(a.forms).all())
        self.assertGreater(torch.count_nonzero(a.symbol_ids).item(), 40000)
        self.assertFalse(a.symbol_ids[:2].any())


if __name__ == "__main__":
    unittest.main()
