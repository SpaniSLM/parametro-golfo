"""Pruebas de causalidad y equivalencia entre entrenamiento e inferencia."""
import unittest
import torch
import torch.nn.functional as F

from .modeling_bretema import BretemaConfig, BretemaLM


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.model = BretemaLM(BretemaConfig(width=32, heads=2, layers=2, mlp=64,
            lexical=8, buckets=[64, 32, 16], vocab_size=128, pointer=8))
        self.ids = torch.tensor([[2, 3, 5, 2, 3, 6, 1, 2, 3, 2, 3],
                                 [5, 9, 2, 1, 1, 6, 6, 6, 8, 2, 8]])

    def test_history(self):
        block = self.model.blocks[0]
        with torch.no_grad():
            block.history.fill_(.7)
        x = torch.randn(1, 6, 32)
        first = torch.tensor([[False,True,True,False,False,True]])[...,None]
        second = torch.tensor([[False,False,True,False,False,False]])[...,None]
        actual = block.contextual(x,(first,second))
        expected = x.clone()
        factor = .5*torch.tanh(torch.tensor(.7))
        for t, j in [(1,0),(2,0),(5,4)]:
            expected[:,t] += factor*(x[:,j]-x[:,t])
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(block.contextual(x[:,:1], (first[:,:1],second[:,:1])),x[:,:1])

    def test_prefix(self):
        with torch.no_grad():
            for block in self.model.blocks:
                block.history.uniform_(-1,1)
        full = self.model(self.ids).logits
        torch.testing.assert_close(full.exp().sum(-1), torch.ones_like(full[..., 0]))
        for i in range(1, self.ids.size(1)):
            torch.testing.assert_close(self.model(self.ids[:, :i]).logits, full[:, :i],
                                       rtol=2e-5, atol=2e-5)

    def test_suffix(self):
        doc = (self.ids == 1).cumsum(1)
        allowed = (doc.unsqueeze(2) == doc.unsqueeze(1)).tril() & (self.ids != 1).unsqueeze(1)
        dist, found = self.model.continuation(self.ids, allowed)
        self.assertEqual(dist[0, 4, 2].item(), 1.)
        self.assertFalse(found[0, 8].item())
        self.assertEqual(dist.triu(1).sum().item(), 0.)

    def test_loss_and_gradient(self):
        x, y = self.ids[:, :-1], self.ids[:, 1:]
        weights = torch.tensor([.8, 1.5])
        loss = self.model(x, labels=y, row_weights=weights)
        params = tuple(self.model.parameters())
        grads = torch.autograd.grad(loss, params)
        ref = F.nll_loss(self.model(x).logits.transpose(1, 2), y, reduction="none")
        ref = (weights*ref.mean(1)).mean()
        torch.testing.assert_close(loss, ref)
        for g, expected in zip(grads, torch.autograd.grad(ref, params)):
            torch.testing.assert_close(g, expected, rtol=1e-4, atol=1e-5)


class PairTest(ModelTest):
    def setUp(self):
        super().setUp()
        torch.manual_seed(101)
        self.model = BretemaLM(BretemaConfig(width=32, heads=2, layers=2, mlp=64,
            lexical=8, buckets=[61, 59], double_pair=True, vocab_size=128, pointer=8))

    def test_indices(self):
        from .modeling_bretema import pair_indices
        buckets = (65521, 65519)
        ids = torch.tensor([[10, 4, 1, 2, 4]])
        (u, v), valid = pair_indices(ids, buckets)
        self.assertEqual(valid.tolist(), [[False, True, False, False, True]])
        self.assertEqual(u[0, 1].item(), (65599*4 + 10) % 65521)
        self.assertEqual(v[0, 1].item(), (32771*10 + 4) % 65519)
        # Una colisión exigiría diferencias dx, dy de dos parejas que anulen
        # ambos residuos. Basta dx positivo por simetría. Si dx=0, dy=0.
        for dx in range(1, 16384):
            dy = (-65599*dx) % buckets[0]
            for delta in (dy, dy-buckets[0]):
                if abs(delta) < 16384:
                    self.assertNotEqual((32771*delta + dx) % buckets[1], 0)


if __name__ == "__main__":
    unittest.main()
