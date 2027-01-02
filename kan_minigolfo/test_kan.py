import tempfile
import unittest
from pathlib import Path

import torch
from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM
from transformers import AutoModelForCausalLM

from kan_minigolfo.audit import BATCH, CUTS, LIMIT, T, audit
from kan_minigolfo.model import SplineConfig, SplineLM, spline
from kan_minigolfo.train import Optim, save


class Checks(unittest.TestCase):
    def test_budget(self):
        r = audit()
        model = SplineLM(SplineConfig())
        self.assertEqual(r["params"], sum(p.numel() for p in model.parameters()))
        self.assertEqual(sum(r["totals"].values()), r["flops"])
        self.assertEqual(
            r["per_step"]["muon_matmul"], 12 * 5 * 704**3 * (14 + 6 + 18 + 18)
        )
        self.assertEqual(r["per_step"]["spline"], 3 * BATCH * T * 12 * 2816 * 12)
        self.assertEqual(r["per_step"]["qk_av"], 3 * BATCH * T * 12 * 4 * T * 704)
        self.assertLessEqual(r["tokens"], 500000000)
        for p, n in zip(CUTS, r["cuts"].values()):
            self.assertLessEqual(n * r["cost"], LIMIT * p // 100)
            self.assertGreater((n + 1) * r["cost"], LIMIT * p // 100)

    def test_spline(self):
        z = torch.linspace(-2, 2, 9)
        c = torch.tensor([[0.0], [1.0], [0.0]], requires_grad=True)
        y = spline(z, c)
        torch.testing.assert_close(y, z.relu().square())
        (y * z).sum().backward()
        self.assertTrue((c.grad != 0).all())

    def test_roundtrip(self):
        torch.manual_seed(101)
        net = SplineLM(SplineConfig(width=64, hidden=128, layers=2))
        opt = Optim(net)
        ids = torch.randint(0, 16384, (2, 32))
        for _ in range(2):
            net.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(
                net(ids).logits.flatten(0, 1), ids.roll(-1, 1).flatten()
            ).backward()
            opt.step(0.2, 0.9)
        self.assertTrue(net.blocks[0].coeff[0].abs().sum() > 0)
        expected = net(ids).logits.detach()
        torch.testing.assert_close(net(ids[:, :15]).logits, expected[:, :15])
        Path("resultados/kan_minigolfo").mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir="resultados/kan_minigolfo") as path:
            save(net, path)
            copy = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)
            torch.testing.assert_close(copy(ids).logits, expected)
            lm = HFLM(
                pretrained=path,
                prefix_token_id=1,
                trust_remote_code=True,
                device="cpu",
                batch_size=1,
            )
            score = lm.loglikelihood_rolling(
                [Instance("loglikelihood_rolling", {}, ("Hola mundo.",), 0)]
            )
            self.assertTrue(torch.isfinite(torch.tensor(score)).all())
