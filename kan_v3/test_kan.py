import tempfile
import unittest
from pathlib import Path

import torch
from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM
from transformers import AutoModelForCausalLM

from kan_v3.audit import BATCH, CUTS, LIMIT, T, audit
from kan_v3.model import SplineConfig, SplineLM, spline
from kan_v3.train import Optim, save


class Checks(unittest.TestCase):
    def test_budget(self):
        r = audit()
        model = SplineLM(SplineConfig())
        self.assertEqual(r["params"], sum(p.numel() for p in model.parameters()))
        self.assertEqual(sum(r["totals"].values()), r["flops"])
        self.assertEqual(
            r["per_step"]["muon_matmul"], 12 * 5 * (28 * 704**3 + 8 * 704**2 * 2528)
        )
        self.assertEqual(r["per_step"]["spline"], 3 * BATCH * T * 12 * 2528 * 56)
        self.assertEqual(r["per_step"]["qk_av"], 3 * BATCH * T * 12 * 4 * T * 704)
        self.assertLessEqual(r["tokens"], 500000000)
        for p, n in zip(CUTS, r["cuts"].values()):
            self.assertLessEqual(n * r["cost"], LIMIT * p // 100)
            self.assertGreater((n + 1) * r["cost"], LIMIT * p // 100)

    def test_spline(self):
        z = torch.linspace(-4, 4, 17)
        c = torch.tensor(
            [[0.0], [1.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]],
            requires_grad=True,
        )
        y = spline(z, c)
        torch.testing.assert_close(y, z.relu().square())
        (y * z).sum().backward()
        self.assertTrue((c.grad != 0).all())

    def test_roundtrip(self):
        torch.manual_seed(101)
        net = SplineLM(SplineConfig(width=64, hidden=128, layers=2, buckets=256))
        opt = Optim(net)
        ids = torch.randint(0, 16384, (2, 32))
        for _ in range(2):
            net.zero_grad(set_to_none=True)
            net(ids, targets=ids.roll(-1, 1)).backward()
            opt.step(0.2, 0.9)
        self.assertTrue(net.blocks[0].coeff[0].abs().sum() > 0)
        ids[:, 5] = 1
        ids[:, 7:10] = ids[:, 6:7].clone()
        expected = net(ids).logits.detach()
        torch.testing.assert_close(
            net(ids, targets=ids.roll(-1, 1)),
            torch.nn.functional.cross_entropy(
                expected.flatten(0, 1), ids.roll(-1, 1).flatten()
            ),
        )
        torch.testing.assert_close(net(ids[:, :15]).logits, expected[:, :15])
        Path("resultados/kan_v3").mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir="resultados/kan_v3") as path:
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

    def test_derivatives_at_knots(self):
        coeff = torch.tensor([0.3, 1.2, -0.4, 0.8, 0.15, -0.7, 0.1, 0.1, -0.2])[:, None]
        knots = torch.tensor([-3.0, -1.5, -0.6, 0.0, 0.6, 1.5, 3.0])
        z = torch.stack((knots - 1e-5, knots + 1e-5)).requires_grad_()
        y = spline(z, coeff)
        (dy,) = torch.autograd.grad(y.sum(), z)
        torch.testing.assert_close(y[0], y[1], atol=4e-4, rtol=0.0)
        torch.testing.assert_close(dy[0], dy[1], atol=4e-4, rtol=0.0)

    def test_document_copy_mask(self):
        net = SplineLM(SplineConfig(width=64, hidden=128, layers=2, buckets=256))
        with torch.no_grad():
            net.gate.weight.zero_()
            net.gate.bias.fill_(100)
            net.pointer.weight.zero_()
            ids = torch.tensor([[42, 42, 1, 7, 5, 7, 6]])
            probs = net(ids).logits.exp()
            torch.testing.assert_close(
                probs[0, 5, [42, 1, 7, 5, 6]], torch.tensor([0.0, 0.25, 0.5, 0.25, 0.0])
            )
            torch.testing.assert_close(
                probs.sum(-1), torch.ones_like(ids, dtype=torch.float)
            )

    def test_optimizer_coverage(self):
        net = SplineLM(SplineConfig(width=64, hidden=128, layers=2, buckets=256))
        opt = Optim(net)
        used = [id(p) for group in opt.adam.param_groups for p in group["params"]]
        used.extend(id(p) for params, _ in opt.groups for p in params)
        self.assertCountEqual(used, [id(p) for p in net.parameters()])

    @torch.no_grad()
    def test_strict_causality(self):
        torch.manual_seed(101)
        net = SplineLM(SplineConfig(width=64, hidden=128, layers=3, buckets=256)).eval()
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.03)
        ids = torch.tensor(
            [[1, 27, 42, 27, 1, 7, 9, 7, 7, 7], [6, 7, 8, 1, 4, 7, 1, 3, 4, 5]]
        )
        ref = net(ids).logits
        for k in range(1, ids.size(1)):
            changed = ids.clone()
            changed[:, k] = torch.where(ids[:, k] == 1, 27, 1)
            pred = net(changed).logits
            self.assertTrue(torch.equal(ref[:, :k], pred[:, :k]), k)
            self.assertFalse(torch.equal(ref[:, k], pred[:, k]))
