import tempfile
import unittest
from pathlib import Path

import torch
from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM
from transformers import AutoModelForCausalLM

from kan_ablation.audit import BATCH, CUTS, LIMIT, T, audit
from kan_ablation.model import ControlConfig, ControlLM, relu2
from kan_ablation.train import Optim, save
from kan_minigolfo.model import SplineConfig, SplineLM, spline


class Checks(unittest.TestCase):
    def test_budget(self):
        for variant in ("relu2", "swiglu"):
            self.check_budget(variant)

    def check_budget(self, variant):
        r = audit(variant)
        model = ControlLM(ControlConfig(variant=variant))
        self.assertEqual(r["params"], sum(p.numel() for p in model.parameters()))
        self.assertEqual(sum(r["totals"].values()), r["flops"])
        m = 2816 if variant == "relu2" else 1856
        count = 2 if variant == "relu2" else 3
        self.assertEqual(
            r["per_step"]["muon_matmul"],
            12 * 5 * (20 * 704**3 + count * (4 * 704**2 * m + 2 * 704**3)),
        )
        self.assertEqual(
            r["per_step"][variant], 3 * BATCH * T * 12 * m * (4 if count == 2 else 12)
        )
        self.assertEqual(model.blocks[0].up.weight.shape, (m, 704))
        self.assertEqual(model.blocks[0].down.weight.shape, (704, m))
        if count == 3:
            self.assertEqual(model.blocks[0].gate.weight.shape, (m, 704))
        with torch.no_grad():
            self.assertEqual(
                model(torch.ones((1, 1000), dtype=torch.long)).logits.shape,
                (1, 1000, 16384),
            )
        self.assertEqual(r["per_step"]["qk_av"], 3 * BATCH * T * 12 * 4 * T * 704)
        self.assertLessEqual(r["tokens"], 500000000)
        for p, n in zip(CUTS, r["cuts"].values()):
            self.assertLessEqual(n * r["cost"], LIMIT * p // 100)
            self.assertGreater((n + 1) * r["cost"], LIMIT * p // 100)

    def test_initialization(self):
        torch.manual_seed(101)
        ref = SplineLM(SplineConfig())
        torch.manual_seed(101)
        net = ControlLM(ControlConfig())
        state = ref.state_dict()
        for name, value in net.named_parameters():
            self.assertTrue(torch.equal(state[name], value))
        for dtype in (torch.float32, torch.bfloat16):
            z = torch.randn(4, 2816, dtype=dtype)
            self.assertTrue(torch.equal(spline(z, ref.blocks[0].coeff), relu2(z)))

    def test_roundtrip(self):
        for variant in ("relu2", "swiglu"):
            self.roundtrip(variant)

    def roundtrip(self, variant):
        torch.manual_seed(101)
        net = ControlLM(ControlConfig(variant=variant, width=64, hidden=128, layers=2))
        opt = Optim(net)
        ids = torch.randint(0, 16384, (2, 32))
        for _ in range(2):
            net.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(
                net(ids).logits.flatten(0, 1), ids.roll(-1, 1).flatten()
            ).backward()
            opt.step(0.2, 0.9)
        self.assertTrue(net.blocks[0].down.weight.abs().sum() > 0)
        self.assertEqual(len(opt.groups), 4 if variant == "relu2" else 5)
        net = ControlLM(ControlConfig(variant=variant))
        expected = net(ids).logits.detach()
        torch.testing.assert_close(net(ids[:, :15]).logits, expected[:, :15])
        Path("resultados/kan_ablation").mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir="resultados/kan_ablation") as path:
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
