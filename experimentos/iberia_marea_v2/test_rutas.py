"""Independent, synthetic controls for final-only inference routing."""
import importlib.util
import inspect
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput

import lectura
import modeling_marea
import rutas
from embalar import module
from enrutar import transform
from test_marea import small_model


def generated():
    parent = module(Path(modeling_marea.__file__), Path(lectura.__file__))
    src = transform(parent, Path(rutas.__file__).read_bytes(), False)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"candidate.py"
        path.write_bytes(src)
        spec = importlib.util.spec_from_file_location("candidate", path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m


class Table(nn.Module):
    def forward(self, tokens, neural_only=False, route=0):
        self.seen.append(route)
        return CausalLMOutput(logits=self.table[route][tokens].log_softmax(-1))


class RoutedTable(rutas.RouteReadout, Table):
    pass


class Routes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = generated()
        opts = {"pair": True} if "pair" in inspect.signature(small_model).parameters else {}
        cls.base = small_model(**opts).eval()
        c = cls.m.IberiaMareaConfig(**vars(cls.base.config))
        cls.net = cls.m.IberiaMareaForCausalLM(c).eval()
        cls.net.load_state_dict(cls.base.state_dict(), strict=True)

    def test_orders(self):
        for k in (1, 6, 8):
            scores = torch.randn(32, 13)
            rank = scores.argsort(descending=True)
            for route, expected in enumerate((list(range(k)), [*range(k-1), k], list(range(k+1)))):
                idx = rutas.route_indices(scores, k, route)
                self.assertTrue(torch.equal(idx, rank[:, expected]))
        with self.assertRaises(ValueError):
            rutas.route_indices(scores, 2, 4)

    @torch.inference_mode()
    def test_dispatch_against_per_expert_reference(self):
        # 34 tokens cross tile boundaries and exercise non-aligned groups.
        layer = self.net.layers[0]
        x = torch.randn(2, 17, layer.d)
        z = x.flatten(0, 1)
        raw = layer.router(z)
        rank = (raw + layer.router_bias).argsort(descending=True)
        for route in range(3):
            k = layer.moe_topk
            ranks = [*range(k-1), k] if route == 1 else list(range(k + int(route == 2)))
            ids = rank[:, ranks]
            mask = torch.zeros_like(raw).scatter(-1, ids, 1.0)
            weights = raw.sigmoid() * mask
            weights = weights / weights.sum(-1, keepdim=True)
            y = torch.zeros_like(z)
            for e in range(layer.moe_experts):
                mid = self.m.apply_spline_kan7(F.linear(z, layer.w_up[e]), layer.moe_spline_coeff)
                y += weights[:, e:e+1] * F.linear(mid, layer.w_down[e])
            out, _, load = layer._route_moe(x, None, False, route=route)
            torch.testing.assert_close(y.view_as(x), out, rtol=2e-5, atol=1e-6)
            self.assertTrue(torch.equal(load, mask.sum(0)))

    @torch.inference_mode()
    def test_through_all_layers(self):
        x = torch.randint(2, 256, (2, 56))
        x[:, 0] = 1
        x[:, 30] = 1
        orig = self.base.distributions(x, use_grouped_mm=False)[0]
        alt = self.net.distributions(x, use_grouped_mm=False, route=1)[0]
        self.assertGreater((orig-alt).abs().max().item(), 1.e-6)
        for layer in self.base.layers:
            layer.moe_topk += 1
        try:
            more = self.base.distributions(x, use_grouped_mm=False)[0]
        finally:
            for layer in self.base.layers:
                layer.moe_topk -= 1
        for route, expected in ((2, more), (0, orig), (1, alt), (0, orig)):
            out = self.net.distributions(x, use_grouped_mm=False, route=route)[0]
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            changed = x.clone()
            changed[:, 40:] = 7
            other = self.net.distributions(changed, use_grouped_mm=False, route=route)[0]
            torch.testing.assert_close(out[:, :40], other[:, :40], rtol=0, atol=0)

    @torch.inference_mode()
    def test_probability_mixture_and_labels(self):
        model = RoutedTable()
        model.seen = []
        model.table = torch.randn(3, 32, 32)
        x = torch.randint(0, 32, (2, 19))
        with self.assertRaises(RuntimeError):
            model(x)
        result = model.eval()(x, labels=x)
        self.assertEqual(model.seen, [0, 1, 2])
        p = model.table.double().softmax(-1)
        ref = ((2*p[0]+p[1]+p[2])/4)[x].log().float()
        torch.testing.assert_close(result.logits, ref, rtol=1e-6, atol=1e-6)
        ref_loss = F.nll_loss(ref[:, :-1].reshape(-1, 32), x[:, 1:].reshape(-1))
        torch.testing.assert_close(result.loss, ref_loss)
        torch.testing.assert_close(result.logits.logsumexp(-1), torch.zeros_like(x).float(),
                                   rtol=0, atol=1.e-6)


if __name__ == "__main__":
    unittest.main()
