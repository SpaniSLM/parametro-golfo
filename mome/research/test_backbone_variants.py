"""CPU checks for isolated Ultra backbone ablations."""

import unittest

import torch
from torch.utils.flop_counter import FlopCounterMode

from ..flops_audit import audit_flops, count_model_params
from ..modeling_mome import layout
from ..optim import MoMEOptimizer, orthogonalize
from .backbone_variants import (
    CANDIDATES,
    STEPS,
    Candidate,
    MHC2Residual,
    QuadraticSplineKAN,
    ResidLambdas,
    SmearGate,
    apply_xsa,
    memory_plan,
)


class TestSpline(unittest.TestCase):
    def test_prior_shape_dtype_and_sharing(self):
        for shared in (False, True):
            for knots in (1, 4, 5, 7):
                m = QuadraticSplineKAN(8, knots, shared)
                self.assertEqual(m.controls.numel(), (knots + 3) * (1 if shared else 8))
                x = torch.linspace(-5, 5, 32 * 3 * 8).reshape(32, 3, 8).bfloat16().requires_grad_()
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    y = m(x)
                torch.testing.assert_close(y, x.float().relu().square().bfloat16(), atol=0, rtol=0)
                y.float().sum().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertEqual(m.controls.grad.dtype, torch.float32)
                self.assertTrue(m.controls.grad.abs().sum() > 0)

    def test_learned_function_against_local_bspline(self):
        m = QuadraticSplineKAN(3)
        with torch.no_grad():
            m.controls.copy_(torch.arange(24).reshape(8, 3).sin())
        x = torch.linspace(-4, 4, 57).reshape(-1, 3).requires_grad_()
        i = (x.floor().long() - m.knots[0] + 1).clamp(0, len(m.knots))
        t = x - (i + m.knots[0] - 1)
        a, b, c = m.controls.unfold(0, 3, 1)[i, torch.arange(3)].unbind(-1)
        ref = 0.5 * (1 - t).square() * a + (0.5 + t - t.square()) * b + 0.5 * t.square() * c
        actual = m(x)
        torch.testing.assert_close(actual, ref, atol=2e-5, rtol=1e-5)
        for u, v in zip(
            torch.autograd.grad(actual.sum(), (x, m.controls)),
            torch.autograd.grad(ref.sum(), (x, m.controls)),
        ):
            torch.testing.assert_close(u, v, atol=5e-5, rtol=1e-5)

    def test_c1_at_all_knots_after_learning(self):
        m = QuadraticSplineKAN(1)
        with torch.no_grad():
            m.controls.copy_(torch.arange(8).cos()[:, None])
        x = (torch.tensor(m.knots).float()[:, None, None] + torch.tensor([[-1e-5], [1e-5]])).requires_grad_()
        y = m(x)
        (grad,) = torch.autograd.grad(y.sum(), x)
        for v in (y, grad):
            torch.testing.assert_close(v[:, 0], v[:, 1], atol=8e-5, rtol=0)

    def test_packed_matches_per_expert_with_shared_spline(self):
        m = QuadraticSplineKAN(3, shared_across_channels=True)
        with torch.no_grad():
            m.controls.add_(0.1 * torch.arange(8).sin()[:, None])
        x = torch.randn(32, 4, 3)
        torch.testing.assert_close(m(x), torch.stack([m(row) for row in x]))


class TestResiduals(unittest.TestCase):
    def test_smear_causal_eos_and_padding(self):
        ids = torch.tensor([[2, 3, 1, 1, 5, 6, 0, 8, 9], [0, 0, 1, 2, 3, 4, 5, 6, 7]])
        pos, valid, _ = layout(ids, ids.ne(0), 1, False)
        x = torch.arange(54.0).reshape(2, 9, 3).requires_grad_()
        gate = SmearGate(3)
        with torch.no_grad():
            gate.gate.bias.zero_()
        y = gate(x, pos, valid)
        for b in range(2):
            for t in range(9):
                blend = t > 0 and valid[b, t - 1] and valid[b, t] and pos[b, t] > 0
                expected = (x[b, t] + x[b, t - 1]) / 2 if blend else x[b, t]
                torch.testing.assert_close(y[b, t], expected)
        y[0, 3:6].sum().backward()
        self.assertEqual(x.grad[0, :3].count_nonzero(), 0)
        self.assertEqual(x.grad[0, 6:].count_nonzero(), 0)
        self.assertTrue(gate.gate.weight.grad.abs().sum() > 0)
        torch.testing.assert_close(gate(x[:, :1], pos[:, :1]), x[:, :1])

    def test_lambdas(self):
        m = ResidLambdas(3)
        x, x0 = torch.randn(2, 3, 4), torch.randn(2, 3, 4)
        torch.testing.assert_close(m(x, x0, 1), x)
        with torch.no_grad():
            m.resid_lambdas[2] = 0.7
            m.x0_lambdas[2] = -0.5
        y = m(x, x0, 2)
        torch.testing.assert_close(y, 0.7 * x - 0.5 * x0)
        y.sum().backward()
        self.assertEqual(m.resid_lambdas.grad.count_nonzero(), 1)
        self.assertEqual(m.x0_lambdas.grad.count_nonzero(), 1)

    def test_transport_stochastic_and_asymmetric_writes(self):
        m = MHC2Residual(4)
        p = torch.tensor([[0.0], [0.2], [1.0]])
        matrix = m.transport(torch.eye(2).expand(3, -1, -1), p)
        self.assertTrue((matrix >= 0).all())
        for axis in (-1, -2):
            torch.testing.assert_close(matrix.sum(axis), torch.ones(3, 2))
        x = torch.randn(2, 3, 4, requires_grad=True)
        y = m(x.unsqueeze(-2).expand(-1, -1, 2, -1), torch.tanh)
        torch.testing.assert_close(y.mean(-2), x + x.tanh())
        self.assertFalse(torch.equal(y[..., 0, :], y[..., 1, :]))
        m(y, torch.tanh).square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((m.gate.weight.grad.abs().sum(-1) > 0).all())

    def test_xsa_projection_and_policy(self):
        v = torch.randn(2, 4, 5, 8).repeat_interleave(2, dim=1)
        v[:, :, 0] = 0
        a = torch.randn_like(v, requires_grad=True)
        y = apply_xsa(a, v)
        torch.testing.assert_close((y * v).sum(-1), torch.zeros_like(y[..., 0]), atol=2e-6, rtol=0)
        torch.testing.assert_close(y[:, :, 0], a[:, :, 0])
        torch.testing.assert_close(apply_xsa(v, v), torch.zeros_like(v))
        torch.testing.assert_close(apply_xsa(a, v, mode="non_mome"), y)
        for token, bigram in [(True, False), (False, True), (True, True)]:
            self.assertIs(apply_xsa(a, v, mode="non_mome", has_mome=token, has_bigram=bigram), a)
        torch.testing.assert_close(apply_xsa(a, v, mode="bigram_only", has_bigram=True), y)
        self.assertIs(apply_xsa(a, v, mode="off"), a)
        y.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        with self.assertRaises(ValueError):
            apply_xsa(a, v, mode="typo")


class TestCandidates(unittest.TestCase):
    @staticmethod
    def tiny(activation):
        torch.manual_seed(101)
        return Candidate("test", 2, 4, 8, 16, activation).build(
            vocab_size=32,
            hidden_size=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            pointer_dim=4,
        )

    def test_stock_parity_and_eos(self):
        ids = torch.tensor([[2, 3, 5, 1, 8, 2, 3]])
        with torch.no_grad():
            base = self.tiny("relu2").eval()(ids).logits
            spline = self.tiny("spline").eval()
            torch.testing.assert_close(spline(ids).logits, base)
            spline.blocks[0].moe.spline.controls.add_(0.01 * torch.randn(8, 16))
            torch.testing.assert_close(spline(ids).logits[:, 3:], spline(ids[:, 3:]).logits)
            torch.testing.assert_close(spline(ids).logits[:, :4], spline(ids[:, :4]).logits)

    def test_audit_and_optimizer(self):
        reports = {}
        for activation in ("relu2", "spline", "swiglu"):
            model = self.tiny(activation)
            opt = MoMEOptimizer(model)
            reports[activation] = audit_flops(model, 2, 3, seq_len=8, opt=opt)
            self.assertEqual(len(opt.moe_modules), 2)
            ids = torch.arange(9)[None]
            model(ids[:, :-1], targets=ids[:, 1:]).backward()
            self.assertTrue(
                all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            )
            opt.step(0.1)
        base, spline, glu = (reports[k]["breakdown"] for k in ("relu2", "spline", "swiglu"))
        self.assertEqual(base["row_flops_math"], spline["row_flops_math"])
        self.assertEqual(spline["optimizer"] - base["optimizer"], 2 * 16 * (2 * 8 * 16))
        self.assertEqual(glu["row_flops_math"] - base["row_flops_math"], 6 * 8 * 2 * 16 * 16)
        self.assertGreater(
            glu["optimizer_details"]["newton_schulz"], base["optimizer_details"]["newton_schulz"]
        )

    def test_full_size_plans_and_optimizer_cost(self):
        self.assertEqual(len(CANDIDATES), 6)
        for c in CANDIDATES:
            with self.subTest(candidate=c.name), torch.device("meta"):
                model = c.build()
                opt = MoMEOptimizer(model)
                self.assertLess(memory_plan(model, opt)["plan"], 28)
                self.assertGreater(count_model_params(model)["active_per_token"], 79_859_275)
                # Independently count actual Newton-Schulz GEMM shapes across
                # all five iterations, including inactive experts and split QKV.
                with torch.no_grad(), FlopCounterMode(display=False) as counter:
                    for group in opt.groups.values():
                        orthogonalize(torch.stack(group), opt.ns_iters)
                    for group in opt.groups_3d.values():
                        orthogonalize(torch.cat(group, dim=0), opt.ns_iters)
                self.assertEqual(
                    opt.flop_breakdown(STEPS)["newton_schulz"], STEPS * counter.get_total_flops()
                )


if __name__ == "__main__":
    unittest.main()
