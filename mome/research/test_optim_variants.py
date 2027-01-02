"""Offline regression tests for the experimental optimizer and audit."""

import io
import math
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from ..configuration_mome import MoMEGolfoConfig
from ..flops_audit import audit_flops
from ..modeling_mome import MoMEGolfoForCausalLM
from ..optim import MoMEOptimizer
from .optim_variants import (
    AdEMAMix,
    NorMuonPolarExpress,
    compare_budgets,
    normalize_rows_,
    polar_express,
    wsd_factor,
)


class Toy(nn.Module):
    """Known matrix widths and parameter counts, including a tied embedding."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            preset="mome_ultra",
            modern=True,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
        )
        self.emb = nn.Embedding(7, 4)
        self.head = nn.Linear(4, 7, bias=False)
        self.head.weight = self.emb.weight
        self.block = nn.Module()
        self.block.qkv = nn.Linear(4, 8, bias=False)
        self.block.proj = nn.Linear(4, 4, bias=False)
        self.block.moe = nn.Module()
        self.block.moe.w1 = nn.Parameter(torch.randn(3, 5, 4))
        self.block.moe.w2 = nn.Parameter(torch.randn(3, 4, 5))
        self.block.moe.router = nn.Linear(4, 3, bias=False)
        self.bigram_memory = nn.Parameter(torch.randn(6, 2, 4))


def roundtrip(obj):
    file = io.BytesIO()
    torch.save(obj, file)
    file.seek(0)
    return torch.load(file, map_location="cpu", weights_only=True)


class OptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old)
        torch.set_num_threads(min(2, old))

    def setUp(self):
        torch.manual_seed(101)

    def assert_state_equal(self, left, right):
        if torch.is_tensor(left):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key, value in left.items():
                self.assert_state_equal(value, right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_state_equal(a, b)
        else:
            self.assertEqual(left, right)

    def test_schedule(self):
        for fraction in (0.25, 0.30, 0.40):
            factors = [wsd_factor(i, 100, warmdown_frac=fraction, min_lr_frac=0.01) for i in range(100)]
            start = 100 - round(100 * fraction)
            self.assertEqual(factors[0], 0.5)
            self.assertEqual(factors[1 : start + 1], [1.0] * start)
            self.assertAlmostEqual(factors[start + 1], 1 - 0.99 / math.sqrt(99 - start))
            self.assertEqual(factors[-1], 0.01)
        self.assertEqual(wsd_factor(9, 10, warmdown_frac=0), 1)
        self.assertEqual(wsd_factor(9, 10), 0)
        with self.assertRaises(ValueError):
            wsd_factor(1, 10, 0.8, 0.3)
        with self.assertRaises(ValueError):
            NorMuonPolarExpress(Toy(), ns_iters=2)
        with self.assertRaises(ValueError):
            NorMuonPolarExpress(Toy(), total_steps=4, swa_steps=5)

    def test_polar_batched_and_row_norm(self):
        for k in (3, 4, 5):
            for shape in ((3, 5, 8), (3, 8, 5)):
                x = torch.randn(shape)
                x[0].zero_()
                x[1, 0].zero_()
                y = polar_express(x, k)
                torch.testing.assert_close(y, torch.stack([polar_express(m, k) for m in x]))
                prev = torch.rand_like(y[..., :1])
                v = prev.clone()
                result = normalize_rows_(y.clone(), v)
                torch.testing.assert_close(v, 0.95 * prev + 0.05 * y.square().mean(-1, keepdim=True))
                torch.testing.assert_close(result.norm(dim=(-2, -1)), y.norm(dim=(-2, -1)))
                self.assertTrue(torch.isfinite(result).all())
                self.assertEqual(result[0].count_nonzero(), 0)
                self.assertEqual(result[1, 0].count_nonzero(), 0)

    def test_bf16_polar_stress(self):
        # Exercise reduced precision GEMMs even on CPU-only machines.
        device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
        x = torch.randn(4, 32, 16, device=device, dtype=torch.bfloat16)
        x[0].zero_()
        x[1].fill_(1)
        x[2].mul_(1e-8)
        for k in (3, 4, 5):
            with torch.autocast(device, dtype=torch.bfloat16):
                y = polar_express(x, k)
            self.assertEqual(y.dtype, torch.float32)
            self.assertTrue(torch.isfinite(y).all())
            self.assertEqual(y[0].count_nonzero(), 0)
            self.assertLess(y.abs().max().item(), 3)

    def test_qkv_cautious_decay_and_missing_grad(self):
        m = Toy()
        opt = NorMuonPolarExpress(m, muon_lr=0.1)
        p = m.block.qkv.weight
        old = p.detach().clone()
        p.grad = torch.randn_like(p)
        opt.step()
        for w, g, new in zip(*(t.split([4, 2, 2]) for t in (old, p.grad, p))):
            d = polar_express(0.0975 * g)
            d = normalize_rows_(d, torch.zeros_like(d[:, :1]))
            ref = w - 0.1 * (d + 0.1 * w * (w * d > 0))
            torch.testing.assert_close(new, ref)
        self.assertEqual(list(opt.momentum), ["block.qkv.weight"])

    def test_ademamix_reference(self):
        p = nn.Parameter(torch.tensor([1.0, -0.5]))
        opt = AdEMAMix([p], lr=0.1, weight_decay=0.2, warmup_steps=3)
        ref = p.detach().double()
        fast = slow = variance = 0.0
        for t in range(1, 6):
            p.grad = torch.tensor([0.3 * t, (-1.0) ** t])
            grad = p.grad.double()
            r = min(1.0, t / 3)
            b = math.exp(1 / ((1 - r) / math.log(0.9) + r / math.log(0.999)))
            fast = 0.9 * fast + 0.1 * grad
            slow = b * slow + (1 - b) * grad
            variance = 0.95 * variance + 0.05 * grad.square()
            update = (fast / (1 - 0.9**t) + 5 * r * slow) / ((variance / (1 - 0.95**t)).sqrt() + 1e-8)
            ref = 0.98 * ref - 0.1 * update
            opt.step()
            torch.testing.assert_close(ref.float(), p)
        self.assertEqual(opt.total_flops(5), 24 * 2 * 5)

    def test_resumed_steps_are_bit_exact(self):
        for dtype, mix, tables in (
            (torch.float32, False, False),
            (torch.float32, True, False),
            (torch.bfloat16, True, True),
        ):
            with self.subTest(dtype=dtype, mix=mix, tables=tables):
                m = Toy().to(dtype)
                settings = {
                    "total_steps": 8,
                    "mix_warmup_frac": 1,
                    "use_ademamix": mix,
                    "mix_memory": tables,
                    "swa_steps": 4,
                    "swa_memory": tables,
                    "min_lr_frac": 0.02,
                    "ns_iters": 4,
                    "emb_lr": 0.007,
                    "emb_beta2": 0.98,
                    "router_lr": 0.004,
                }
                o = NorMuonPolarExpress(m, **settings)
                for i in range(8):
                    if i == 6:
                        weights, state = roundtrip((m.state_dict(), o.state_dict()))
                        clone = Toy().to(dtype)
                        clone.load_state_dict(weights)
                        other = NorMuonPolarExpress(clone, **settings)
                        other.load_state_dict(state)
                        with self.assertRaises(ValueError):
                            NorMuonPolarExpress(clone).load_state_dict(state)
                    for p in m.parameters():
                        p.grad = torch.randn_like(p)
                    if i >= 6:
                        for p, q in zip(m.parameters(), clone.parameters()):
                            q.grad = p.grad.clone()
                        other.step()
                    o.step()
                for obj, resumed in ((m, clone), (o, other)):
                    self.assert_state_equal(obj.state_dict(), resumed.state_dict())
                self.assertEqual(o.swa_count, 4)
                for p in m.parameters():
                    self.assertTrue(torch.isfinite(p).all())
                if mix:
                    groups = {g["name"]: g for g in o.mix.param_groups}
                    self.assertEqual(groups["embedding"]["betas"], (0.9, 0.98))
                    self.assertEqual(groups["embedding"]["peak"], 0.007)
                    self.assertEqual(groups["no_decay"]["peak"], 0.004)
                    self.assertEqual("memory" in groups, tables)
                    self.assertEqual(o.mix.state[m.emb.weight]["slow"].dtype, torch.float32)

    def test_tail_swa_window_and_restore(self):
        for include in (False, True):
            m = Toy()
            opt = NorMuonPolarExpress(m, total_steps=5, swa_steps=3, swa_memory=include)
            for i in range(5):
                with torch.no_grad():
                    for p in m.parameters():
                        p.fill_(i + 1)
                opt.step()
                self.assertEqual(opt.swa_count, max(0, i - 1))
            with self.assertRaisesRegex(RuntimeError, "export"), opt.averaged_weights():
                self.assertTrue((m.emb.weight == 4).all())
                self.assertTrue((m.bigram_memory == (4 if include else 5)).all())
                raise RuntimeError("export")
            self.assertTrue((m.emb.weight == 5).all())
            self.assertTrue((m.bigram_memory == 5).all())
            self.assertEqual(opt.flop_breakdown(3)["tail_swa"], 0)
            self.assertEqual(opt.flop_breakdown(5)["tail_swa"], 6 * (208 + include * 48))

    def test_integer_budget_and_measured_gemms(self):
        # 2 x 4x4, 2 x 2x4, 6 x 4x5, with three tall 5x4 matrices.
        n = 2 * 16 + 2 * 8 + 6 * 20
        rows = 2 * 4 + 2 * 2 + 3 * (4 + 5)
        for k in (3, 4, 5):
            m = Toy()
            o = NorMuonPolarExpress(m, total_steps=7, ns_iters=k, use_ademamix=True)
            gemms = k * (2 * 2 * 16 * 12 + 2 * 2 * 4 * 10 + 6 * 2 * 16 * 14)
            expected = {
                "newton_schulz": gemms,
                "muon_reserve": (16 + 6 * k) * n,
                "polar_margin": 10,
                "row_normalization": 3 * n + 9 * rows,
                "adamw_reserve": 16 * 48,
                "ademamix_reserve": 24 * 40,
                "tail_swa": 0,
            }
            self.assertEqual(o.flop_breakdown(1), expected)
            self.assertEqual(o.total_flops(7), 7 * sum(expected.values()))
            for p in m.parameters():
                p.grad = torch.randn_like(p)
            with FlopCounterMode(display=False) as counter:
                o.step()
            self.assertEqual(counter.get_total_flops(), gemms)

    def test_ultra_full_prefix_budgets(self):
        # Measured once by audit_flops(model, 3906, 128). Meta keeps this
        # optimizer regression check independent of a 714M parameter backward.
        base = {
            "tokens": 499_968_000,
            "flops_6nd_active": 239_562_492_019_200_000,
            "flops_extended_causal": 280_991_332_752_377_184,
            "breakdown": {"optimizer": 13_473_726_974_969_184},
        }
        with torch.device("meta"):
            model = MoMEGolfoForCausalLM(MoMEGolfoConfig("mome_ultra"))
            results = list(compare_budgets(model, base))
        self.assertEqual(len(results), 16)
        self.assertEqual(results[0]["optimizer"], base["breakdown"]["optimizer"])
        self.assertEqual(results[0]["details"]["newton_schulz"], 13_391_096_834_949_120)
        self.assertEqual(
            [x["reported"] for x in results if x["variant"] == "dense_mix"],
            [
                280_995_532_564_837_608,
                283_730_171_030_727_120,
                289_101_815_191_497_168,
                294_473_459_352_267_216,
            ],
        )
        for result in results:
            self.assertGreater(result["headroom"], 0)
            self.assertGreaterEqual(result["compute_step_limit"], result["steps"])
            self.assertEqual(result["steps"] * result["batch"], 499_968)

    def test_real_moe_training_and_audit(self):
        cfg = MoMEGolfoConfig(
            "mome_ultra",
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            num_moe_experts=3,
            moe_topk=2,
            moe_expert_dim=8,
            moe_shared_dim=12,
            vocab_size=32,
            bigram_buckets=32,
            mome_slots=4,
            bigram_slots=4,
            pointer_heads=2,
            pointer_dim=4,
        )
        model = MoMEGolfoForCausalLM(cfg)
        opt = NorMuonPolarExpress(
            model,
            total_steps=30,
            use_ademamix=True,
            mome_lr=0.02,
            muon_lr=0.015,
            emb_lr=0.02,
            swa_steps=2,
        )
        report = audit_flops(model, 30, 2, 8, opt)
        self.assertEqual(report["breakdown"]["optimizer"], opt.total_flops(30))
        self.assertEqual(
            report["breakdown"]["optimizer_details"]["newton_schulz"],
            MoMEOptimizer(model).flop_breakdown(30)["newton_schulz"],
        )
        x = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2]])
        losses = []
        for _ in range(30):
            opt.zero_grad()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = model(x, targets=x.roll(-1, 1))
            losses.append(loss.item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        self.assertTrue(all(math.isfinite(x) for x in losses))
        self.assertLess(losses[-1], 0.65 * losses[0])
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        self.assertTrue(all(m._load_accum.count_nonzero() == 0 for m in opt.moe_modules))


if __name__ == "__main__":
    unittest.main()
