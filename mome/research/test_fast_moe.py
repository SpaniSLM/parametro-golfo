"""Offline references, plus optional Triton interpreter and CUDA checks.

Run with TRITON_INTERPRET=1 and Triton installed for CPU grouped kernel tests.
"""

import copy
import os
import unittest
from unittest.mock import patch

import torch
from torch.utils.flop_counter import FlopCounterMode

from .. import modeling_mome as base
from ..configuration_mome import MoMEGolfoConfig
from ..flops_audit import audit_flops
from . import fast_moe as fast


def _inputs(n=73, e=5, k=3, d=17, r=35, device="cpu"):
    def rand(*shape):
        return (torch.randn(*shape, device=device) * 0.2).requires_grad_()

    idx = torch.rand(n, e, device=device).topk(k).indices
    return rand(n, d), idx, rand(n, k), rand(e, r, d), rand(e, d, r)


def _check_routes(args, fn, *, amp=False, reference=base._moe_exact_dispatch):
    x, _, gates, w1, w2 = args
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        actual, expected = fn(*args), reference(*args)
    assert actual.dtype == expected.dtype
    grad = torch.randn_like(actual)
    inputs = x, gates, w1, w2
    got = torch.autograd.grad(actual, inputs, grad)
    want = torch.autograd.grad(expected, inputs, grad)
    for a, b in zip((actual, *got), (expected, *want)):
        assert a.isfinite().all()
        # Different reduction trees can differ by a BF16 ulp near cancellation.
        if amp:
            torch.testing.assert_close(a, b, atol=0.01, rtol=0.02)
        else:
            torch.testing.assert_close(a, b, atol=1e-4, rtol=0)


class FastMoETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(cls.threads, 3))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(101)

    def test_exact_parity_duplicates_unused_experts_and_skew(self):
        for n, e, k in [(1, 1, 1), (73, 5, 3), (40, 4, 4), (19, 32, 3), (181, 8, 2)]:
            args = _inputs(n, e, k)
            with self.subTest(n=n, e=e, k=k):
                _check_routes(args, fast.fast_moe_bmm_dispatch)
                args[1].random_(max(1, e // 2))
                _check_routes(args, fast.fast_moe_bmm_dispatch)
                args[1].zero_()
                _check_routes(args, fast.fast_moe_bmm_dispatch)

    def test_empty_batch_and_gradcheck(self):
        x, idx, g, a, b = _inputs(0)
        y = fast.fast_moe_bmm_dispatch(x, idx, g, a, b)
        self.assertEqual(y.shape, x.shape)
        for grad in torch.autograd.grad(y.sum(), (x, g, a, b)):
            self.assertEqual(grad.count_nonzero(), 0)
        args = tuple(t.double() if t.is_floating_point() else t for t in _inputs(4, 3, 2, 3, 4))
        self.assertTrue(torch.autograd.gradcheck(fast.fast_moe_bmm_dispatch, args, fast_mode=True))

    def test_bf16_forward_backward_and_saved_activations(self):
        args = _inputs()
        _check_routes(args, fast.fast_moe_bmm_dispatch, amp=True, reference=base._moe_bmm_dispatch)
        saved = []
        gemms = []
        bmm = torch.bmm

        def record(a, b):
            gemms.append((a.dtype, b.dtype))
            return bmm(a, b)

        with patch.object(torch, "bmm", record):
            with (
                torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t),
                torch.autocast("cpu", torch.bfloat16),
            ):
                y = fast.fast_moe_bmm_dispatch(*args)
            y.sum().backward()
        self.assertEqual(gemms, [(torch.bfloat16, torch.bfloat16)] * 6)
        activations = [t for t in saved if t.is_floating_point() and all(t is not p for p in args)]
        self.assertEqual([t.dtype for t in activations], [torch.bfloat16] * 3)

    def test_eval_and_flop_counter_are_unpadded(self):
        args = _inputs()
        with patch.object(fast._Experts, "apply", side_effect=AssertionError):
            fast.fast_moe_bmm_dispatch(*args, training=False)
            with FlopCounterMode(display=False) as count:
                fast.fast_moe_bmm_dispatch(*args).sum().backward()
        self.assertEqual(count.get_total_flops(), 12 * args[1].numel() * 17 * 35)

    def test_suffix_matches_values_and_all_gradients(self):
        ids = torch.tensor([[1, 3, 4, 3, 4, 3, 4, 3, 4, 1, 3, 4, 3], [1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]])
        mask = torch.ones_like(ids)
        mask[1, [0, 3, 11, 12]] = 0
        for seq, pad in [
            (ids, mask),
            (ids[:, :1], mask[:, :1]),
            (ids, mask * 0),
            (torch.arange(17)[None], None),
        ]:
            pos, valid, allow = base.layout(seq, pad, 1, True)
            dist = (pos[:, :, None] - pos[:, None, :]).clamp_min(0).float().log1p_().requires_grad_()
            wl = torch.randn(*seq.shape, 4, requires_grad=True)
            slope = torch.tensor(0.13, requires_grad=True)
            for targets in (None, seq.roll(-1, 1)):
                args = seq, allow, pos, valid, dist, wl, slope, targets
                for chunk in (1, 3, 128):
                    got = fast.fast_suffix_probs(*args, chunk_size=chunk)
                    want = base._compute_suffix_probs(*args)
                    for a, b in zip(got, want):
                        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
                    grad = torch.randn_like(got[1])
                    variables = wl, slope, dist
                    for a, b in zip(
                        torch.autograd.grad(got[1], variables, grad),
                        torch.autograd.grad(want[1], variables, grad),
                    ):
                        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)

    def test_six_grams_and_no_saved_quadratic_scratch(self):
        ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 7, 2, 3, 4, 5, 6, 7, 8]])
        pos, valid, allow = base.layout(ids, None, 1, True)
        dist = torch.zeros_like(allow, dtype=torch.float)
        wl = torch.zeros(*ids.shape, 6)
        wl[..., 5] = 3
        args = ids, allow, pos, valid, dist, wl.requires_grad_(), torch.tensor(0.0)
        _, attn, _ = fast.fast_suffix_probs(*args, None, chunk_size=2)
        torch.testing.assert_close(attn[0, 13, 5], torch.sigmoid(torch.tensor(3.0)))
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            _, prob, _ = fast.fast_suffix_probs(*args, ids.roll(-1, 1), chunk_size=2)
        self.assertTrue(all(t.ndim < 3 or t.size(-1) < ids.size(1) or t is allow or t is dist for t in saved))
        prob.sum().backward()
        self.assertTrue(wl.grad.isfinite().all())

    def test_installed_training_and_audit(self):
        cfg = MoMEGolfoConfig(
            "mome_ultra",
            vocab_size=32,
            hidden_size=24,
            head_dim=6,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_moe_experts=4,
            moe_topk=2,
            moe_expert_dim=16,
            moe_shared_dim=20,
            bigram_buckets=41,
            pointer_dim=4,
        )
        ref = base.MoMEGolfoForCausalLM(cfg)
        model = copy.deepcopy(ref)
        ids = torch.tensor([[1, 3, 4, 3, 4, 3, 4, 5], [2, 2, 1, 5, 2, 5, 2, 5]])
        pad = torch.ones_like(ids)
        pad[1, :2] = 0
        targets = ids.roll(-1, 1)
        expected = ref(ids, attention_mask=pad, targets=targets)
        expected.backward()
        with patch.object(base, "_compute_suffix_probs", base._compute_suffix_probs):
            fast.install_fast_paths(model)
            actual = model(ids, attention_mask=pad, targets=targets)
            torch.testing.assert_close(actual, expected)
            actual.backward()
            for (name, p), (other, q) in zip(ref.named_parameters(), model.named_parameters()):
                self.assertEqual(name, other)
                torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4, msg=name)
            for a, b in zip(ref.blocks, model.blocks):
                torch.testing.assert_close(a.moe._load_accum, b.moe._load_accum)
            model.zero_grad(set_to_none=True)
            report = audit_flops(model, 1, 2, seq_len=8)
            self.assertTrue(report["within_minigolfo_cap"])

    def test_grouped_when_interpreter_or_cuda_available(self):
        if fast.triton is not None and os.getenv("TRITON_INTERPRET") == "1":

            def interpreter(x, idx, gates, w1, w2):
                s, order = idx.flatten().sort(stable=True)
                starts = torch.searchsorted(s, torch.arange(w1.size(0) + 1)).int()
                return fast._Experts.apply(x, gates, w1, w2, order, starts, None, idx.numel(), x.dtype)

            for n, d, r in [(140, 17, 35), (77, 65, 66)]:
                args = _inputs(n=n, d=d, r=r)
                args[1].random_(4)
                _check_routes(args, interpreter)
                args[1].fill_(3)
                _check_routes(args, interpreter)
        elif torch.cuda.is_available() and fast.triton is not None:
            args = _inputs(n=175, e=7, d=64, r=96, device="cuda")
            for amp in (False, True):
                _check_routes(
                    args,
                    lambda *a: fast.fast_moe_bmm_dispatch(*a, grouped=True),
                    amp=amp,
                    reference=base._moe_bmm_dispatch,
                )
        else:
            # Exercise the static grid bound even without Triton.
            for n in (1, 64, 65, 48000):
                sizes = torch.randint(0, 32, (n,)).bincount(minlength=32)
                tiles = (sizes + fast._TILE - 1) // fast._TILE
                self.assertLessEqual(tiles.sum(), (n + fast._TILE - 1) // fast._TILE + 31)


if __name__ == "__main__":
    unittest.main()
