"""Offline CPU checks for python -m unittest -v mome.research.test_mome_variants."""

import unittest

import torch
import torch.nn.functional as F

from ..configuration_mome import MoMEGolfoConfig
from ..flops_audit import audit_flops
from ..modeling_mome import MoMEGolfoForCausalLM, layout
from ..optim import MoMEOptimizer
from .mome_variants import (
    VARIANTS,
    VariantLM,
    audit_variant,
    dual_hash,
    dual_primes,
    trigram_hash,
    ultra_costs,
)


def tiny(variant):
    torch.manual_seed(101)
    cfg = MoMEGolfoConfig(
        "mome_ultra",
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        head_dim=8,
        vocab_size=64,
        num_moe_experts=4,
        moe_topk=2,
        moe_expert_dim=16,
        moe_shared_dim=24,
        pointer_heads=2,
        pointer_dim=8,
        bigram_buckets=128,
        mome_slots=8,
        bigram_slots=6,
    )
    return MoMEGolfoForCausalLM(cfg) if variant == "stock" else VariantLM(cfg, variant)


class TestVariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old)
        cls.x = torch.tensor(
            [
                [1, 23, 12, 23, 1, 17, 18, 19, 17, 18, 17, 22],
                [9, 13, 14, 14, 1, 1, 12, 13, 14, 15, 13, 14],
            ]
        )

    @torch.no_grad()
    def test_matched_ultra_at_init(self):
        ref = tiny("stock").eval()
        logits = ref(self.x).logits
        for variant in ("control", "C", "C-linear", "C-conv", "D"):
            with self.subTest(variant=variant):
                m = tiny(variant).eval()
                torch.testing.assert_close(m(self.x).logits, logits, atol=0, rtol=0)
                y = self.x.roll(-1, dims=1)
                torch.testing.assert_close(m(self.x, targets=y), ref(self.x, targets=y), atol=0, rtol=0)
                if variant == "D":
                    for block in m.blocks:
                        block.key_mix.fill_(0.5)
                    self.assertFalse(torch.equal(m(self.x).logits, logits))

    @torch.no_grad()
    def test_causality_eos_and_padding(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                m = tiny(variant).eval()
                # Exercise every path after the initially neutral gates have moved.
                for name, p in m.named_parameters():
                    if any(s in name for s in ("router.", "value_gate.", "key_mix", "v0_mix")):
                        p.normal_(std=0.1)
                x = self.x
                logits = m(x).logits
                self.assertTrue(logits.isfinite().all())
                future = x.clone()
                future[:, 8:] = torch.tensor([1, 7, 7, 7])
                prefix = x.clone()
                prefix[:, :4] = torch.tensor([6, 1, 2, 2])
                # Swapping the two examples keeps the same token count per
                # sparse FFN expert. Compare the first prefix and last suffix
                # so the tested tokens also keep their packed row positions.
                for row in x.split(1):
                    changed = row.clone()
                    changed[:, 8:] = future[:1, 8:]
                    a = m(torch.cat((row, changed))).logits[0, :8]
                    b = m(torch.cat((changed, row))).logits[0, :8]
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                    changed = row.clone()
                    changed[:, :4] = prefix[:1, :4]
                    a = m(torch.cat((row, changed))).logits[-1, 4:]
                    b = m(torch.cat((changed, row))).logits[-1, 4:]
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                # With different expert workloads, CPU GEMMs can round differently.
                torch.testing.assert_close(m(future).logits[:, :8], logits[:, :8], rtol=0, atol=1e-5)
                torch.testing.assert_close(m(prefix).logits[:, 4:], logits[:, 4:], rtol=0, atol=1e-5)
                torch.testing.assert_close(m(x[:, 4:]).logits, logits[:, 4:], rtol=0, atol=1e-5)
                for pad in ((3, 0), (0, 3)):
                    mask = F.pad(torch.ones_like(x), pad)
                    padded = F.pad(x, pad, value=1)
                    result = m(padded, attention_mask=mask).logits
                    self.assertTrue(result.isfinite().all())
                    torch.testing.assert_close(result[:, mask[0].bool()], logits, rtol=0, atol=1e-5)
                    other = padded.masked_fill(~mask.bool(), 47)
                    again = m(other, attention_mask=mask).logits
                    torch.testing.assert_close(
                        again[:, mask[0].bool()],
                        result[:, mask[0].bool()],
                        rtol=0,
                        atol=1e-5,
                    )
                self.assertTrue(m(x, attention_mask=torch.zeros_like(x)).logits.isfinite().all())
                self.assertTrue(m(x[:, :1]).logits.isfinite().all())

    @torch.no_grad()
    def test_memory_exact_at_context_1000(self):
        # Change both sides of a protected interval independently of the
        # backbone. Random hidden states also exercise the lagged router taps.
        keep = slice(500, 800)

        def read_all(model, ids, hidden):
            pos, valid, _ = layout(ids, None, 1, True)
            tables = model.tables(ids, valid)
            return [
                model.read_memory(i, hidden, ids, pos, valid, tables)[:, keep]
                for i in range(len(model.blocks))
            ]

        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = tiny(variant).eval()
                for name, p in model.named_parameters():
                    if "router." in name or "value_gate." in name:
                        p.normal_(std=0.1)
                x = torch.randint(2, 64, (1, 1000))
                x[:, 500] = 1
                h = torch.randn(1, 1000, 48)
                other = torch.randint(2, 64, x.shape)
                other_h = torch.randn_like(h)
                other[:, keep] = x[:, keep]
                other_h[:, keep] = h[:, keep]

                torch.testing.assert_close(
                    read_all(model, x, h), read_all(model, other, other_h), atol=0, rtol=0
                )

    def test_bf16_gradients_and_optimizer(self):
        x, y = self.x[:, :-1], self.x[:, 1:]
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                m = tiny(variant).train()
                opt = MoMEOptimizer(m)
                # The zero output projection and router deliberately delay
                # gradients to gate input matrices and convolution taps one step.
                for step in range(2):
                    opt.zero_grad()
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        loss = m(x, targets=y)
                    self.assertTrue(loss.isfinite())
                    loss.backward()
                    for name, p in m.named_parameters():
                        self.assertIsNotNone(p.grad, name)
                        self.assertTrue(p.grad.isfinite().all(), name)
                        if step and any(
                            tag in name
                            for tag in (
                                ".mome.",
                                ".bigram.",
                                ".second.",
                                ".trigram.",
                                "key_mix",
                            )
                        ):
                            self.assertTrue(p.grad.any(), name)
                    if variant == "A":
                        for bank in (m.bigram_memory, m.blocks[1].mome.memory):
                            self.assertTrue(bank.grad[:, -1].any())
                            self.assertTrue(bank.grad[:, :-1].any())
                    if variant.startswith("B"):
                        pieces = m.bigram_memory.grad.flatten(0, 1).split([r * s for r, s in m.shapes])
                        for piece, (r, s) in zip(pieces, m.shapes, strict=True):
                            self.assertTrue(piece.view(r, s, -1)[:-1].any())
                    opt.step()

    @torch.no_grad()
    def test_shared_is_always_added(self):
        m = tiny("A")
        pos, valid, _ = layout(self.x, None, 1, True)
        h = torch.randn(*self.x.shape, m.config.hidden_size)
        for i in (0, 1):
            reader = m.blocks[i].mome or m.blocks[i].bigram
            bank = reader.memory if reader.memory is not None else m.bigram_memory
            reader.router.weight.normal_()
            bank[:, :-1].fill_(2)
            bank[:, -1].fill_(3)
            out = m.read_memory(i, h, self.x, pos, valid, m.tables(self.x, valid))
            torch.testing.assert_close(out, torch.full_like(out, 5))

    def test_hash_pairs_and_missing_history(self):
        vocab = 64
        p, q = dual_primes(128, vocab)
        pairs = torch.cartesian_prod(torch.arange(vocab), torch.arange(vocab))
        a, b = dual_hash(pairs, torch.ones_like(pairs, dtype=torch.bool), -1, vocab, (p, q))
        self.assertEqual((a[:, 1] * q + b[:, 1]).unique().numel(), vocab**2)
        self.assertLess(a[:, 1].unique().numel(), vocab**2)
        u, v = dual_primes(196608, 16384)
        self.assertEqual((u, v), (98299, 98317))
        self.assertGreaterEqual(u * v, 16384**2)
        ids = torch.tensor([[7, 8, 9, 1, 3, 4, 5, 6, 7, 8, 9]])
        valid = torch.ones_like(ids, dtype=torch.bool)
        valid[:, 7] = False
        a, b = dual_hash(ids, valid, 1, vocab, (p, q))
        for keys, sentinel in ((a, p), (b, q)):
            self.assertEqual(keys.eq(sentinel).nonzero()[:, 1].tolist(), [0, 3, 4, 7, 8])
        tri = trigram_hash(ids, valid, 1, 64)
        self.assertEqual(tri.ne(63).nonzero()[:, 1].tolist(), [2, 6, 10])
        self.assertEqual(tri[0, 2], tri[0, 10])

    @torch.no_grad()
    def test_router_lag_and_full_gate(self):
        reader = tiny("C").blocks[1].mome
        pos, valid, _ = layout(self.x, None, 1, True)
        h = torch.randn(*self.x.shape, 48)
        self.assertTrue((2 * reader.value_gate(h).sigmoid() == 1).all())
        reader.value_gate[0].weight.zero_()
        reader.value_gate[0].weight[0, -1] = 1
        reader.value_gate[-1].weight[:, 0] = 1
        self.assertTrue(reader.value_gate(h).any())
        reader.canon.weight.zero_()
        reader.canon.weight[3].fill_(1)
        result = reader.canon(h, pos, valid)
        torch.testing.assert_close(result[:, 3], h[:, 3] + h[:, 0])
        torch.testing.assert_close(result[:, 4:7], h[:, 4:7])

    def test_analytic_costs_vs_measured_gemms(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = tiny(variant)
                actual = audit_flops(model, steps=3, batch=2, seq_len=12)
                estimate = audit_variant(model, steps=3, batch=2, seq_len=12)
                tokens = actual["tokens"]
                extra_hashes = len(model.shapes) - 1
                self.assertEqual(
                    estimate["flops_extended_causal"],
                    actual["flops_extended_causal"] + 16 * tokens * extra_hashes,
                )
                extra = 4 * 2 * 8 if variant == "A" else 0
                self.assertEqual(
                    estimate["flops_6nd_active"],
                    actual["flops_6nd_active"] + 6 * tokens * extra,
                )

    def test_full_ultra_costs(self):
        rows = {r["variant"]: r for r in ultra_costs()}
        base = rows["control"]
        self.assertEqual(
            (base["total"], base["active"], base["flops_reported"]),
            (713910859, 79859275, 280991332752377184),
        )
        self.assertEqual(rows["A"]["total"] - base["total"], (9 * 16384 + 196608) * 64)
        self.assertEqual(rows["A"]["active"] - base["active"], 18 * 4 * 64)
        self.assertEqual(rows["D"]["total"] - base["total"], 18 * 4)
        for row in rows.values():
            self.assertGreater(row["headroom"], 0)
            self.assertEqual(row["adamw_bytes"], row["total"] * 16)
        for metric in ("total", "active", "delta_flops"):
            for name, a, b in (("B", "B-dual", "B-tri"), ("C", "C-linear", "C-conv")):
                self.assertEqual(rows[name][metric] + base[metric], rows[a][metric] + rows[b][metric])


if __name__ == "__main__":
    unittest.main()
