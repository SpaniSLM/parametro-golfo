# SPDX-License-Identifier: Apache-2.0
"""MorfMoRE CPU invariants. No network, evaluation corpus or CUDA required."""

import io
import json
import math
import sys
import tempfile
import unicodedata
import unittest
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

from morfmore import MorfMoRELM, data, eval_run, optim
from morfmore.budget import CUTS, PLAN_CAP, PRESETS, ROOT, TOKENIZER, WAVE1, WAVE2, audit, executed_flops, preset
from morfmore.modeling_morfmore import ExpertPool, MoRE, causal_sdpa, suffix_matches
from morfmore.optim import Optimizer, Recipe, lr_scale, orthogonalize, router_gamma
from morfmore.train import export_checkpoint, parse_args, run

with patch.object(sys, "path", [str(ROOT / "leaderboard"), *sys.path]):
    from leaderboard.verificar import contar_parametros, preparar_modelo


class CPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(101)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ids = torch.tensor([[2, 4, 2, 4, 5, 1, 4, 5, 4, 5, 3, 5, 3, 5, 6, 2],
                                 [1, 1, 7, 3, 8, 1, 9, 8, 9, 8, 9, 8, 9, 3, 3, 3]])

    @torch.no_grad()
    def test_exact_bytelevel_multiset_and_canonical_map(self):
        c, _ = preset(PRESETS[0], smoke=True)
        model = MorfMoRELM(c).double()
        vocab = json.loads(TOKENIZER.read_bytes())["model"]["vocab"]
        reverse = {char: i for i, char in bytes_to_unicode().items()}
        gram_ids, first = {}, {}
        flat, offsets = model.flat_ids.tolist(), model.offsets.tolist()
        self.assertEqual((len(vocab), len(flat), offsets[0], offsets[-1]), (16384, 317388, 0, len(flat)))
        weight = model.morph_emb.weight
        pooled = F.embedding_bag(model.flat_ids, weight, model.offsets, mode="mean", include_last_offset=True)
        for i, token in enumerate(sorted(vocab, key=vocab.get)):
            decoded = bytes(map(reverse.__getitem__, token)).decode("utf-8", errors="surrogateescape")
            key = unicodedata.normalize("NFKC", decoded).lower().strip()
            self.assertEqual(model.canon_map[i].item(), first.setdefault(key, i))
            chars = [-1, *map(ord, decoded), -2]
            expected = []
            for n in range(2, 5):
                for gram in zip(*(chars[j:] for j in range(n))):
                    expected.append(gram_ids.setdefault(gram, len(gram_ids)))
            self.assertEqual(flat[offsets[i]:offsets[i + 1]], expected)
            if i in (0, 1, 10635, 16383) or i % 127 == 0:
                torch.testing.assert_close(pooled[i], weight[expected].mean(0), atol=1e-14, rtol=0)
        self.assertEqual(len(set(flat)), len(gram_ids))
        self.assertEqual(len(gram_ids), 28286)
        a, head, b = model.compose()
        self.assertIs(head, a)
        torch.testing.assert_close(a, model.tokens.weight + pooled @ model.morph_proj.weight.T)
        torch.testing.assert_close(b, model.mos_base.weight + pooled)

    @torch.no_grad()
    def test_strict_causality_and_document_reset(self):
        for name in PRESETS:
            model = MorfMoRELM(preset(name, smoke=True)[0]).eval()
            for p in model.parameters():
                p.add_(0.03 * torch.randn_like(p))
            baseline = model(self.ids).logits
            for pos in range(self.ids.size(1)):
                with self.subTest(preset=name, pos=pos):
                    changed = self.ids.clone()
                    changed[:, pos] += 17
                    after = model(changed).logits
                    self.assertTrue(torch.equal(after[:, :pos], baseline[:, :pos]))
                    if pos < 5:
                        self.assertTrue(torch.equal(after[:, 5:], baseline[:, 5:]))
            changed = self.ids.clone()
            changed[:, :5] = 1
            self.assertTrue(torch.equal(model(changed).logits[:, 5:], baseline[:, 5:]))
            self.assertTrue(torch.isfinite(model(self.ids[:, :1]).logits).all())

    def test_tn_memory_exact_crt_and_reset(self):
        model = MorfMoRELM(preset(PRESETS[0], smoke=True)[0])
        doc = (self.ids == 1).cumsum(-1)
        mem = model.tn(self.ids, doc, model.canon_map)
        self.assertEqual(math.gcd(16381, 16411), 1)
        self.assertGreater(16381 * 16411, 16384**2)
        u0, u1, u2 = model.tn.factors
        for row, tokens in enumerate(self.ids):
            canon = model.canon_map[tokens]
            for t, token in enumerate(tokens):
                entry = mem[row, t]
                if not t or token == 1:
                    self.assertEqual(entry.abs().sum().item(), 0)
                    continue
                q = 16384 * tokens[t - 1] + token
                bigram = u0(canon[t]) * u1(canon[t - 1])
                tri = bigram * u2(canon[t - 2]) if t >= 2 and tokens[t - 1] != 1 else bigram * 0
                expected = torch.cat([bigram, tri, *(tab(q % tab.num_embeddings) for tab in model.tn.residues)])
                torch.testing.assert_close(entry, expected, rtol=0, atol=0)

    def test_suffix_longest_order_mode_and_recency(self):
        ids = torch.tensor([[1, 2, 5, 2, 4, 2, 5, 3, 2, 5, 2, 4, 2, 5, 1, 2],
                            [1, 9, 4, 9, 3, 9, 4, 9, 4, 9, 4, 9, 2, 9, 4, 9]])
        doc = (ids == 1).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril()
        prob, cont, modal, features, valid = suffix_matches(ids, allowed, torch.double)
        orders = set()
        for row, tokens in enumerate(ids.tolist()):
            start = 0
            for t, token in enumerate(tokens):
                if token == 1:
                    start = t
                matches = []
                for n in range(4, 0, -1):
                    matches = [j for j in range(start + n - 1, t)
                               if tokens[j - n + 1:j + 1] == tokens[t - n + 1:t + 1]]
                    if matches:
                        break
                self.assertEqual(valid[row, t].item(), bool(matches))
                self.assertEqual(prob[row, t].nonzero().flatten().tolist(), matches)
                if not matches:
                    self.assertTrue(all(f[row, t] == 0 for f in features))
                    continue
                orders.add(n)
                choices = [tokens[j + 1] for j in matches]
                self.assertEqual(cont[row, matches].tolist(), choices)
                mode, votes = Counter(choices).most_common(1)[0]
                self.assertEqual(modal[row, t].item(), mode)
                self.assertEqual(prob[row, t, matches].tolist(), [1 / len(matches)] * len(matches))
                expected = [n / 4, math.log1p(t - matches[-1]), votes / len(matches), math.log1p(len(matches))]
                for f, target in zip(features, expected):
                    self.assertAlmostEqual(f[row, t].item(), target, places=12)
        self.assertEqual(orders, {1, 2, 3, 4})

    def test_normalization_and_chunked_nll(self):
        for name in PRESETS:
            for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
                with self.subTest(preset=name, dtype=dtype):
                    c, _ = preset(name, smoke=True)
                    if name in WAVE1:
                        c.tie_word_embeddings = name != PRESETS[2]
                    model = MorfMoRELM(c).to(dtype).eval()
                    ids, y = self.ids[:, :-1], self.ids[:, 1:]
                    with torch.no_grad():
                        logits = model(ids).logits
                        self.assertEqual(logits.dtype, dtype)
                        self.assertLess((logits.exp().sum(-1) - 1).abs().max().item(), tol)
                        expected = -logits.gather(-1, y[..., None]).squeeze(-1)
                    loss, nll, stats = model.objective(ids, y, return_stats=True)
                    self.assertLess((nll - expected).abs().max().item(), tol)
                    self.assertGreater(stats[1].item(), 0)
                    self.assertGreater(stats[2].item(), 0)
                    self.assertAlmostEqual(stats[3].item(), 1 / (1 + math.exp(2)) if c.use_mos_morph else 0, places=6)
                    loss.backward()
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in model.parameters()))
                    self.assertGreater(model.abstain[0].weight.grad[:, -10:].abs().sum().item(), 0)

    @torch.no_grad()
    def test_verification_reuses_each_vocab_matmul(self):
        c, _ = preset(PRESETS[0], smoke=True)
        model = MorfMoRELM(c).eval()
        shapes = []
        linear = F.linear

        def record(x, weight, *args, **kwargs):
            if weight.size(0) == c.vocab_size:
                shapes.append(tuple(x.shape))
            return linear(x, weight, *args, **kwargs)

        inputs = self.ids.repeat(33, 1)
        with patch.object(F, "linear", record):
            model.objective(inputs, inputs)
        self.assertEqual(shapes, [(1024, 32), (1024, 8), (32, 32), (32, 8)])

    def test_pool_ownership_and_optimizer_coverage(self):
        for name in PRESETS:
            c, r = preset(name, smoke=True)
            c.num_hidden_layers = 12
            model = MorfMoRELM(c)
            routes = [layer.ffn for layer in model.layers]
            self.assertEqual(len({id(f.router.weight) for f in routes}), 12)
            self.assertEqual(len({id(f.depth_scale) for f in routes}), 12)
            self.assertEqual([layer.pool_id for layer in model.layers],
                             [i // (12 // c.num_pools) for i in range(12)])
            state = model.state_dict()
            for pool in model.pools:
                self.assertEqual(sum(v.data_ptr() == pool.w_up.data_ptr() for v in state.values()), 1)
            opt = Optimizer(model, r)
            covered = [p for group in opt.groups.values() for p in group]
            covered.extend(p for group in opt.adam.param_groups for p in group["params"])
            self.assertCountEqual(map(id, covered), map(id, model.parameters()))
            model.objective(self.ids, self.ids)[0].backward()
            with patch.object(optim, "orthogonalize", wraps=orthogonalize) as ns:
                opt.step(0)
            shapes = [tuple(call.args[0].shape) for call in ns.call_args_list]
            for dims in [(16, 32), (32, 16)]:
                self.assertEqual(shapes.count((c.num_pools * c.moe_experts, *dims)), 1)
            for call in ns.call_args_list:
                expert = call.args[0].size(0) == c.num_pools * c.moe_experts
                self.assertEqual(call.args[1], r.expert_ns_iters if expert else r.ns_iters)
            active = 12 * self.ids.numel() * c.moe_topk
            self.assertEqual(model.update_router_biases(0.004)[1], active)
            self.assertTrue(all(f._load_acc.sum() == 0 for f in routes))

    def test_routed_bmm_forward_and_backward(self):
        for name in (PRESETS[0], PRESETS[2]):
            c, _ = preset(name, smoke=True)
            pool, route = ExpertPool(c).double(), MoRE(c).double()
            x = torch.randn(19, c.hidden_size, dtype=torch.double, requires_grad=True)
            route.router_bias[0] = -1
            actual, _ = route.routed(x, pool)
            p = F.linear(x.float(), route.router.weight.float()).sigmoid()
            indices = (p + route.router_bias.float()).topk(c.moe_topk, -1).indices
            weights = p.gather(1, indices)
            weights = weights / weights.sum(1, keepdim=True)
            ref = torch.zeros_like(x)
            for i in range(c.moe_experts):
                rows, k = (indices == i).nonzero(as_tuple=True)
                h = F.linear(x[rows], pool.w_up[i])
                if c.ffn_act == "xielu":
                    ap, an = F.softplus(pool.act.alpha_p[i]), F.softplus(pool.act.alpha_n[i])
                    h = 0.5 * h + torch.where(h > 0, ap * h.square(), an * (h.clamp(-10, 0).expm1() - h))
                else:
                    h = h.relu().square()
                y = F.linear(h, pool.w_down[i]) * weights[rows, k, None]
                ref = ref.index_add(0, rows, y)
            torch.testing.assert_close(actual, ref, rtol=0, atol=1e-14)
            params = [x, route.router.weight, *pool.parameters()]
            upstream = torch.randn_like(actual)
            got = torch.autograd.grad(actual, params, upstream)
            expected = torch.autograd.grad(ref, params, upstream)
            for g, want in zip(got, expected):
                torch.testing.assert_close(g, want, atol=1e-12, rtol=1e-7)

    @unittest.skipUnless(hasattr(F, "grouped_mm"), "PyTorch build without grouped_mm")
    def test_grouped_bf16_on_cpu_with_empty_experts(self):
        for name in (PRESETS[0], PRESETS[2]):
            c, _ = preset(name, smoke=True)
            pool = ExpertPool(c).bfloat16()
            x = torch.randn(17, 32, dtype=torch.bfloat16, requires_grad=True)
            idx = torch.rand(17, 6).topk(4, dim=-1).indices + 1
            load = torch.bincount(idx.flatten(), minlength=8)
            padded, pad = pool.dispatch(x, idx, load)
            self.assertGreater(pad, 0)
            with patch("morfmore.modeling_morfmore.use_grouped_mm", lambda _: True):
                try:
                    grouped, pad = pool.dispatch(x, idx, load)
                except NotImplementedError:
                    self.skipTest("PyTorch build without CPU grouped_mm")
            self.assertEqual(pad, 0)
            self.assertEqual(grouped.size(0), idx.numel())
            torch.testing.assert_close(grouped, padded, atol=1e-5, rtol=0.01)
            args = (x, *pool.parameters())
            upstream = torch.randn_like(grouped)
            got = torch.autograd.grad(grouped, args, upstream)
            expected = torch.autograd.grad(padded, args, upstream)
            torch.testing.assert_close(got, expected, atol=1e-4, rtol=0.02)

    def test_simrouter_training_only(self):
        c, _ = preset(PRESETS[2], smoke=True)
        layer = MoRE(c)
        pool = ExpertPool(c)
        x = torch.randn(103, c.hidden_size, requires_grad=True)
        output, sim = layer.routed(x, pool)
        idx = torch.linspace(0, len(x) - 1, 64).long()
        u = F.normalize(x.detach()[idx], dim=-1)
        p = F.normalize(layer.router(x).sigmoid()[idx], dim=-1)
        ref = 0.005 * ((p @ p.T - (u @ u.T).relu())**2).mean()
        torch.testing.assert_close(sim, ref)
        expected = torch.autograd.grad(ref, x)[0]
        sim.backward()
        torch.testing.assert_close(x.grad, expected)
        self.assertGreater(layer.router.weight.grad.norm().item(), 0)
        self.assertTrue(torch.isfinite(layer.router.weight.grad).all())
        before = layer._load_acc.clone()
        layer.eval()
        pred, penalty = layer.routed(x, pool)
        self.assertEqual(penalty.item(), 0)
        self.assertTrue(torch.equal(before, layer._load_acc))
        self.assertTrue(torch.equal(pred, output))

    def test_ns5_and_schedules(self):
        for m, n in [(8, 12), (12, 8), (8, 8)]:
            x = torch.randn(5, m, n, dtype=torch.double)
            x[0].zero_()
            expected = []
            for matrix in x:
                y = matrix.T if m > n else matrix
                y = y / (y.norm() + 1e-7)
                for i in range(5):
                    a, b, d = (1.875, -1.25, 0.375) if i == 4 else (3.4445, -4.775, 2.0315)
                    g = y @ y.T
                    y = a * y + (b * g + d * g @ g) @ y
                expected.append(y.T if m > n else y)
            torch.testing.assert_close(orthogonalize(x), torch.stack(expected), rtol=0, atol=1e-12)
        for step, value in [(1, .001), (300, .001), (301, .001), (7000, .001),
                            (7500, .0005), (8000, 0), (10000, 0)]:
            self.assertAlmostEqual(router_gamma(step, 10000), value)
        r = Recipe()
        self.assertEqual(lr_scale(199, r), 1)
        self.assertEqual(lr_scale(7499, r), 1)
        self.assertAlmostEqual(lr_scale(9999, r), .03)
        self.assertAlmostEqual(lr_scale(9999, replace(r, schedule="cosine")), .03)

    @torch.no_grad()
    def test_hf_roundtrip_and_official_parameter_count(self):
        for name in PRESETS:
            c, r = preset(name, smoke=True)
            model = MorfMoRELM(c).eval()
            for p in model.parameters():
                p.add_(0.01 * torch.randn_like(p))
            model.layers[0].ffn.router_bias.uniform_(-.03, .03)
            dst = self.root / name
            export_checkpoint(model, model.state_dict(), dst)
            self.assertTrue(preparar_modelo(dst, codigo_revisado=True))
            self.assertEqual(contar_parametros(dst), audit(c, r)["parametros"]["totales"])
            self.assertEqual(AutoTokenizer.from_pretrained(dst).eos_token_id, 1)
            restored = AutoModelForCausalLM.from_pretrained(dst, trust_remote_code=True)
            torch.testing.assert_close(restored(self.ids).logits, model(self.ids).logits, atol=0, rtol=0)
            for field in ("flat_ids", "offsets", "canon_map"):
                self.assertNotIn(field, restored.state_dict())
                self.assertTrue(torch.equal(getattr(model, field), getattr(restored, field)))

    def test_production_budget_and_shared_ns_cost(self):
        for name in WAVE1:
            c, r = preset(name)
            report = audit(c, r)
            self.assertEqual((r.max_rows, r.batch, r.micro, c.max_position_embeddings), (500000, 50, 10, 1000))
            self.assertEqual(report["tokens"], 500_000_000)
            self.assertEqual([r.steps * pct // 100 for pct in CUTS], [1000, 2500, 5000, 7500, 10000])
            self.assertEqual(report["flops_6nd_active"], 6 * report["parametros"]["activos"] * 500_000_000)
            for key in ("flops_6nd_active", "F_causal_total", "F_square_total"):
                self.assertGreater(report[key], 0)
                self.assertLessEqual(report[key], 293 * 10**15)
            self.assertEqual(executed_flops(report, r.steps, report["active_slots"]), report["F_square_total"])
            d, kv = c.hidden_size, c.head_dim * c.num_key_value_heads

            def ns(rows):
                a, b = sorted((rows, d))
                return 5 * (4 * a * a * b + 2 * a**3)

            per_layer = 2 * ns(d // 2) + 2 * ns(kv) + ns(d) + 2 * ns(c.moe_shared_ffn)
            per_pool = 2 * c.moe_experts * ns(c.moe_expert_ffn)
            self.assertEqual(report["breakdown"]["newton_schulz"],
                             r.steps * (12 * per_layer + c.num_pools * per_pool))
            self.assertEqual(report["attention_square"], 6 * 2 * 12 * d * 1000 * 500_000_000)
            self.assertGreater(audit(c, replace(r, micro=5))["F_square_total"], report["F_square_total"])
            with self.assertRaises(ValueError):
                audit(c, replace(r, expert_ns_iters=100))

    def test_verified_mmap_and_corruption(self):
        rows = np.arange(4 * 1001).reshape(4, 1001)
        source = self.root / "train-00000-of-00004.parquet"
        pq.write_table(pa.table({"tokens": rows.tolist()}), source)
        cache = self.root / "cache"
        with patch.object(data, "SHA", data.digest(source)), patch.object(data, "ROWS", 4):
            prefix = data.Prefix(4, self.root, cache)
            self.assertFalse(prefix.data.flags.writeable)
            np.testing.assert_array_equal(prefix.batch(1, 4), rows[1:])
            with self.assertRaises(IndexError):
                prefix.batch(0, 5)
            del prefix
            (cache / f"{data.SHA}.u16").write_bytes(b"corrupt")
            recovered = data.Prefix(4, self.root, cache)
            np.testing.assert_array_equal(recovered.batch(0, 4), rows)
            del recovered
            source.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                data.Prefix(4, self.root, cache)
        with self.assertRaises(ValueError):
            data.Prefix(1_500_001, self.root, cache)

    def test_smoke_exact_resume_and_branch(self):
        def train(path, stop, *extra):
            argv = ["--smoke", "--out", str(path), "--preset", PRESETS[2], "--stop", str(stop),
                    "--resume-every", "2", "--save-branch-pct", "10", *extra]
            with redirect_stdout(io.StringIO()):
                return run(parse_args(argv))

        one, two = self.root / "one", self.root / "two"
        train(one, 5)
        train(two, 2)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            train(two, 5, "--seed", "102")
        with (two / "log.jsonl").open("ab") as log:
            log.write(b"interrupted write")
        result = train(two, 5)
        self.assertTrue(result["parcial"])
        self.assertEqual(result["tokens"], 5 * 2 * 16)
        self.assertTrue((two / "branch_10/state.pt").exists())
        self.assertTrue((two / "ck_025/model.safetensors").exists())
        logs = [json.loads(s) for s in (two / "log.jsonl").read_text().splitlines()]
        self.assertEqual([log["step"] for log in logs], [1, 2, 3, 4, 5])
        for key in ("loss", "sim_loss", "copy_w", "suffix_w", "mos_pi2", "tokens_por_s",
                    "load_ratio", "vram_max_gb", "flops"):
            self.assertTrue(math.isfinite(logs[-1][key]))
        self.assertGreater(logs[-1]["sim_loss"], 0)
        states = [torch.load(p / "_resume/state.pt", map_location="cpu", weights_only=True) for p in (one, two)]
        for field in ("model", "optimizer", "rng", "ema"):
            torch.testing.assert_close(states[0][field], states[1][field], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "complete"):
            eval_run.evaluate(two, self.root / "eval")

    def test_blockwise_sdpa_forward_backward_and_shapes(self):
        for t, bs in ((13, 4), (1000, 256)):
            q, k, v = [torch.randn(1, 2, t, 8, dtype=torch.double, requires_grad=True) for _ in range(3)]
            doc = torch.arange(t) // (t // 2 + 1)
            mask = (doc[:, None] == doc).tril()[None]
            full = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])
            with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
                block = causal_sdpa(q, k, v, mask, bs)
            shapes = [(a.args[0].size(2), a.args[1].size(2), a.args[2].size(2),
                       tuple(a.kwargs["attn_mask"].shape[-2:])) for a in sdpa.call_args_list]
            self.assertEqual(shapes, [(b-a, b, b, (b-a, b)) for a in range(0, t, bs) for b in [min(a+bs, t)]])
            upstream = torch.randn_like(full)
            grad = torch.autograd.grad(block, (q, k, v), upstream)
            expected = torch.autograd.grad(full, (q, k, v), upstream)
            for x, y in zip((block, *grad), (full, *expected)):
                self.assertLess((x - y).abs().max().item(), 1e-12)

    @torch.no_grad()
    def test_v2_pointer_counts_suffixes_and_modal_verification(self):
        model = MorfMoRELM(preset(WAVE2[0], smoke=True)[0]).double().eval()
        model.frequency_bias.copy_(torch.tensor([0.75, -0.5]))
        model.distance_bias.normal_()
        model.pointer.weight.zero_()
        model.suffix_decay.add_(torch.arange(4))
        ids = self.ids
        doc = (ids == 1).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril()
        x = torch.zeros(*ids.shape, model.config.hidden_size, dtype=torch.double)
        branches, candidates, avail, (conf, rec, support) = model.copy_v2(x, ids, allowed)
        self.assertTrue(avail.all(-1).any())
        for row, tokens in enumerate(ids.tolist()):
            start = 0
            for t, token in enumerate(tokens):
                if token == 1:
                    start = t
                counts = Counter(tokens[start:t+1])
                modes = []
                for i, (src, prob, mask) in enumerate(branches):
                    positions = list(range(start, t + (i == 0)))
                    if i >= 2:
                        n = i - 1
                        positions = [j for j in positions if j >= start+n-1 and
                                     tokens[j-n+1:j+1] == tokens[t-n+1:t+1]]
                    self.assertEqual(mask[row, t].nonzero().flatten().tolist(), positions)
                    self.assertEqual(bool(avail[row, t, i]), bool(positions))
                    votes = Counter()
                    scores = []
                    for j in positions:
                        choice = tokens[j + (i != 0)]
                        self.assertEqual(src[row, j], choice)
                        if i < 2:
                            dist_bias = model.distance_bias[i, int(math.log2(1 + t-j))]
                            scores.append(dist_bias.item() + model.frequency_bias[i].item() * math.log1p(counts[choice]))
                        else:
                            scores.append(-F.softplus(model.suffix_decay[i-2]).item() * (t-j))
                    expected = torch.zeros_like(prob[row, t])
                    expected[positions] = torch.tensor(scores, dtype=torch.double).softmax(-1)
                    torch.testing.assert_close(prob[row, t], expected, atol=1e-14, rtol=0)
                    for j in positions:
                        votes[tokens[j + (i != 0)]] += expected[j].item()
                    mode, mass = votes.most_common(1)[0] if votes else (0, 0)
                    modes.append(mode)
                    self.assertEqual(candidates[row, t, i].item(), mode)
                    self.assertAlmostEqual(conf[row, t, i].item(), mass, places=13)
                    last = max((j for j in positions if tokens[j + (i != 0)] == mode), default=t)
                    self.assertAlmostEqual(rec[row, t, i].item(), math.log1p(t-last) / math.log(1001), places=13)
                for i, mode in enumerate(modes):
                    expected = (modes.count(mode) - 1) / 5 if mode else 0
                    self.assertEqual(support[row, t, i].item(), expected)

    def test_v2_singletons_weighted_nll_and_rare_gate(self):
        c, _ = preset(WAVE2[1], smoke=True)
        model = MorfMoRELM(c).double()
        with torch.no_grad():
            model.mos_gate.weight.normal_()
        self.assertIsNot(model.tokens.weight, model.head.weight)
        ids, y = self.ids[:, :-1], self.ids[:, 1:].clone()
        y[0, :4] = torch.tensor([4095, 4096, 8000, 16000])
        weights = torch.tensor([0.3, 1.4], dtype=torch.double)
        with torch.no_grad():
            gen, zl, sim, _ = model.predict(ids)
            expected = -gen.gather(-1, y[..., None]).squeeze(-1)
            x = model.hidden(ids, model.compose()[0])[0]
            pi2 = model.mos_gate(x).softmax(-1)[..., 1]
        loss, nll, stats = model.objective(ids, y, return_stats=True, row_weights=weights)
        torch.testing.assert_close(nll, expected, rtol=0, atol=1e-12)
        self.assertAlmostEqual(loss.item(), ((expected * weights[:, None]).mean() +
                                             c.z_loss_weight * zl + sim).item(), places=12)
        self.assertAlmostEqual(stats[5].item(), pi2[y >= 4096].mean().item(), places=13)
        self.assertEqual(stats[6], 3)
        self.assertGreater(stats[4], 0)
        for t in (1, 6):
            starts = torch.ones(2, t, dtype=torch.long)
            loss, nll, stats = model.objective(starts, starts, return_stats=True)
            self.assertEqual(stats[[2, 4, 5]].tolist(), [0., 0., 0.])
            self.assertTrue(torch.isfinite(nll).all())
            model.zero_grad(set_to_none=True)
            loss.backward()
            unused = {name for name, p in model.named_parameters() if p.grad is None}
            self.assertEqual(unused, {"tn.factors.1.weight", "tn.factors.2.weight"} if t == 1 else set())
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    @torch.no_grad()
    def test_v2_single_composition_and_chunked_generation(self):
        c, _ = preset(WAVE2[0], smoke=True)
        model = MorfMoRELM(c).eval()
        ids = self.ids.repeat(33, 1)
        with (patch.object(F, "linear", wraps=F.linear) as linear,
              patch.object(F, "embedding_bag", wraps=F.embedding_bag) as bag,
              patch.object(model, "generator", wraps=model.generator) as gen):
            model.objective(ids, ids)
        bag.assert_called_once()
        self.assertEqual([tuple(call.args[3].shape) for call in gen.call_args_list], [(1024, 7), (32, 7)])
        shapes = [tuple(call.args[0].shape) for call in linear.call_args_list
                  if call.args[1].size(0) == c.vocab_size]
        self.assertEqual(shapes, [(1024, 32), (1024, 8), (32, 32), (32, 8)])

    def test_v2_depth_only_conditions_routed_path(self):
        c, _ = preset(WAVE2[0], smoke=True)
        route, pool = MoRE(c), ExpertPool(c)
        z = torch.randn(4, 32)
        self.assertEqual(route.depth_input.count_nonzero(), 0)
        with torch.no_grad():
            route.depth_input.normal_()
            route.depth_scale.uniform_()
        with patch.object(pool, "dispatch", wraps=pool.dispatch) as dispatch:
            out, _ = route(z, pool)
        routed, idx, _ = dispatch.call_args.args
        torch.testing.assert_close(routed, z + route.depth_input)
        self.assertTrue(torch.equal(idx, route.router(routed).sigmoid().topk(2).indices))
        with torch.no_grad():
            route.depth_input.zero_()
            expected = route.shared(z) + (1 + route.depth_scale) * route.routed(routed, pool)[0]
        torch.testing.assert_close(out, expected)

    def test_multishard_prefix_metadata_and_reuse(self):
        rows = np.arange(12 * 1001, dtype=np.uint16).reshape(12, 1001)
        langs = ["es", "gl", "ca", "eu"] * 3
        sources = ["web", "wiki", "FineWiki", "WEB"] * 3
        shas = []
        for i in range(3):
            dst = self.root / f"train-{i:05d}-of-00004.parquet"
            s = slice(4*i, 4*i+4)
            pq.write_table(pa.table({"tokens": pa.FixedSizeListArray.from_arrays(rows[s].ravel(), 1001),
                                     "lang": langs[s], "source": sources[s]}), dst)
            shas.append(data.digest(dst))
        cache = self.root / "cache"
        with (patch.object(data, "ROWS", 4), patch.object(data, "SHA", shas[0]),
              patch.object(data, "EXTRA_SHAS", tuple(shas[1:]))):
            data.Prefix(4, self.root, cache)
            with patch.object(data, "_tokens", wraps=data._tokens) as convert:
                prefix = data.Prefix(11, self.root, cache, need_meta=True)
                self.assertEqual(convert.call_count, 2)
            np.testing.assert_array_equal(prefix.batch(2, 11), rows[2:11])
            self.assertEqual(prefix.batch(3, 5).dtype, np.int64)
            meta = np.array([[0, 0], [2, 1], [1, 1], [3, 0]] * 3, dtype=np.uint8)
            np.testing.assert_array_equal(prefix.meta_batch(3, 9), meta[3:9])
            with self.assertRaises(IndexError):
                prefix.meta_batch(9, 12)
            del prefix
            (cache / f"{shas[1]}.meta.u8").write_bytes(bytes(8))
            prefix = data.Prefix(8, self.root, cache, need_meta=True)
            np.testing.assert_array_equal(prefix.meta_batch(0, 8), meta[:8])
            del prefix
            dst.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                data.Prefix(9, self.root, cache, need_meta=True)

    def test_global_ess_floor_determinism_and_prefix_shares(self):
        meta = np.array([[0, 0]] * 997 + [[1, 0], [2, 1], [3, 1]], dtype=np.uint8)
        w = data.compute_prefix_weights(meta)
        np.testing.assert_array_equal(w, data.compute_prefix_weights(meta))
        self.assertAlmostEqual(w.mean(), 1, places=14)
        self.assertAlmostEqual(1 / np.mean(w*w), 0.88, places=14)
        self.assertTrue((w > 0).all())
        np.testing.assert_array_equal(data.compute_prefix_weights(meta[:1]), [1.])
        raw = np.sqrt([0.4 / .997] * 997 + [200.] * 3)
        raw[-2:] *= 1.35
        np.testing.assert_allclose(data.compute_prefix_weights(meta, ess_floor=.01), raw/raw.mean(), rtol=1e-14)
        for floor in (.5, .88, .95, 1.):
            wt = data.compute_prefix_weights(meta, ess_floor=floor)
            self.assertGreaterEqual(1 / np.mean(wt**2), floor - 1e-14)

    def test_v2_production_audit_and_optimizer(self):
        for name, dims in zip(WAVE2, [(500000, 40, 8, 12, 768, 6, 32, 576, 768),
                                     (1000000, 50, 10, 10, 512, 5, 96, 448, 512),
                                     (900000, 60, 10, 12, 512, 6, 64, 576, 256)]):
            c, r = preset(name)
            self.assertEqual((r.max_rows, r.batch, r.micro, c.num_hidden_layers, c.hidden_size,
                              c.num_pools, c.moe_experts, c.moe_expert_ffn, c.moe_shared_ffn), dims)
            self.assertEqual((c.attn_block_size, c.moe_topk, c.pointer, c.morph_dim, c.mos_rank,
                              c.tn_residue_mods), (256, 2, 32, 64, 64, [65521, 65519]))
            self.assertEqual((r.warmup_steps, r.ns_iters, r.expert_ns_iters, r.weighting), (150, 5, 3, "ess"))
            self.assertEqual(c.aux_loss_weight, 0.005)
            self.assertEqual(lr_scale(149, r), 1)
            self.assertAlmostEqual(lr_scale(r.steps-1, r), .03)
            self.assertAlmostEqual(router_gamma(825, 1000, r), .002)
            self.assertEqual(router_gamma(900, 1000, r), 0)
            report = audit(c, r)
            self.assertEqual(report["block_pos"], 655360)
            for key, factor in (("attention_block", 12), ("recompute_block", 2)):
                self.assertEqual(report[key], factor * c.num_hidden_layers * c.hidden_size * 655360 * r.max_rows)
            self.assertEqual(report["breakdown"]["pointer_scores"], 6 * 2 * 32 * 1000 * report["tokens"])
            self.assertLess(report["flops_6nd_active_ex_lookup"], report["flops_6nd_active"])
            self.assertLessEqual(max(report["flops_6nd_active"], report["F_operating_total"]), PLAN_CAP)
            self.assertEqual(report["F_operating_total"], report["F_block_total"])
            self.assertEqual(executed_flops(report, r.steps, report["active_slots"]), report["F_block_total"])
            c.attn_block_size = 0
            with self.assertRaisesRegex(ValueError, "Budget exceeded"):
                audit(c, r)

    @torch.no_grad()
    def test_v2_production_hf_roundtrip_and_official_parameter_count(self):
        c, r = preset(WAVE2[0])
        model = MorfMoRELM(c).eval()
        dst = self.root / WAVE2[0]
        export_checkpoint(model, model.state_dict(), dst)
        self.assertTrue(preparar_modelo(dst, codigo_revisado=True))
        self.assertEqual(contar_parametros(dst), audit(c, r)["parametros"]["totales"])
        restored = AutoModelForCausalLM.from_pretrained(dst, trust_remote_code=True)
        self.assertEqual((model(self.ids).logits - restored(self.ids).logits).abs().max().item(), 0.)

    def test_v2_exact_resume_and_ablations(self):
        def train(path, stop, *extra):
            with redirect_stdout(io.StringIO()):
                return run(parse_args(["--smoke", "--preset", "morfmore-v2-1000", "--out", str(path),
                                       "--stop", str(stop), *extra]))

        one, two = self.root / "one", self.root / "two"
        train(one, 20)
        train(two, 7)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            train(two, 20, "--weighting", "uniform")
        summary = train(two, 20)
        states = [torch.load(p / "_resume/state.pt", map_location="cpu", weights_only=True) for p in (one, two)]
        for field in ("model", "optimizer", "rng", "ema"):
            torch.testing.assert_close(states[0][field], states[1][field], rtol=0, atol=0)
        logs = [json.loads(s) for s in (two / "log.jsonl").read_text().splitlines()]
        self.assertLess(logs[0]["batch_ess"], 1.)
        for k in ("ptr0_w", "ptr1_w", "suf_w", "mos_pi2", "mos_pi2_rare", "load_ratio",
                  "max_layer_load_ratio", "padding_factor", "flops"):
            self.assertTrue(math.isfinite(logs[-1][k]))
        for term in ("NS3", "NS5", "ESS", "bloques"):
            self.assertIn(term, summary["como_se_cuentan_los_flops"])
        ablate = self.root / "ablate"
        train(ablate, 1, "--no-mos", "--weighting", "uniform")
        log = json.loads((ablate / "log.jsonl").read_text())
        self.assertEqual((log["mos_pi2"], log["batch_ess"]), (0, 1))

    def test_wave2_parameter_groups_and_cap(self):
        for name in WAVE2:
            c, r = preset(name)
            with torch.device("meta"):
                model = MorfMoRELM(c)
            _, adam = optim.partition(model, r)
            groups = {id(p): key for key, group in adam.items() for p in group}
            for p, lr, wd in ((model.tokens.weight, r.lr_tokens, 0), (model.head.weight, r.lr_head, .02),
                              (model.tn.residues[0].weight, r.lr_memory, 0),
                              (model.layers[0].ffn.router.weight, .0008, 0),
                              (model.layers[0].ffn.depth_input, .0008, 0),
                              (model.mos_base.weight, .003, 0),
                              (model.mos_gate.bias, r.lr_head, 0),
                              (model.head_morph_proj.weight, .003, .01)):
                self.assertEqual(groups[id(p)], (lr, wd))
            # Extra unqueried rows alone can breach 6ND even when the ledger fits.
            c.tn_residue_mods[0] += 800_000
            with self.assertRaisesRegex(ValueError, "Budget exceeded"):
                audit(c, r)

    def test_evaluation_order_validation_resume_and_draft(self):
        # Synthetic lm-eval records exercise the official validator, never score a model.
        out = self.root / "eval"
        summary = dict(parcial=False, tokens=500000000, parametros_activos=100, flops=123,
                       como_se_cuentan_los_flops="test", hiperparametros={"batch": 50}, variante="fixture")
        (self.root / "resumen.json").write_text(json.dumps(summary))
        manifest = json.loads(eval_run.MANIFEST.read_text(encoding="utf-8"))
        order = []

        def fake_lm_eval(cmd, **kwargs):
            dst = Path(cmd[cmd.index("--output_path") + 1])
            order.append(dst.name)
            args = cmd[cmd.index("--model_args") + 1]
            self.assertIn("prefix_token_id=1,trust_remote_code=True", args)
            result = {"config": {"model_args": args}, "results": {}, "versions": {}, "n-samples": {}}
            for i, lang in enumerate(eval_run.PESOS):
                task = f"spanislm_bpb_{lang}"
                n = manifest["languages"][lang]["n_docs"]
                result["results"][task] = {"bits_per_byte,none": i}
                result["versions"][task] = manifest["version"].split("-")[0].removeprefix("v")
                result["n-samples"][task] = {"original": n, "effective": n}
            (dst / "results_fixture.json").write_text(json.dumps(result))

        with patch.object(eval_run.subprocess, "run", side_effect=fake_lm_eval):
            scores = eval_run.evaluate(self.root, out)
            self.assertEqual(scores, eval_run.evaluate(self.root, out))
        self.assertEqual(order, ["ck_100", "ck_010", "ck_025", "ck_050", "ck_075"])
        self.assertAlmostEqual(scores["ck_100"]["ponderado"], 1.2)
        self.assertEqual(json.loads((out / "evolucion_bpb.json").read_text()), scores)
        self.assertIn("ck_075", (out / "tabla_bpb.md").read_text())
        import subprocess
        real_run = subprocess.run
        with patch.object(eval_run.subprocess, "run", side_effect=lambda *a, **kw: real_run(*a, **kw, capture_output=True)):
            eval_run.draft(self.root, out, "fixture")
        draft = json.loads((out / "borrador/fixture/envio.json").read_text(encoding="utf-8"))
        self.assertEqual(draft["parametros"]["activos"], 100)
        bad = out / "ck_010/results_fixture.json"
        raw = json.loads(bad.read_text())
        raw["config"]["limit"] = 2
        bad.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError, "parcial"):
            eval_run.evaluate(self.root, out)


if __name__ == "__main__":
    unittest.main()
