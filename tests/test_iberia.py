# SPDX-License-Identifier: Apache-2.0
"""Iberia regression and integration checks. Synthetic data only.
HF and leaderboard checks adapted from MorfMoRE (FranciscoAndreo).
"""

import hashlib
import importlib.util
import inspect
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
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

from iberia import IberiaConfig, IberiaForCausalLM, data, eval_run, optim
from iberia.budget import (
    CUTS,
    PLAN_CAP,
    PRESETS,
    ROOT,
    TOKENIZER,
    V4_PRESETS,
    audit,
    block_pairs,
    decode_vocab,
    executed_flops,
    preset,
)
from iberia.modeling_iberia import (
    COMPACT_MODS,
    TABLE_DROP,
    CanonConv,
    CausalLangState,
    MoE,
    Spline,
    SplineKAN7,
    affinity_matrix,
    bin_counts,
    boundaries,
    causal_sdpa,
    content_positions,
    copy_calibration,
    hash_keys,
    mix_copy,
    rosa_lookup,
    spline_reference,
    suffix_branches,
    suffix_lengths,
    switch_loss,
    token_bins,
)
from iberia.train import (
    export_checkpoint,
    parse_args,
    repeat_probs,
    restore,
    run,
    save_state,
    training_step,
)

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
        self.c, self.r = preset(PRESETS[1], smoke=True)

    def test_meta_shapes_and_exact_budget(self):
        totals = (303559561, 303705705)
        active = (24841417, 24987561)
        operating = (36021828151907500, 36408027028467500, 280970259584878500, 283982610822046500)
        for i, name in enumerate(PRESETS[:4]):
            c, r = preset(name)
            with torch.device("meta"):
                model = IberiaForCausalLM(c)
            report = audit(c, r, model)
            self.assertEqual(report["parametros"], {"totales": totals[i%2], "activos": active[i%2]})
            self.assertEqual(report["linear"], (18554376, 18699752)[i%2])
            self.assertEqual(report["trainable"], (303558889, 303704265)[i%2])
            self.assertEqual(report["state_bytes"], (5715159348, 5718073012)[i%2])
            self.assertEqual(report["F_operating_total"], operating[i])
            self.assertEqual(report["flops_6nd_active"], 6*active[i%2]*r.max_rows*1000)
            self.assertLessEqual(max(operating[i], report["flops_6nd_active"]), PLAN_CAP)
            self.assertEqual(report["breakdown"]["ns_trunk"], 51160023040*r.steps)
            self.assertEqual(report["breakdown"]["ns_experts"], 247329718272*r.steps)
            self.assertEqual((report["block_pos"], report["block_pos_unpadded"]), (4816896, 4622208))
            self.assertEqual(executed_flops(report, r.steps, report["active_slots"]+1), operating[i]+761856)
            self.assertEqual(len({id(l.ffn.expert_up) for l in model.layers}), 14)
            for j, layer in enumerate(model.layers):
                self.assertEqual(layer.split, (256, 128, 128))
                self.assertEqual(layer.qkv.weight.shape, (512, 320))
                self.assertEqual(layer.out_proj.weight.shape, (320, 256))
                self.assertEqual(layer.ffn.expert_up.shape, (48, 192, 320))
                self.assertEqual(layer.ffn.expert_down.shape, (48, 320, 192))
                self.assertEqual(layer.ffn.shared_down.weight.shape, (320, 384))
                self.assertEqual(layer.ffn.router_bias.shape, (5, 48) if j>=10 and i%2 else (48,))
            self.assertEqual(model.copy_gate.weight.shape, (32, 402))
            self.assertEqual(model.rosa[3].weight.shape, (322,))
            if c.use_lang_state:
                self.assertEqual(model.lang.prior.shape, (5, 16384))
                self.assertEqual(model.lang.film.shape, (64, 64))
        c.spline_ckpt = True
        report = audit(c, replace(r, micro=1))
        self.assertEqual(report["breakdown"]["spline_checkpoint"], 3354624000000000)
        self.assertLess(report["F_operating_total"], PLAN_CAP)
        for bad in (replace(r, max_rows=2_000_000), replace(r, expert_ns_iters=30)):
            with self.assertRaisesRegex(ValueError, "Budget exceeded"):
                audit(c, bad)

    def test_v2_meta_budget_and_optimizer(self):
        operating = (36035420070267500, 36421607310987500, 280499709826962220, 283505791308726700)
        for name, expected in zip(PRESETS[4:8], operating, strict=True):
            c, r = preset(name)
            pilot = name.endswith("pilot")
            self.assertEqual((r.batch, r.micro, r.steps, r.warmup_steps),
                             (100, 25, 2500, 50) if pilot else (100, 25, 19460, 389))
            self.assertEqual([r.steps*p//100 for p in CUTS], [250, 625, 1250, 1875, 2500] if pilot
                             else [1946, 4865, 9730, 14595, 19460])
            with torch.device("meta"):
                model = IberiaForCausalLM(c)
            report = audit(c, r, model)
            active = 25039385 if c.use_lang_state else 24894009
            self.assertEqual(report["parametros"], {
                "totales": 333100185 if c.use_lang_state else 332954809, "activos": active})
            self.assertEqual(report["tokens"], 250000000 if pilot else 1946000000)
            self.assertEqual(report["flops_6nd_active"], 6*active*report["tokens"])
            self.assertEqual(report["F_operating_total"], expected)
            self.assertLessEqual(max(expected, report["flops_6nd_active"]), 292500000000000000)
            self.assertEqual(sum(m.weight.numel() for m in model.tables), 230647280)
            self.assertEqual(model.ple.weight.shape, (16, 880))
            for m in model.engram:
                self.assertEqual(m.k.weight.shape, (64, 220))
                self.assertEqual(m.v.weight.shape, (64, 220))
                self.assertEqual(m.conv.weight.shape, (4, 64))
            muon, adam = optim.partition(model, r)
            groups = {id(p): key for key, params in adam.items() for p in params}
            self.assertCountEqual([id(p) for g in (*muon.values(), *adam.values()) for p in g],
                                  map(id, model.parameters()))
            for ptr in model.pointers:
                self.assertEqual(ptr.k_conv.weight.shape, (4, 32))
                self.assertEqual(groups[id(ptr.k_conv.weight)], (r.lr_scalars, 0.))
            for layer in model.layers:
                self.assertEqual(layer.ffn.router_bias.shape, (48,))
                for conv in (layer.canon_a, layer.canon_f):
                    self.assertEqual(conv.weight.shape, (8, 320))
                    self.assertEqual(groups[id(conv.weight)], (r.lr_scalars, 0.))
            for tab in model.tables:
                self.assertEqual(groups[id(tab.weight)], (r.lr_memory, 0.))
            if c.use_lang_state:
                self.assertIsNone(model.lang.P)

    def test_paired_common_sha256(self):
        def fingerprint(name):
            torch.manual_seed(101)
            model = IberiaForCausalLM(preset(name)[0])
            digest = hashlib.sha256()
            # V2 also shares every persistent router bias. V1 deep biases
            # have different shapes in the two models.
            weights = model.state_dict().items() if "-v2-" in name else model.named_parameters()
            for key, p in weights:
                if key.startswith("lang."):
                    if key not in ("lang.state_proj.weight", "lang.pred.weight"):
                        self.assertEqual(p.count_nonzero(), 0)
                    continue
                digest.update(key.encode())
                digest.update(p.detach().numpy())
            return digest.hexdigest(), torch.get_rng_state()
        for i in (0, 4):
            base, rng = fingerprint(PRESETS[i])
            lang, after = fingerprint(PRESETS[i+1])
            self.assertEqual(base, lang)
            self.assertTrue(torch.equal(rng, after))

    def test_tokenizer_csr_and_hash_resets(self):
        model = IberiaForCausalLM(self.c)
        sizes = [len(torch.unique(v)) for v in (model.canon_map, model.prefix_map, model.suffix_map)]
        self.assertEqual(sizes, [13071, 3275, 3360])
        self.assertEqual(model.canon_map[:2].tolist(), [0, 1])
        self.assertEqual(model.flat_ids.numel(), 317388)
        self.assertEqual(model.flat_ids.unique().numel(), 28286)
        grams, flat, offsets = {}, [], [0]
        for token in decode_vocab():
            chars = (-1, *map(ord, token), -2)
            for n in (2, 3, 4):
                for gram in zip(*(chars[i:] for i in range(n))):
                    flat.append(grams.setdefault(gram, len(grams)))
            offsets.append(len(flat))
        self.assertEqual(model.flat_ids.tolist(), flat)
        self.assertEqual(model.offsets.tolist(), offsets)
        ids = torch.tensor([[16383, 16382, 16381, 16380, 1, 13, 14]])
        keys = hash_keys(ids, boundaries(ids)[0], ids, ids, ids)
        self.assertEqual(keys[3].dtype, torch.long)
        self.assertGreater(int(keys[3][0, 3]), 2**31)
        self.assertEqual(keys[3][0, 5], 131071+68917+31337+13)
        self.assertEqual(keys[0][0, 4], 40504)
        self.assertEqual(data.byte_lengths()[:2].tolist(), [0, 0])

    def test_lex_v6_hashes_and_resets(self):
        c, _ = preset("iberia-v2-base-pilot", True)
        m = IberiaForCausalLM(c)
        self.assertEqual(m.suffix4_map.unique().numel(), 7165)
        self.assertEqual(m.suffix4_map[:2].tolist(), [0, 1])
        freq = m.suffix4_map.bincount()
        incomplete = [i for i, t in enumerate(decode_vocab()) if any(0xdc80 <= ord(ch) <= 0xdcff for ch in t)]
        self.assertEqual(len(incomplete), 155)
        self.assertTrue((freq[m.suffix4_map[incomplete]] == 1).all())
        ids = torch.tensor([[16383, 16382, 16381, 16380, 16379, 1, 1, 17, 18, 19, 20, 21]])
        doc = boundaries(ids)[0]
        suf4 = m.suffix4_map[ids]
        for mods in (preset("iberia-v2-base-pilot")[0].mods, c.mods):
            keys = hash_keys(ids, doc, ids, ids, ids, suf4, mods)
            self.assertEqual(len(keys), 11)
            self.assertTrue(all(k.dtype == torch.long for k in keys))
            for t, token in enumerate(ids[0].tolist()):
                if token == 1 or t == 0:
                    history = [1]*4
                a, b, d, e = history[-4:]
                full = (((a*131071 + b)*68917 + d)*31337 + e)*40503 + token
                if t == 4:
                    self.assertGreater(full, 2**63)
                self.assertEqual(keys[8][0, t], full % mods[8])
                self.assertEqual(keys[9][0, t], 92821*b + token)
                self.assertEqual(keys[10][0, t], 65599*e + suf4[0, t])
                history.append(token)

    def test_canon8_and_contextual_pointer(self):
        doc, allowed, strict = boundaries(self.ids)
        c, _ = preset("iberia-v2-lang-pilot", True)
        model = IberiaForCausalLM(c).double()
        ptr = model.pointers[0]
        for conv, taps in ((CanonConv(8, k=8).double(), 8), (ptr.k_conv, 4)):
            x = torch.randn(*self.ids.shape, 8, dtype=torch.double, requires_grad=True)
            self.assertTrue(torch.equal(conv(x, doc), x))
            with torch.no_grad():
                conv.weight.normal_()
            y = conv(x, doc)
            for row, tokens in enumerate(self.ids.tolist()):
                start = 0
                for t, token in enumerate(tokens):
                    if token == 1:
                        start = t
                    ref = sum(x[row, t-i]*conv.weight[i] for i in range(min(t-start+1, taps)))
                    torch.testing.assert_close(y[row, t], ref, atol=1e-14, rtol=0)
            grad = torch.autograd.grad(y[:, 7].sum(), x)[0]
            self.assertEqual(grad[:, :5].count_nonzero() + grad[:, 8:].count_nonzero(), 0)
        x = torch.randn(*self.ids.shape, c.hidden_size, dtype=torch.double)
        bins = token_bins(self.ids, allowed)
        zero = torch.zeros_like(allowed, dtype=torch.double)
        prob, null = ptr(x, x, allowed, bins, zero, zero.long(), zero, doc)
        q = F.rms_norm(ptr.q(x), (c.pointer,), eps=1e-6)
        k = F.rms_norm(ptr.k_conv(ptr.k(x), doc), (c.pointer,), eps=1e-6)
        scores = q @ k.mT * (F.softplus(ptr.temperature) / math.sqrt(c.pointer))
        p = F.pad(scores.masked_fill(~allowed, -torch.inf), (0, 1)).softmax(-1)
        torch.testing.assert_close((prob, null), (bin_counts(p[..., :-1], bins), p[..., -1]))
        exact = suffix_lengths(self.ids, strict)
        p0 = bin_counts(allowed.double(), bins)
        p0 /= p0.sum(-1, keepdim=True)
        for raw, expected in ((0., .475), (-100., 0.)):
            branches = suffix_branches(exact, exact, allowed, F.pad(bins[:, 1:], (0, 1)), p0,
                                       torch.full_like(model.delta, raw), c.discount_floor)
            self.assertAlmostEqual(branches[0][-1][0, 2].item(), expected, places=14)

    @torch.no_grad()
    def test_causality_and_document_reset(self):
        for name in (*PRESETS[:2], *PRESETS[4:6]):
            model = IberiaForCausalLM(preset(name, True)[0]).double().eval()
            for p in model.parameters():
                p.add_(torch.randn_like(p)*.02)
            ref = model(self.ids).logits
            for cut in (1, 3, 7, 11, 15):
                changed = self.ids.clone()
                changed[:, cut:] = 11
                torch.testing.assert_close(model(changed).logits[:, :cut], ref[:, :cut], atol=1e-12, rtol=0)
            changed = self.ids.clone()
            changed[:, :5] = 1
            torch.testing.assert_close(model(changed).logits[:, 5:], ref[:, 5:], atol=1e-12, rtol=0)
            # Null-key saturation regression: even when pointers put ~100% mass on null key,
            # token 0 of an earlier document must not leak into a later document.
            sat = IberiaForCausalLM(preset(name, True)[0]).double().eval()
            for ptr in sat.pointers:
                ptr.null_key.fill_(1e3)
                ptr.temperature.fill_(5.0)
            ids_a = self.ids.clone()
            ids_b = self.ids.clone()
            ids_a[:, 0], ids_b[:, 0] = 7, 13
            torch.testing.assert_close(sat(ids_a).logits[:, 5:], sat(ids_b).logits[:, 5:], atol=0, rtol=0)
            self.assertTrue(torch.isfinite(model(self.ids[:, :1]).logits).all())

    def test_sdpa_block_masks_and_gradients(self):
        for glob in (True, False):
            t, bs = 1000, 128
            q, k, v = [torch.randn(1, 2, t, 8, dtype=torch.double, requires_grad=True) for _ in range(3)]
            ids = torch.full((1, t), 2)
            ids[:, 657] = 1
            allowed = boundaries(ids)[1]
            pos = torch.arange(t)
            left = (pos // bs - 1) * bs
            mask = allowed if glob else allowed & (pos >= left[:, None])
            full = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])
            with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as fn:
                block = causal_sdpa(q, k, v, allowed, bs, glob)
            self.assertEqual(fn.call_count, 8)
            pairs = sum(call.args[0].size(2)*call.args[1].size(2) for call in fn.call_args_list)
            self.assertEqual(pairs, 562752 if glob else 237120)
            self.assertEqual(block_pairs(t, bs, glob), 589824 if glob else 245760)
            upstream = torch.randn_like(full)
            got = torch.autograd.grad(block, (q, k, v), upstream)
            expected = torch.autograd.grad(full, (q, k, v), upstream)
            torch.testing.assert_close((block, *got), (full, *expected), atol=1e-12, rtol=0)

    def test_lang_decay_and_supervision(self):
        _, allowed, _ = boundaries(self.ids)
        lang = CausalLangState(self.c)
        x = torch.randn(*self.ids.shape, 32)
        ref = []
        for tau in (8, 64):
            state = denom = 0
            values = []
            for t in range(x.size(1)):
                keep = (self.ids[:, t, None] != 1) * math.exp(-1/tau)
                state, denom = keep*state + x[:, t], keep*denom + 1
                values.append(state/denom)
            ref.append(torch.stack(values, 1))
        torch.testing.assert_close(lang.accumulate(x, allowed), torch.cat(ref, -1), atol=5e-7, rtol=2e-6)
        model = IberiaForCausalLM(self.c)
        self.assertEqual(list(inspect.signature(model.forward).parameters), ["input_ids", "labels"])
        self.assertEqual(content_positions(self.ids)[1, :7].tolist(), [0, 0, 1, 2, 3, 0, 1])
        meta = torch.tensor([0, 1])
        loss, _, stats = model.objective(self.ids, self.ids, lang=meta, wiki=meta, return_stats=True)
        self.assertEqual(stats[6], (content_positions(self.ids) >= 4).sum())
        loss.backward()
        self.assertGreater(model.lang.pred.weight.grad.abs().sum(), 0)
        model.eval()
        with torch.no_grad():
            a = model.objective(self.ids, self.ids, lang=meta, wiki=meta, return_stats=True)
            b = model.objective(self.ids, self.ids, return_stats=True)
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            self.assertEqual(a[2][2:7].count_nonzero(), 0)

    def test_spline_exact_init_gradients_and_saved_tensors(self):
        x = torch.randn(4, 9, 16, requires_grad=True)
        act = Spline(16, False)
        self.assertTrue(torch.equal(act(x), x.relu().square()))
        act.coeff.data.normal_()
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda v: saved.append(v) or v, lambda v: v):
            y = act(x)
        self.assertEqual([id(t) for t in saved], [id(x), id(act.coeff)])
        ref = spline_reference(x, act.coeff)
        upstream = torch.randn_like(x)
        self.assertTrue(torch.equal(y, ref))
        got = torch.autograd.grad(y, (x, act.coeff), upstream)
        expected = torch.autograd.grad(ref, (x, act.coeff), upstream)
        for g, want in zip(got, expected):
            self.assertTrue(torch.allclose(g, want, atol=2e-6, rtol=1e-5))
        self.assertTrue(torch.autograd.gradcheck(SplineKAN7.apply, (
            torch.randn(3, 2, dtype=torch.double, requires_grad=True),
            torch.randn(9, 2, dtype=torch.double, requires_grad=True))))
        act.recompute = True
        torch.testing.assert_close(torch.autograd.grad(act(x), (x, act.coeff), upstream), expected)

    def test_controller_targets_rescue_freeze(self):
        p = affinity_matrix()
        torch.testing.assert_close(p.sum(1), torch.ones(5))
        self.assertAlmostEqual(float(p.min()), .2/48, places=7)
        self.assertAlmostEqual(float(p.max()), .2/48 + .1, places=7)
        f = MoE(self.c, 10)
        scores = torch.randn(96, 48)
        scores[:, :2] = -1e6
        a = torch.rand(96, 5).softmax(-1)
        a[:, -1] = 0
        a /= a.sum(-1, keepdim=True)
        prob = a @ p
        target = 3*a.T @ prob
        ctrl = (a, .25*(48*prob).log(), target)
        idx, load = f.select(scores, ctrl)
        self.assertEqual(int(load.sum()), 288)
        observed = a.T @ torch.zeros_like(scores).scatter_(1, idx, 1.)
        torch.testing.assert_close(f.counts, observed)
        f.router_bias[-1].fill_(.1)
        f.finish_step(.004, 1)
        desired = .004*((target-observed)/target.clamp_min(1)).clamp(-1, 1)
        desired -= desired.mean(-1, keepdim=True)
        torch.testing.assert_close(f.router_bias[:-1], desired[:-1])
        self.assertTrue((f.router_bias[-1] == .1).all())
        _, load = f.select(scores, ctrl)
        self.assertTrue((load[:2] == 1).all())
        self.assertEqual(int(f.select(scores, ctrl)[1][:2].sum()), 0)
        before = f.router_bias.clone()
        f.finish_step(0, 2)
        self.assertTrue(torch.equal(before, f.router_bias))
        f.zero_previous_step.fill_(True)
        f.eval()
        self.assertEqual(int(f.select(scores, ctrl)[1][:2].sum()), 0)
        self.assertEqual(int(f.loads.sum()), 0)


    def test_switch_gradient_and_weighted_microbatches(self):
        c, _ = preset("iberia-v2-lang-pilot", True)
        f = MoE(c, 13).double()
        scores = torch.randn(10, 16, 48, dtype=torch.double, requires_grad=True)
        w = torch.tensor([4/7]*7 + [2.]*3, dtype=torch.double)
        expected = scores.detach().clone().requires_grad_()
        ratios, losses = [], []
        counts = torch.zeros(48, dtype=torch.double)
        # Two uneven language mixes with the same number of rows.
        for x, weight in zip(scores.chunk(2), w.chunk(2)):
            flat = x.flatten(0, 1)
            idx, _ = f.select(flat, None)
            ratio = f.balance(idx, weight)
            losses.append(switch_loss(flat, weight, ratio))
            y = F.one_hot(idx, 48).sum(1).view(5, 16, 48)
            observed = (y * weight[:, None, None]).sum((0, 1))
            counts += observed
            ratios.append(observed / (weight.sum()*16*3/48))
            self.assertFalse(ratio.requires_grad)
        torch.testing.assert_close(f.counts, counts)
        torch.testing.assert_close(f.targets, torch.full_like(counts, 10.))
        loss = torch.stack(losses).mean()
        r = torch.stack(ratios).repeat_interleave(5, 0)
        ref = torch.einsum("bte,be,b->", expected.softmax(-1), r, w) / (16*w.sum())
        grad = torch.autograd.grad(loss, scores)[0]
        want = torch.autograd.grad(ref, expected)[0]
        torch.testing.assert_close(loss, ref, rtol=0, atol=1e-14)
        torch.testing.assert_close(grad, want, rtol=0, atol=1e-16)
        self.assertGreater(grad.abs().sum(), 0)
        f.finish_step(.004, 1)
        delta = .004*((10.-counts)/10.).clamp(-1, 1)
        torch.testing.assert_close(f.router_bias, delta - delta.mean())
        balanced = f.balance(torch.arange(48).view(16, 3).repeat(10, 1), w)
        neutral = switch_loss(scores.flatten(0, 1), w, balanced)
        self.assertLess(torch.autograd.grad(neutral, scores)[0].abs().max(), 1e-16)
        f.eval()
        # A saturated tanh would make the fourth expert win on bias alone.
        f.router_bias.zero_()
        f.router_bias[3] = 1.
        z = torch.zeros(1, 48)
        z[0, :4] = torch.tensor([50., 49., 48., 40.])
        self.assertEqual(f.select(z, None)[0].tolist(), [[0, 1, 2]])

    def test_weighted_router_objective_all_layers(self):
        lang, wiki = torch.tensor([0, 3]), torch.tensor([0, 1])
        for name in PRESETS[4:6]:
            c, _ = preset(name, True)
            model = IberiaForCausalLM(c)
            weights = torch.tensor([.1, 1.9])
            with self.assertRaisesRegex(ValueError, "language"):
                model.objective(self.ids, self.ids)
            with patch.object(MoE, "select", autospec=True, side_effect=MoE.select) as select:
                loss, nll, stats = model.objective(self.ids, self.ids, weights, lang, wiki, return_stats=True)
            self.assertEqual(select.call_count, 14)
            w = torch.tensor([4/7, 2.]).repeat_interleave(16)
            ref = []
            for call in select.call_args_list:
                f, scores, controller = call.args
                self.assertIsNone(controller)
                y = F.one_hot(scores.detach().topk(3).indices, 48).sum(1)
                counts = (y*w[:, None]).sum(0)
                target = w.sum()*3/48
                torch.testing.assert_close(f.loads, y.sum(0))
                torch.testing.assert_close(f.counts, counts)
                torch.testing.assert_close(f.targets, target.expand_as(counts))
                ref.append((w*(scores.detach().softmax(-1) @ (counts/target))).mean())
            router = torch.stack(ref).mean()
            torch.testing.assert_close(stats[-1], router)
            torch.testing.assert_close(loss, (nll*weights[:, None]).mean() + stats[1]*1e-4 +
                                       stats[2]*.02 + stats[3]*.01 + router*.004)
            # Only the gathered three logits receive NLL gradients in the final
            # router. Every unselected logit must get exactly its Switch gradient.
            prob = scores.detach().softmax(-1)
            ratio = counts / target
            want = .004/14 * w[:, None]/len(w) * prob * (ratio - (prob @ ratio)[:, None])
            grad = torch.autograd.grad(loss, scores)[0]
            torch.testing.assert_close(grad[y == 0], want[y == 0], rtol=1e-4, atol=1e-11)
            self.assertGreater(grad[y == 0].abs().sum(), 0)
            model.update_router_biases(.004, 1)
            model.eval()
            with torch.no_grad():
                a = model.objective(self.ids, self.ids, lang=lang, wiki=wiki, return_stats=True)
                b = model.objective(self.ids, self.ids, return_stats=True)
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            self.assertEqual(a[-1][-1], 0)
            self.assertTrue(all(layer.ffn.loads.sum() == 0 for layer in model.layers))

    def test_exact_discount_and_rosa_against_python(self):
        ids = torch.tensor([[2, 3, 5, 2, 3, 5, 2, 3, 7, 2, 3, 5, 2, 3, 5, 2, 1, 2, 4, 5, 2, 3, 5]])
        canonical = ids.masked_fill(ids == 4, 3)
        _, allowed, strict = boundaries(ids)
        exact, canon = suffix_lengths(ids, strict), suffix_lengths(canonical, strict)
        bins = token_bins(ids, allowed)
        nxt = F.pad(bins[:, 1:], (0, 1))
        p0 = bin_counts(allowed.double(), bins)
        p0 /= p0.sum(-1, keepdim=True)
        raw = torch.linspace(-1, 1, 10, dtype=torch.double, requires_grad=True)
        d = (.05+.90*raw.sigmoid()).tolist()
        branches = suffix_branches(exact, canon, allowed, nxt, p0, raw)
        lookup = rosa_lookup(exact)
        tokens, can = ids[0].tolist(), canonical[0].tolist()
        start = 0
        for t, token in enumerate(tokens):
            if token == 1:
                start = t

            def matches(seq, k, start=start, t=t):
                return [j for j in range(start+k-1, t) if seq[j+1-k:j+1] == seq[t+1-k:t+1]]

            def discounted(ends, rate, back):
                if not ends:
                    return back
                counts = Counter(tokens[j+1] for j in ends)
                return [(max(counts[i]-rate, 0) + rate*len(counts)*back[i])/len(ends) for i in range(8)]

            choices = [(k, j) for k in range(2, 7) for j in matches(tokens, k)]
            self.assertEqual(lookup[2][0, t], bool(choices))
            if choices:
                order, j = max(choices)
                self.assertEqual(lookup[0][0, t], j+1)
                self.assertAlmostEqual(lookup[1][0, t, 0].item(), order/6, places=6)
            freq = Counter(tokens[start:t+1])
            base = [freq[i]/(t+1-start) for i in range(8)]
            expected, back = [], base
            for k in range(1, 5):
                back = discounted(matches(tokens, k), d[k-1], back)
                expected.append(back)
            skip = [j for j in range(start+2, t) if tokens[j] == token and tokens[j-2] == tokens[t-2]]
            for ends, rate, back in [(matches(tokens, 6), d[5], expected[3]),
                                     (matches(tokens, 5), d[4], expected[3]), (skip, d[6], expected[0])]:
                if ends:
                    break
            expected.append(discounted(ends, rate, back))
            back = base
            for k in range(1, 4):
                back = discounted(matches(can, k), d[k+6], back)
            expected.append(back)
            for want, (prob, _, _, _) in zip(expected, branches):
                self.assertAlmostEqual(float(prob[0, t].detach().sum()), 1., places=12)
                actual = torch.zeros(8, dtype=torch.double).scatter_add_(0, ids[0], prob[0, t])
                torch.testing.assert_close(actual, torch.tensor(want, dtype=torch.double), atol=1e-14, rtol=0)
        sum(b[0].square().sum() for b in branches).backward()
        self.assertTrue(torch.isfinite(raw.grad).all())

    def test_gather_equals_full_all_branches_and_finite_backward(self):
        for name in PRESETS[:2]:
            c, _ = preset(name, True)
            c.vocab_chunk = 13
            m = IberiaForCausalLM(c).double().eval()
            y = self.ids.roll(-1, 1)
            y[:, -1] = 9000
            with torch.no_grad():
                logits = m(self.ids).logits
                self.assertTrue(torch.isfinite(logits).all())
                torch.testing.assert_close(logits.exp().sum(-1), torch.ones_like(logits[..., 0]), rtol=0, atol=1e-12)
                expected = -logits.gather(-1, y[..., None]).squeeze(-1)
            with (patch.object(m, "generator", wraps=m.generator) as gen,
                  patch.object(F, "embedding_bag", wraps=F.embedding_bag) as bag):
                loss, nll, stats = m.objective(self.ids, y, return_stats=True)
            self.assertEqual([tuple(call.args[3].shape) for call in gen.call_args_list], [(13, 11), (13, 11), (6, 11)])
            bag.assert_called_once()
            torch.testing.assert_close(expected, nll, atol=1e-12, rtol=0)
            self.assertAlmostEqual(float(stats[7]), 1/(1+math.exp(2)))
            self.assertEqual(stats[9], 2)
            self.assertAlmostEqual(float(stats[10:].sum()), 1.)
            loss.backward()
            for key, p in m.named_parameters():
                self.assertIsNotNone(p.grad, key)
                self.assertTrue(torch.isfinite(p.grad).all(), key)
            self.assertGreater(float(m.copy_gate.weight.grad[:, -82:].abs().sum()), 0)

    def test_null_return_and_frequency(self):
        model = IberiaForCausalLM(self.c).double().eval()
        ids = self.ids
        with torch.no_grad():
            for ptr in model.pointers:
                ptr.q.weight.zero_()
                ptr.frequency_bias.fill_(1)
            x, mid, ctx = model.hidden(ids, model.compose()[0])[:3]
            probs, null, _, available, _, _ = model.copy_branches(ids, x, mid, ctx)
            self.assertEqual(null[0, 0, 1], 1)
            self.assertFalse(available[0, 0, 1])
            for i in range(4):
                torch.testing.assert_close(probs[i].sum(-1) + null[..., i], torch.ones_like(null[..., i]))
                for row, tokens in enumerate(ids.tolist()):
                    start = 0
                    for t, token in enumerate(tokens):
                        if token == 1:
                            start = t
                        seen = Counter(tokens[start:t+1])
                        expected = sum(1+seen[tokens[j]] for j in range(start+int(i>0), t+1))
                        self.assertAlmostEqual(float(null[row, t, i]), 1/(1+expected), places=12)
            gen = torch.randn(*ids.shape, 16, dtype=torch.double).log_softmax(-1)
            w = torch.randn(*ids.shape, 11, dtype=torch.double).log_softmax(-1)
            result = mix_copy(gen, w, null, probs, ids, None)
            expected = (w[..., :1].exp() + (w[..., 1:5].exp()*null).sum(-1, keepdim=True))*gen.exp()
            for i, p in enumerate(probs):
                expected.scatter_add_(-1, ids[:, None, :].expand_as(p), p*w[..., i+1:i+2].exp())
            torch.testing.assert_close(result.exp(), expected, atol=1e-15, rtol=0)

    def test_hf_standalone_official_count_and_tokenizer(self):
        m = IberiaForCausalLM(self.c).eval()
        with torch.no_grad():
            m.layers[-1].ffn.router_bias.uniform_(-.01, .01)
            ref = m(self.ids).logits
        dst = self.root / "ck_010"
        export_checkpoint(m, m.state_dict(), dst)
        self.assertTrue(preparar_modelo(dst, codigo_revisado=True))
        self.assertEqual(contar_parametros(dst), audit(self.c, self.r)["parametros"]["totales"])
        self.assertEqual((dst / "tokenizer.json").read_bytes(), TOKENIZER.read_bytes())
        self.assertEqual(AutoTokenizer.from_pretrained(dst).eos_token_id, 1)
        loaded = AutoModelForCausalLM.from_pretrained(dst, trust_remote_code=True)
        with torch.no_grad():
            self.assertTrue(torch.equal(loaded(self.ids).logits, ref))
        for name in ("canon_map", "prefix_map", "suffix_map", "flat_ids", "offsets"):
            self.assertNotIn(name, loaded.state_dict())
            self.assertTrue(torch.equal(getattr(loaded, name), getattr(m, name)))
        half = self.root / "ck_bf16"
        export_checkpoint(m, m.state_dict(), half, bf16=True)
        bf16 = AutoModelForCausalLM.from_pretrained(half, trust_remote_code=True, dtype="auto")
        self.assertEqual(bf16.tokens.weight.dtype, torch.bfloat16)
        with torch.no_grad():
            result = bf16(self.ids).logits
            torch.testing.assert_close(result.exp().sum(-1), torch.ones_like(result[..., 0]), atol=2e-6, rtol=0)
        script = """
import sys, torch
from transformers import AutoModelForCausalLM
torch.set_num_threads(1)
m = AutoModelForCausalLM.from_pretrained('ck_010', trust_remote_code=True, local_files_only=True)
assert 'iberia' not in sys.modules
with torch.no_grad():
    assert torch.isfinite(m(torch.tensor([[1, 8, 3]])).logits).all()
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", script], cwd=self.root, check=True,
                       env={**os.environ, "HF_MODULES_CACHE": str(self.root / "modules")})

    def test_v2_hf_standalone_no_metadata(self):
        c, _ = preset("iberia-v2-lang-pilot")
        model = IberiaForCausalLM(c).eval()
        dst = self.root / "ck_v2"
        with torch.no_grad():
            model.lang.router.normal_(std=.1)
            for ptr in model.pointers:
                ptr.k_conv.weight.normal_()
            model.layers[-1].ffn.router_bias.uniform_(-.01, .01)
            ref = model(self.ids).logits
        export_checkpoint(model, model.state_dict(), dst)
        del model
        torch.save((self.ids, ref), self.root / "reference.pt")
        script = """
import sys, torch
from transformers import AutoModelForCausalLM
torch.set_num_threads(1)
m = AutoModelForCausalLM.from_pretrained('ck_v2', trust_remote_code=True, local_files_only=True)
assert 'iberia' not in sys.modules and not m.training
ids, ref = torch.load('reference.pt', weights_only=True)
with torch.no_grad():
    torch.testing.assert_close(m(ids).logits, ref, rtol=0, atol=0)
    assert len(m.predict(ids, ids)) == 6
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", script], cwd=self.root, check=True,
                       env={**os.environ, "HF_MODULES_CACHE": str(self.root / "modules")})

    def test_groups_inactive_expert_and_schedule(self):
        model = IberiaForCausalLM(self.c)
        opt = optim.Optimizer(model, self.r)
        groups = {id(p): (group["peak"], group["weight_decay"]) for group in opt.adam.param_groups
                  for p in group["params"]}
        all_params = [id(p) for g in opt.groups.values() for p in g] + list(groups)
        self.assertCountEqual(all_params, map(id, model.parameters()))
        for p, lr, wd in [(model.head.weight, .0016, 0), (model.tokens.weight, .008, 0),
                          (model.lang.prior, .001, 0), (model.lang.router, .0008, 0),
                          (model.mos_base.weight, .003, 0), (model.tables[0].weight, .007, 0),
                          (model.layers[0].ffn.act.coeff, .006, 0), (model.morph_y, .003, .01)]:
            self.assertEqual(groups[id(p)], (lr, wd))
        self.assertEqual(optim.split_sizes("qkv", 512, 320), (256, 128, 128))
        for name in PRESETS:
            _, r = preset(name)
            self.assertEqual(optim.lr_scale(r.warmup_steps-1, r), 1)
            self.assertEqual(optim.lr_scale(int(.6*r.steps)-1, r), 1)
            self.assertEqual(optim.lr_scale(r.steps-1, r), .005)
            self.assertAlmostEqual(optim.router_gamma(.825*r.steps, r.steps), .002)
            self.assertEqual(optim.router_gamma(.90*r.steps, r.steps), 0)
            ema = .002004106874726297 if name.endswith("1946") else .002
            if name in V4_PRESETS:
                ema = 1 - .998 ** (19500 / r.steps)
            self.assertAlmostEqual(r.ema_rate, .0154943292 if name.endswith("pilot") else ema, places=9)
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        opt.step(0)
        bank = model.layers[0].ffn.expert_up
        before = bank.detach().clone()
        bank.grad[0].zero_()
        opt.step(1)
        self.assertTrue(torch.equal(before[0], bank[0]))
        self.assertFalse(torch.equal(before[1], bank[1]))

    def test_four_shards_bytes_ess_and_validation(self):
        tokens = np.arange(16*1001).reshape(16, 1001)
        hashes = []
        cache = self.root / "cache"
        for i in range(4):
            path = self.root / f"train-{i:05d}-of-00004.parquet"
            pq.write_table(pa.table({"tokens": tokens[4*i:4*i+4].tolist(), "lang": list(data.LANGS),
                                     "source": ["web", "wiki", "web", "wiki"]}), path)
            hashes.append(data.digest(path))
        with (patch.object(data, "ROWS", 4), patch.object(data, "SHAS", tuple(hashes)),
              patch.object(data, "VALIDATION", (13, 16))):
            prefix = data.Prefix(15, self.root, cache)
            np.testing.assert_array_equal(prefix.batch(3, 15), tokens[3:15])
            expected = data.byte_lengths()[tokens[:, 1:]].sum(1)
            np.testing.assert_array_equal(prefix.bytes_batch(0, 15), expected[:15])
            self.assertEqual(prefix.meta_batch(7, 9).tolist(), [[3, 1], [0, 0]])
            del prefix
            (cache / f"{hashes[-1]}.targets.u32").write_bytes(bytes(16))
            validation = data.Prefix.validation(self.root, cache, 2)
            self.assertEqual(set(validation.shards), {3})
            np.testing.assert_array_equal(validation.bytes_batch(13, 15), expected[13:15])
            with self.assertRaises(IndexError):
                validation.batch(12, 14)
            del validation
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                data.Prefix.validation(self.root, cache)
        meta = np.array([[lang, int(i%5==0)] for _ in range(40) for lang, n in enumerate((70, 10, 10, 10))
                         for i in range(n)])
        sizes = np.array([4198, 3557, 3959, 3598])[meta[:, 0]]
        w, info = data.compute_prefix_weights(meta, sizes, return_stats=True)
        self.assertAlmostEqual(w.mean(), 1, places=14)
        self.assertAlmostEqual(1/np.mean(w*w), .88, places=14)
        self.assertGreaterEqual(info["ess"], .88)
        self.assertLess(info["contraction"], 1.)
        self.assertGreater(w[-10], w[90])
        np.testing.assert_array_equal(w, data.compute_prefix_weights(meta, sizes))

    def test_resume_exact_all_state_and_40_steps(self):
        def train(path, stop, *extra):
            with redirect_stdout(io.StringIO()):
                return run(parse_args(["--smoke", "--preset", PRESETS[1], "--stop", str(stop),
                                       "--out", str(path), *extra]))

        one, two = self.root / "one", self.root / "two"
        train(one, 6)
        train(two, 4)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            train(two, 6, "--seed", "102")
        with (two / "log.jsonl").open("ab") as stream:
            stream.write(b"interrupted")
        train(two, 6)
        states = [torch.load(p / "_resume/state.pt", weights_only=True) for p in (one, two)]
        self.assertEqual(states[0]["config"], states[1]["config"])
        for field in ("model", "optimizer", "rng", "ema", "rescue"):
            torch.testing.assert_close(states[0][field], states[1][field], rtol=0, atol=0)
        result = train(two, 40)
        self.assertTrue(result["parcial"])
        self.assertEqual(result["active_slots"], 40*2*32*14*3)
        self.assertTrue(all((two / f"ck_{cut:03d}/model.safetensors").exists() for cut in CUTS))
        logs = [json.loads(s) for s in (two / "log.jsonl").read_text().splitlines()]
        self.assertEqual([s["step"] for s in logs], list(range(1, 41)))
        self.assertGreater(logs[0]["padding_factor"], 1)
        self.assertEqual(logs[-1]["gamma"], 0)
        self.assertEqual(logs[1]["rescued"], logs[0]["dead_experts"])
        self.assertEqual(len(logs[-1]["group_targets"]), 4)
        self.assertTrue(all(math.isfinite(s["grad"]) for s in logs))
        with self.assertRaisesRegex(ValueError, "complete"):
            eval_run.evaluate(two, self.root / "eval")


    def test_v2_resume_and_telemetry(self):
        def train(path, stop):
            with redirect_stdout(io.StringIO()):
                run(parse_args(["--smoke", "--preset", "iberia-v2-lang-pilot", "--micro", "1",
                                "--stop", str(stop), "--out", str(path)]))
        one, two = self.root / "one", self.root / "two"
        train(one, 5)
        train(two, 3)
        train(two, 5)
        states = [torch.load(p / "_resume/state.pt", weights_only=True) for p in (one, two)]
        for field in ("model", "optimizer", "rng", "ema", "rescue"):
            torch.testing.assert_close(states[0][field], states[1][field], rtol=0, atol=0)
        record = json.loads((two / "log.jsonl").read_text().splitlines()[-1])
        self.assertNotIn("group_targets", record)
        self.assertGreater(record["router_aux"], 0)
        self.assertEqual(len(record["branch_weights"]), 11)
        self.assertEqual(len(record["layer_weighted_ratios"]), 14)
        self.assertEqual(record["max_target_ratio"], max(record["layer_weighted_ratios"]))

    def test_proxy_cells_mi_and_row_records(self):
        sizes = np.arange(1, 9).reshape(4, 2)
        cells = sizes.astype(float)
        summary = eval_run.aggregate(np.log(2)*sizes*cells, sizes)
        self.assertAlmostEqual(summary["BPB_proxy"], 3.9)
        self.assertAlmostEqual(summary["equal_languages"]["mean"], 4.5)
        self.assertIsNone(eval_run.aggregate(sizes, sizes*0)["BPB_proxy"])
        mi = eval_run.mutual_information(torch.stack((torch.eye(4), torch.ones(4, 4))))
        np.testing.assert_allclose(mi, [math.log(4), 0])
        self.c.max_position_embeddings = 1000
        self.c.attn_block_size = 128
        model = IberiaForCausalLM(self.c)
        dst = self.root / "ck_010"
        export_checkpoint(model, model.state_dict(), dst)
        rows = np.arange(1001).reshape(1, -1) % 70 + 2
        rows[0, 0] = 1
        path = self.root / "train-00003-of-00004.parquet"
        pq.write_table(pa.table({"tokens": rows.tolist(), "lang": ["ca"], "source": ["wiki"]}), path)
        with (patch.object(data, "ROWS", 1), patch.object(data, "VALIDATION", (3, 4)),
              patch.object(data, "SHAS", (*data.SHAS[:3], data.digest(path))),
              patch.object(torch.cuda, "is_available", return_value=False)):
            result = eval_run.proxy(dst, self.root / "proxy", self.root, self.root / "cache", max_rows=1)
        record = json.loads((self.root / "proxy/rows.jsonl").read_text())
        self.assertEqual((record["row"], record["lang"], record["wiki"]), (3, "ca", True))
        self.assertEqual(record["bytes"], int(data.byte_lengths()[rows[:, 1:]].sum()))
        self.assertAlmostEqual(result["by_language"]["ca"]["wiki"], record["nll"]/math.log(2)/record["bytes"])
        self.assertEqual(len(result["router_mi_nats"]), 14)
        self.assertEqual(result["lang_accuracy"]["128"]["n"], 1)
        self.assertIsNone(result["BPB_proxy"])

    def test_evaluation_order_validation_resume_and_draft(self):
        # Synthetic lm-eval records exercise the official validator, never score a model.
        out = self.root / "eval"
        summary = {"parcial": False, "tokens": 500000000, "parametros_activos": 100, "flops": 123,
                       "como_se_cuentan_los_flops": "test", "hiperparametros": {"batch": 50}, "variante": "fixture"}
        (self.root / "resumen.json").write_text(json.dumps(summary))
        manifest = json.loads(eval_run.MANIFEST.read_text(encoding="utf-8"))
        order = []

        def fake_lm_eval(cmd, **kwargs):
            dst = Path(cmd[cmd.index("--output_path") + 1])
            order.append(dst.name)
            args = cmd[cmd.index("--model_args") + 1]
            self.assertIn("prefix_token_id=1,trust_remote_code=True,max_length=1000", args)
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


class V4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(101)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_v3_and_flagship_legacy_presets(self):
        for name in PRESETS[8:14]:
            c, r = preset(name)
            self.assertFalse(c.use_copy_calib or c.tied_expert_pairs)
            self.assertEqual(c.clamp_router_select, "flagship" in name)
            self.assertEqual(c.lang_ramp_power, 2. if "flagship" in name else 1.)
            self.assertEqual(audit(c, r)["parametros"]["activos"], 24987305 if c.use_lang_state else 24841929)

    def test_exact_v4_geometry_and_budget(self):
        # Full ledger constants. Pilots scale every term by exactly 24%.
        expected = {
            # total, active, operating, steps, width, head, expert, shared, micro, lr
            "a": (355561065, 95418729, 287792489753955000, 5000, 640, 128, 320, 2240, 10, .0115),
            "a15": (271394537, 62861801, 282222551339092500, 7500, 512, 96, 320, 1472, 10, .0125),
            "b": (265176361, 46321705, 276214612320070000, 10000, 448, 64, 384, 768, 10, .0135),
            "b-tied": (149570857, 46321705, 268429902831430000, 10000, 448, 64, 384, 768, 10, .0135),
            "c": (140722921, 30248425, 258382535151075000, 15000, 384, 64, 224, 352, 20, .0145),
        }
        original = [name for name, (key, _) in V4_PRESETS.items() if key in expected]
        self.assertEqual(len(original), 9)
        self.assertEqual(COMPACT_MODS, (16381, 16369, 4091, 4073, 4093, 8191, 4079, 8179))
        self.assertTrue(all(all(p % divisor for divisor in range(2, math.isqrt(p)+1)) for p in COMPACT_MODS))
        for name in original:
            c, r = preset(name)
            arch = name.removeprefix("iberia-").removeprefix("500k-").replace("120", "")
            total, active, op, steps, d, head, h, shared, micro, lr = expected[arch]
            scale = 24 if "120" in name else 100
            self.assertEqual((r.steps, r.micro, r.lr_muon, r.batch, r.unique_rows),
                             (steps*scale//100, micro, lr, 100, 5000*scale))
            self.assertEqual((c.hidden_size, c.head_dim, c.moe_expert_ffn, c.moe_shared_ffn), (d, head, h, shared))
            self.assertEqual(c.global_layers, [3, 7, 10, 13])
            self.assertTrue(c.use_copy_calib and c.use_lang_state and not c.clamp_router_select)
            self.assertEqual((c.lang_ramp_power, c.lexical_mode, c.table_dim), (1., "compact_asym", 32))
            with torch.device("meta"):
                model = IberiaForCausalLM(c)
            b = audit(c, r, model)
            self.assertEqual(b["parametros"], {"totales": total, "activos": active})
            self.assertEqual(b["tokens"], r.steps * 100_000)
            self.assertEqual(b["tokens"]-1000*b["filas_repetidas"], r.unique_rows*1000)
            self.assertEqual(b["epochs"], steps/5000)
            self.assertEqual(b["flops_operating"], op*scale//100)
            self.assertEqual(b["flops_6nd_active"], 6*active*b["tokens"])
            self.assertEqual(sum(m.weight.numel() for m in model.tables), 2094592)
            self.assertEqual(b["flops_6nd_full_tables"], 6*(active+2094592-8*32)*b["tokens"])
            for key in ("flops_6nd_active", "flops_operating", "flops_6nd_full_tables"):
                self.assertLessEqual(b[key], PLAN_CAP)
            self.assertEqual(len({id(l.ffn.router) for l in model.layers}), 14)
            if name.endswith("-tied"):
                self.assertEqual(len(model.expert_banks), 7)
                self.assertEqual(sum(k.endswith("expert_up") for k in model.state_dict()), 7)
                groups, _ = optim.partition(model, r)
                self.assertEqual(len(groups["expert_up", h, d]), 7)
            else:
                self.assertIsNone(model.expert_banks)
        c, r = preset("iberia-500k-a")
        c.moe_shared_ffn += 32
        with self.assertRaisesRegex(ValueError, "full tables"):
            audit(c, r)
        with self.assertRaises(ValueError):
            audit(c, replace(r, max_rows=1_000_000, unique_rows=500_100))

    def test_wave2_meta_budget_and_partition(self):
        cases = (
            ("iberia-500k-cplus", "iberia-c120-plus", 3, 384, .0145, 156349673, 31439465,
             284505853793475000, [224]*6 + [256]*2 + [288]*6, [464]*6 + [368]*2 + [272]*6),
            ("iberia-500k-d", "iberia-d120", 4, 320, .016, 101756905, 23295337,
             285805879885060000, [192]*14, [208]*14),
        )
        for full, pilot, epochs, d, lr, total, active, op, experts, shared in cases:
            for name, unique in ((full, 500_000), (pilot, 120_000)):
                c, r = preset(parse_args(["--preset", name]).preset)
                self.assertEqual((r.batch, r.micro, r.lr_muon, r.weighting), (100, 20, lr, "multiepoch_ess"))
                self.assertEqual((r.repeat_expert_mask, r.repeat_table_mask_scale), ((0.,)*epochs, 0.))
                self.assertEqual((c.hidden_size, c.head_dim, c.attn_block_size), (d, 64, 256))
                self.assertEqual(c.global_layers, [3, 7, 10, 13])
                self.assertEqual((c.lexical_mode, c.table_dim, c.lang_ramp_power), ("compact_asym", 16, 1.))
                self.assertTrue(c.use_lang_state and c.use_copy_calib and not c.clamp_router_select)
                with torch.device("meta"):
                    model = IberiaForCausalLM(c)
                self.assertIsNone(model.expert_banks)
                self.assertEqual(sum(m.weight.numel() for m in model.tables), 1_047_296)
                muon, adam = optim.partition(model, r)
                self.assertCountEqual([id(p) for groups in (muon, adam) for ps in groups.values() for p in ps],
                                      map(id, model.parameters()))
                for layer, h, s in zip(model.layers, experts, shared, strict=True):
                    f = layer.ffn
                    self.assertEqual(f.expert_up.shape, (48, h, d))
                    self.assertEqual(f.expert_down.shape, (48, d, h))
                    self.assertEqual(f.shared_up.weight.shape, (s, d))
                    self.assertEqual(f.shared_down.weight.shape, (d, s))
                    self.assertEqual((f.act.coeff.shape, f.shared_act.coeff.shape), ((9, h), (9, s)))
                b = audit(c, r, model)
                self.assertEqual(b["parametros"], {"totales": total, "activos": active})
                self.assertEqual(total, sum(p.numel() for p in model.parameters()))
                self.assertEqual(active, total - 45*2*d*sum(experts) - (1_047_296 - 8*16))
                self.assertEqual((b["unique_rows"], b["total_rows"], b["steps"], b["filas_repetidas"]),
                                 (unique, unique*epochs, unique*epochs//100, unique*(epochs-1)))
                self.assertEqual(b["tokens"] - 1000*b["filas_repetidas"], unique*1000)
                self.assertEqual(b["flops_6nd_active"], 6*active*b["tokens"])
                self.assertEqual(b["flops_6nd_full_tables"], 6*(active+1_047_296-8*16)*b["tokens"])
                self.assertEqual(b["flops_operating"], op*unique//500_000)
                self.assertEqual(b["breakdown"]["routed"], 6*3*2*d*sum(experts)*b["tokens"])
                self.assertEqual(b["scalar_per_token"]["splines"], 128*(3*sum(experts)+sum(shared)))
                ns3 = sum(2*48*3*2*h*h*(2*d+h) for h in experts)
                self.assertEqual(b["breakdown"]["ns_experts"], ns3*r.steps)
                self.assertEqual(b["cap"], 292_500_000_000_000_000)
                for metric in ("flops_6nd_active", "flops_operating", "flops_6nd_full_tables"):
                    self.assertLessEqual(b[metric], b["cap"]*unique//500_000)

    def test_wave2_width_validation_and_tying(self):
        self.assertEqual(IberiaConfig().table_dim, 96)
        self.assertEqual(IberiaConfig(lexical_mode="compact_asym").table_dim, 32)
        for key in ("moe_expert_ffns", "moe_shared_ffns"):
            for invalid in ([16]*13, [16]*14 + [32], [16]*13 + [0]):
                with self.assertRaisesRegex(ValueError, key):
                    IberiaConfig(**{key: invalid})
            base, r = preset("iberia-c120")
            c = IberiaConfig.from_dict({**base.to_dict(), key: [128, 160]*7})
            with torch.device("meta"):
                model = IberiaForCausalLM(c)
            self.assertEqual(audit(c, r, model)["parametros"]["totales"], sum(p.numel() for p in model.parameters()))
            f = model.layers[1].ffn
            self.assertEqual(f.expert_up.size(1), 160 if key == "moe_expert_ffns" else base.moe_expert_ffn)
            self.assertEqual(f.shared_up.out_features, 160 if key == "moe_shared_ffns" else base.moe_shared_ffn)
        with self.assertRaisesRegex(ValueError, "Tied expert pairs"):
            IberiaConfig(tied_expert_pairs=True, moe_expert_ffns=[224] + [256]*13)
        c, r = preset("iberia-500k-cplus")
        tied = IberiaConfig.from_dict(c.to_dict(), tied_expert_pairs=True)
        with torch.device("meta"):
            model = IberiaForCausalLM(tied)
        self.assertEqual([bank.expert_up.size(1) for bank in model.expert_banks], c.moe_expert_ffns[::2])
        self.assertEqual(audit(tied, r, model)["parametros"]["activos"], audit(c, r)["parametros"]["activos"])

    @torch.no_grad()
    def test_wave2_standalone_roundtrip(self):
        ids = torch.randint(2, 32, (2, 24))
        ids[:, 8] = 1
        for name in ("iberia-500k-cplus", "iberia-500k-d"):
            c, r = preset(name)
            model = IberiaForCausalLM(c).eval()
            model.layers[3].ffn.router_bias.uniform_(-.1, .1)
            ref = model(ids).logits
            dst = self.root / name
            model.save_pretrained(dst, safe_serialization=True)
            del model
            self.assertEqual(contar_parametros(dst), audit(c, r)["checkpoint_numel"])
            loaded = AutoModelForCausalLM.from_pretrained(dst, trust_remote_code=True, local_files_only=True)
            self.assertEqual(loaded.config.table_dim, 16)
            self.assertEqual(loaded.config.moe_expert_ffns, c.moe_expert_ffns)
            self.assertEqual(loaded.config.moe_shared_ffns, c.moe_shared_ffns)
            torch.testing.assert_close(loaded(ids).logits, ref, rtol=0, atol=0)
            del loaded

    def test_shard0_wrap_and_disjoint_proxy(self):
        ids = np.arange(500_000)[:, None]
        meta = np.column_stack((ids[:, 0] % 4, ids[:, 0] % 2))
        with patch.object(data, "mmap_shard", return_value=(ids, meta, ids[:, 0])) as read:
            seq = data.Prefix(1_500_000, None, None, unique_rows=500_000)
            read.assert_called_once_with(None, None, 0)
            self.assertEqual(seq.filas_repetidas, 1_000_000)
            self.assertEqual(seq.position(499_999), (499_999, 0))
            self.assertEqual(seq.position(500_000), (0, 1))
            self.assertEqual(seq.position(1_000_004), (4, 2))
            for fn in (seq.batch, seq.meta_batch, seq.bytes_batch):
                whole = fn(499_998, 1_000_003)
                resumed = np.concatenate((fn(499_998, 500_000), fn(500_000, 1_000_003)))
                np.testing.assert_array_equal(whole, resumed)
            self.assertEqual(seq.batch(499_999, 500_002).ravel().tolist(), [499999, 0, 1])
            for kwargs in ({"val_split": "shard0"}, {"val_start": 460_000, "max_rows": 40_000}):
                val = data.Prefix.validation(None, None, train_rows=240_000, **kwargs)
                self.assertEqual((val.start, val.rows, set(val.shards)), (460000, 500000, {0}))
            for kwargs in ({"val_start": 459_999}, {"val_start": 460_001, "max_rows": 40_000},
                           {"val_split": "shard0", "train_rows": 500_000}):
                with self.assertRaises(ValueError):
                    data.Prefix.validation(None, None, **kwargs)
            self.assertTrue(all(call.args[-1] == 0 for call in read.call_args_list))
            legacy = data.Prefix.validation(None, None, val_split="legacy")
            self.assertEqual((legacy.start, legacy.rows, set(legacy.shards)), (1960000, 2000000, {3}))

    def test_pilot_proxy_cli(self):
        c, _ = preset("iberia-b120", True)
        c.max_position_embeddings, c.attn_block_size, c.training_rows = 1000, 128, 240_000
        model = IberiaForCausalLM(c).eval()
        row = np.arange(1001) % 70 + 2
        shard = (np.broadcast_to(row, (500_000, 1001)), np.zeros((500_000, 2), dtype="u1"),
                 np.full(500_000, 4000, dtype="u4"))
        with (patch.object(data, "mmap_shard", return_value=shard) as read,
              patch.object(eval_run.AutoModelForCausalLM, "from_pretrained", return_value=model),
              patch.object(torch.cuda, "is_available", return_value=False), redirect_stdout(io.StringIO())):
            for flags in ([], ["--val-split", "shard0"], ["--val-start", "460000"]):
                argv = ["eval_run", "--mode", "proxy", "--checkpoint", "pilot", "--out", str(self.root),
                        "--val-rows", "1", *flags]
                with patch.object(sys, "argv", argv):
                    eval_run.main()
                summary = json.loads((self.root / "proxy.json").read_text())
                self.assertEqual((summary["start"], summary["end"]), (460_000, 460_001))
            self.assertTrue(all(call.args[-1] == 0 for call in read.call_args_list))

    def test_weight_schedule_and_damping(self):
        lang = np.repeat(np.arange(4), [70, 10, 10, 10])
        meta = np.tile(np.column_stack((lang, np.arange(100) % 5 == 0)), (40, 1))
        sizes = np.array([4198, 3557, 3959, 3598])[meta[:, 0]]
        w, info = data.compute_prefix_weights(meta, sizes, weighting="multiepoch_ess",
                                               unique_rows=2000, return_stats=True)
        self.assertGreaterEqual(info["ess"], .88)
        self.assertAlmostEqual(w.mean(), 1.)
        w = w.reshape(40, -1)
        np.testing.assert_allclose(w[0], 1.)
        np.testing.assert_allclose(w[8]-1, .50*(w[16]-1), atol=1e-14)
        np.testing.assert_allclose(w[20]-1, .80*(w[19]-1), atol=1e-14)

    def test_branch_wrap_fresh_and_resume(self):
        def train(folder, stop, *flags):
            with redirect_stdout(io.StringIO()):
                return run(parse_args(["--smoke", "--preset", "iberia-b120", "--stop", str(stop),
                                       "--out", str(self.root / folder), *flags]))

        def state(folder):
            return torch.load(self.root / folder / "_resume/state.pt", weights_only=True)

        def logs(folder):
            return [json.loads(s) for s in (self.root / folder / "log.jsonl").read_text().splitlines()]

        summary = train("main", 43, "--save-extra-steps", "39,40")
        self.assertEqual(summary["filas_repetidas"], 6)
        self.assertEqual(summary["padding_factor"], 1.)
        self.assertEqual(summary["actual_bmm_slots"], summary["active_slots"])
        checkpoint = self.root / "main/_extra/step_000040.pt"
        self.assertTrue((self.root / "main/ck_050/model.safetensors").exists())
        self.assertTrue(checkpoint.exists())
        branch = ("--branch-from", str(checkpoint))
        train("repeat", 41, *branch)
        train("repeat", 43, *branch)
        train("before", 43, "--branch-from", str(checkpoint.with_name("step_000039.pt")))
        self.assertEqual([x["phys_row"] for x in logs("repeat")], [0, 2, 4])
        self.assertEqual([x["epoch_idx"] for x in logs("repeat")], [1, 1, 1])
        main = state("main")
        for folder in ("before", "repeat"):
            resumed = state(folder)
            for field in ("model", "optimizer", "rng", "ema", "rescue"):
                torch.testing.assert_close(main[field], resumed[field], atol=0, rtol=0)
            self.assertEqual(resumed["progress"]["cursor"], 86)
        fresh = train("fresh", 42, *branch, "--fresh-continuation")
        self.assertEqual((fresh["unique_rows"], fresh["filas_repetidas"]), (160, 0))
        self.assertEqual([x["phys_row"] for x in logs("fresh")], [80, 82])
        self.assertEqual([x["epoch_idx"] for x in logs("fresh")], [0, 0])
        result = train("ablate", 41, *branch, "--no-copy-calib", "--no-lang", "--repeat-expert-mask", "0,.2",
                       "--repeat-table-mask-scale", "2")
        for key in ("flops_6nd_active", "flops_6nd_full_tables", "flops_operating"):
            self.assertEqual(result[key], summary["presupuesto"][key]//2 + result["presupuesto"][key]//80)
        ablated = state("ablate")
        self.assertFalse(any(k.startswith("lang.") for k in ablated["model"]))
        self.assertEqual(ablated["ema"]["copy_gate.weight"].shape[1], 32+82)
        self.assertEqual(ablated["config"]["recipe"]["repeat_expert_mask"], (0., .2))
        with self.assertRaisesRegex(ValueError, "boundary"):
            train("bad", 41, "--branch-from", str(checkpoint.with_name("step_000039.pt")), "--fresh-continuation")

    def test_calibration_exact_observations_reset_and_gradient(self):
        model = IberiaForCausalLM(preset("iberia-b120", True)[0]).train()
        self.assertEqual(model.copy_gate.weight[:, -20:].count_nonzero(), 0)
        ids = torch.tensor([[4, 4, 4, 4, 4, 4, 1, 4, 4, 2, 1, 1, 2, 2, 3, 4]])
        x, mid, ctx = model.hidden(ids, model.compose()[0])[:3]
        probs, null, candidates, available, _, _ = model.copy_branches(ids, x, mid, ctx)
        bins = token_bins(ids, ctx[0])
        rate, support = copy_calibration(ids, bins, probs, null, candidates, available)
        self.assertFalse(rate.requires_grad or support.requires_grad)
        starts = [0, 6, 7, 10, 11, 12]
        self.assertTrue(torch.all(rate[:, starts] == 1/3))
        self.assertEqual(support[:, starts].count_nonzero(), 0)
        self.assertTrue((support[:, :6].diff(dim=1) >= 0).all())
        self.assertTrue((rate[:, :6].diff(dim=1) >= 0).all())
        self.assertTrue((rate[0, 5, :5] > 1/3).all())
        # A miss reduces posterior reliability, but increases support.
        self.assertLess(rate[0, 9, 0], rate[0, 8, 0])
        self.assertGreater(support[0, 9, 0], support[0, 8, 0])
        for j in range(10):
            opp = hit = 0.
            for t, token in enumerate(ids[0].tolist()):
                if t in starts:
                    opp = hit = 0.
                elif j < 4:
                    opp += 1 - null[0, t-1, j].item()
                    hit += probs[j][0, t-1, :t][ids[0, :t] == token].sum().item()
                elif available[0, t-1, j]:
                    opp += 1
                    hit += int(candidates[0, t-1, j] == token)
                self.assertAlmostEqual(rate[0, t, j].item(), (1+hit)/(3+opp), places=6)
                self.assertAlmostEqual(support[0, t, j].item(), .25*math.log1p(opp), places=6)
        loss, _ = model.objective(ids, ids.roll(-1, 1))
        loss.backward()
        grad = model.copy_gate.weight.grad[:, -20:]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue((grad.norm(dim=0) > 0).all())

    def test_shared_lexical_and_routed_masks(self):
        c, r = preset("iberia-c120", True)
        model = IberiaForCausalLM(c).train()
        ids = torch.randint(2, 256, (4, 32))
        embeddings = model.compose()[0]
        zero, active = repeat_probs(r, 0, "cpu"), repeat_probs(r, 1, "cpu")
        self.assertEqual(zero[0], 0.)
        self.assertEqual(zero[1].count_nonzero(), 0)
        self.assertAlmostEqual(active[0].item(), .05)
        torch.testing.assert_close(active[1], torch.tensor(TABLE_DROP))
        self.assertAlmostEqual(repeat_probs(r, 2, "cpu")[0].item(), .08)
        self.assertLessEqual(repeat_probs(replace(r, repeat_table_mask_scale=30.), 1, "cpu")[1].max(), .40)
        memories = []
        model.ple.register_forward_pre_hook(lambda module, args: memories.append(args[0].detach()))
        for layer in model.engram:
            layer.register_forward_pre_hook(lambda module, args: memories.append(args[1].detach()))

        def capture(masks):
            memories.clear()
            hidden = model.hidden(ids, embeddings, None, *masks)[0]
            full = memories[0].view(*ids.shape, 8, 4, 8)
            self.assertEqual(len(memories), 5)
            for i, depth in enumerate(memories[1:]):
                self.assertTrue(torch.equal(depth, full[..., i, :].flatten(-2)))
            return hidden, full

        ref, memory = capture((None, None))
        uniform, intact = capture(zero)
        self.assertTrue(torch.equal(ref, uniform) and torch.equal(memory, intact))
        changed, masked = capture(active)
        self.assertFalse(torch.equal(ref, changed))
        absent = (masked == 0).all(-1)
        self.assertTrue(absent.any() and (~absent).any())
        self.assertTrue(torch.equal(absent, absent[..., :1].expand_as(absent)))
        # Expert masking in isolation leaves the lexical memory untouched.
        altered, intact = capture((torch.tensor(.5), zero[1]))
        self.assertTrue(torch.equal(memory, intact))
        self.assertFalse(torch.equal(altered, ref))
        loads, pad, *_ = model.update_router_biases(0, 1)
        self.assertEqual(pad, 0)
        self.assertTrue((loads.sum(-1) == 4*ids.numel()*3).all())
        model.eval()
        self.assertTrue(torch.equal(capture(zero)[0], capture(active)[0]))

    def test_gathered_nll_cpu_cuda(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            c, _ = preset("iberia-b120-tied", True)
            model = IberiaForCausalLM(c).to(device).train()
            ids = torch.randint(2, 12, (2, 32), device=device)
            ids[:, 13] = 1
            y = ids.roll(-1, 1)
            with torch.no_grad():
                model.copy_gate.weight[:, -20:].normal_(std=.2)
                full = model(ids).logits.log_softmax(-1)
                ref = -full.gather(-1, y[..., None]).squeeze(-1)
            loss, nll = model.objective(ids, y)
            self.assertLess((ref-nll).abs().max(), 1e-5)
            loss.backward()
            self.assertTrue(torch.isfinite(model.expert_banks[0].expert_up.grad).all())
            self.assertGreater(model.copy_gate.weight.grad[:, -20:].norm(), 0.)

    @torch.no_grad()
    def test_standalone_v4_safetensors(self):
        from lm_eval.models.utils import resolve_max_length

        ids = torch.randint(2, 32, (2, 24))
        ids[:, 8] = 1
        for name in ("iberia-500k-b", "iberia-500k-b-tied"):
            c, r = preset(name)
            m = IberiaForCausalLM(c).eval()
            m.copy_gate.weight[:, -20:].normal_(std=.1)
            m.layers[3].ffn.router_bias.uniform_(-.1, .1)
            ref = m(ids).logits
            dst = self.root / name
            m.save_pretrained(dst, safe_serialization=True)
            del m
            self.assertEqual(contar_parametros(dst), audit(c, r)["parametros"]["totales"])
            loaded = AutoModelForCausalLM.from_pretrained(dst, trust_remote_code=True, local_files_only=True)
            self.assertEqual(resolve_max_length(loaded.config), 1000)
            self.assertEqual(list(inspect.signature(loaded.forward).parameters), ["input_ids", "labels"])
            torch.testing.assert_close(loaded(ids).logits, ref, rtol=0, atol=0)
            del loaded

    @torch.no_grad()
    def test_pr149_full_context_isolation(self):
        self.check_isolation(("iberia-500k-b", "iberia-500k-b-tied"))

    @torch.no_grad()
    def check_isolation(self, names):
        from lm_eval.models.utils import resolve_max_length

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ids = torch.randint(2, 177, (2, 1000), device=device)
        ids[:, 499] = 1
        for name in names:
            model = IberiaForCausalLM(preset(name)[0]).to(device).eval()
            self.assertEqual(resolve_max_length(model.config), 1000)
            # Exercise trained, nonzero conditioning and calibration paths.
            model.copy_gate.weight[:, -20:].normal_(std=.2)
            for p in (model.lang.router, model.lang.prior, model.lang.copy_gate, model.lang.film):
                p.normal_(std=.02)
            ref = model(ids).logits
            future, neighbor, previous = (ids.clone() for _ in range(3))
            future[:, 500:] = 35
            neighbor[1] = 7
            previous[:, :499] = (ids[:, :499]+1) % 177 + 2
            self.assertTrue((previous[:, [0, 498]] != ids[:, [0, 498]]).all())
            for x, sl in ((future, np.s_[:, :500]), (neighbor, np.s_[0]), (previous, np.s_[:, 499:])):
                torch.testing.assert_close(model(x).logits[sl], ref[sl], atol=0, rtol=0)
            y = ids.roll(-1, 1)
            full = -ref.log_softmax(-1).gather(-1, y[..., None]).squeeze(-1)
            self.assertLess((model.objective(ids, y)[1]-full).abs().max(), 1e-5)
            # Force every null key to win at the first new content token.
            final, mid, ctx = model.hidden(ids, model.compose()[0])[:3]
            for i, ptr in enumerate(model.pointers):
                ptr.null_key.copy_(ptr.q((mid if i == 2 else final)[0, 500]).sign()*1000)
                ptr.temperature.fill_(5.)
            self.assertTrue((model.copy_branches(ids, final, mid, ctx)[1][0, 500] == 1.).all())
            torch.testing.assert_close(model(previous).logits[:, 499:], model(ids).logits[:, 499:], atol=0, rtol=0)
            del model

    def test_wave2_full_context_isolation(self):
        self.check_isolation(("iberia-500k-cplus", "iberia-500k-d"))

    @torch.no_grad()
    def test_wave2_saturated_null_truncated_prefix(self):
        ids = torch.randint(2, 177, (1, 32))
        ids[:, 0] = 1
        for name in ("iberia-500k-cplus", "iberia-500k-d"):
            model = IberiaForCausalLM(preset(name)[0]).double().eval()
            for ptr in model.pointers:
                ptr.distance_bias.fill_(-1e4)
            torch.testing.assert_close(model(ids[:, :8]).logits, model(ids).logits[:, :8],
                                       atol=1e-12, rtol=0)
            del model

    def test_wave2_compiled_optimizer_step(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rows = torch.randint(2, 256, (1, 1001), device=device)
        rows[:, 499] = 1
        labels = torch.tensor([[2, 1]], device=device)
        weights = torch.ones(1, device=device)
        for name in ("iberia-c120-plus", "iberia-d120"):
            c, r = preset(name)
            r = replace(r, batch=1, micro=1, max_rows=r.steps)
            model = IberiaForCausalLM(c).to(device).train()
            objective = torch.compile(model.objective, backend="aot_eager", fullgraph=True, dynamic=False)
            opt = optim.Optimizer(model, r)
            master = list(model.state_dict().values())
            ema = {k: v.clone() for k, v in model.state_dict().items()}
            before = model.layers[-1].ffn.shared_down.weight.detach().clone()
            active, slots, stats = training_step(model, objective, opt, ema, master, rows, labels, weights, r, 0)
            self.assertEqual((active, slots), (42000, 42000))
            self.assertTrue(math.isfinite(stats["loss"]) and math.isfinite(stats["grad"]))
            self.assertFalse(torch.equal(before, model.layers[-1].ffn.shared_down.weight))
            self.assertTrue(all(buf.count_nonzero() > 0 for buf in opt.buffers))
            del model, objective, opt, master, ema

    def test_fullgraph_transition_one_compilation(self):
        from torch._dynamo.testing import CompileCounterWithBackend

        device = "cuda" if torch.cuda.is_available() else "cpu"
        c, r = preset("iberia-b120-tied", True)
        model = IberiaForCausalLM(c).to(device).train()
        counter = CompileCounterWithBackend("aot_eager")
        objective = torch.compile(model.objective, backend=counter, fullgraph=True, dynamic=False)
        rows = torch.randint(2, 32, (2, 33), device=device)
        rows[:, 11] = 1
        for epoch in (0, 1):
            expert, tables = repeat_probs(r, epoch, device)
            with torch.autocast("cuda", torch.bfloat16, enabled=device == "cuda"):
                loss, _ = objective(rows[:, :-1], rows[:, 1:], expert_drop_prob=expert, table_drop_probs=tables)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            model.zero_grad(set_to_none=True)
            loads, padding, *_ = model.update_router_biases(.004, epoch+1)
            self.assertEqual((loads.sum().item(), padding.item()), (2*32*14*3, 0))
            self.assertEqual(counter.frame_count, 1)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CUDA(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.c, self.r = preset("iberia-lang-pilot")

    def test_v4_cuda_repeat_rng_resume(self):
        from iberia import modeling_iberia

        c, r = preset("iberia-b120-tied", True)
        model = IberiaForCausalLM(c).cuda().train()
        opt = optim.Optimizer(model, r)
        master = list(model.state_dict().values())
        ema = {k: v.clone() for k, v in model.state_dict().items()}
        rows = torch.randint(2, 128, (2, 33), device="cuda")
        rows[:, 11] = 1
        meta = torch.tensor([[2, 1], [1, 0]], device="cuda")
        weights = torch.ones(2, device="cuda")
        masks = []
        original = modeling_iberia.keep_mask

        def capture(shape, drop):
            mask = original(shape, drop)
            masks.append(mask.clone())
            return mask

        def step(i):
            active, slots, stats = training_step(model, model.objective, opt, ema, master,
                                                  rows, meta, weights, r, i)
            self.assertEqual((active, slots), (2*32*14*3, 2*32*14*3))
            return stats["loss"]

        with tempfile.TemporaryDirectory() as tmp, patch.object(modeling_iberia, "keep_mask", capture):
            step(39)
            self.assertEqual(len(masks), 15)
            self.assertTrue(all((mask == 1).all() for mask in masks))
            path = Path(tmp) / "state.pt"
            save_state(path, {}, {"step": 40}, model, ema, opt)
            first = step(40)
            torch.rand(100, device="cuda")
            restore(path, {}, model, ema, opt)
            second = step(40)
            self.assertAlmostEqual(first, second, places=5)
            self.assertEqual(len(masks), 45)
            self.assertTrue((masks[15] == 0).any())
            self.assertTrue(all((mask == 0).any() for mask in masks[16:30]))
            torch.testing.assert_close(masks[15:30], masks[30:], rtol=0, atol=0)

    def test_v2_compiled_objective(self):
        c, _ = preset("iberia-v2-lang-pilot")
        model = IberiaForCausalLM(c).cuda().train()
        backend = "inductor" if importlib.util.find_spec("triton") else "aot_eager"
        objective = torch.compile(model.objective, dynamic=False, fullgraph=True, backend=backend)
        rows = torch.randint(2, c.vocab_size, (2, 65), device="cuda")
        rows[:, 17] = 1
        lang = torch.tensor([0, 3], device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            loss, _, stats = objective(rows[:, :-1], rows[:, 1:], torch.ones_like(lang).float(),
                                       lang, lang.ne(0), 0., True)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(stats[-1], 0)
        for layer in model.layers:
            self.assertEqual(layer.ffn.loads.sum(), 2*64*3)
            self.assertAlmostEqual(layer.ffn.targets[0].item(), (4/7+2)*64*3/48, places=5)
        for p in (model.lang.router, model.layers[-1].ffn.router.weight, model.pointers[3].k_conv.weight,
                  model.layers[0].canon_a.weight, model.tables[10].weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.norm(), 0)

    def test_compiled_spline_and_grouped_empty_expert(self):
        backend = "inductor" if importlib.util.find_spec("triton") else "aot_eager"
        x = torch.randn(3000, 192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        coeff = torch.randn(9, 192, device="cuda", requires_grad=True)
        fn = torch.compile(SplineKAN7.apply, dynamic=False, fullgraph=True, backend=backend)
        y = fn(x, coeff)
        ref = spline_reference(x, coeff)
        g = torch.randn_like(y)
        got = torch.autograd.grad(y, (x, coeff), g)
        expected = torch.autograd.grad(ref, (x, coeff), g)
        torch.testing.assert_close(y, ref, rtol=.01, atol=.001)
        torch.testing.assert_close(got[0], expected[0], rtol=.01, atol=.001)
        torch.testing.assert_close(got[1], expected[1], rtol=2e-4, atol=1e-4)
        f = MoE(self.c, 0).cuda()
        torch.nn.init.normal_(f.expert_up, std=.02)
        torch.nn.init.normal_(f.expert_down, std=.005)
        x = torch.randn(1000, 320, device="cuda", requires_grad=True)
        idx = torch.rand(1000, 47, device="cuda").topk(3, -1).indices + 1
        load = torch.bincount(idx.flatten(), minlength=48)
        dispatch = torch.compile(f.dispatch, dynamic=False, fullgraph=True, backend=backend)
        with torch.autocast("cuda", torch.bfloat16):
            out, pad = dispatch(x, idx, load)
        self.assertEqual((pad, out.dtype, out.shape), (0, torch.bfloat16, (3000, 320)))
        out.float().square().sum().backward()
        for p in (x, f.expert_up, f.expert_down, f.act.coeff):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.norm()), 0)
        self.assertEqual(f.expert_up.grad[0].count_nonzero(), 0)
        self.assertEqual(f.expert_down.grad[0].count_nonzero(), 0)

    def test_profile_40_optimizer_steps(self):
        # One synthetic row per update keeps this a regression test, not a pilot.
        # Full context, independent banks, FP32 master/EMA and real optimizer state.
        r = replace(self.r, batch=1, micro=1, max_rows=self.r.steps)
        model = IberiaForCausalLM(self.c).cuda().train()
        opt = optim.Optimizer(model, r)
        master = list(model.state_dict().values())
        ema = {k: v.clone() for k, v in model.state_dict().items()}
        meta = torch.tensor([[2, 1]], device="cuda")
        weight = torch.ones(1, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        for i in range(40):
            rows = torch.randint(2, 16384, (1, 1001), device="cuda")
            rows[:, ::401] = 1
            active, slots, stats = training_step(model, model.objective, opt, ema, master, rows, meta, weight, r, i)
            self.assertEqual((active, slots), (42000, 42000))
            self.assertTrue(math.isfinite(stats["grad"]))
            self.assertGreater(stats["aux_loss"], 0)
        elapsed = time.monotonic() - start
        peak = torch.cuda.max_memory_allocated()
        report = audit(self.c, self.r)
        self.assertGreater(peak, report["state_bytes"])
        self.assertGreater(report["breakdown"]["recompute_qk"], 0)
        self.assertEqual(report["breakdown"]["spline_checkpoint"], 0)
        self.assertGreater(elapsed, 0)

    def test_saturated_null_truncated_prefix_invariance(self):
        c, _ = preset("iberia-500k-b", True)
        m = IberiaForCausalLM(c).double().eval()
        with torch.no_grad():
            for ptr in m.pointers:
                ptr.distance_bias.fill_(-1e4)
        ids = torch.randint(2, c.vocab_size, (1, 32), generator=torch.Generator().manual_seed(7))
        ids[:, 0] = 1
        with torch.no_grad():
            short = m(ids[:, :8]).logits
            full = m(ids).logits[:, :8]
        torch.testing.assert_close(short, full, atol=1e-12, rtol=0)
        from iberia.train import parse_args
        with self.assertRaises(SystemExit):
            parse_args(["--preset", "iberia-b120", "--repeat-expert-mask", "0,0.999999999"])


if __name__ == "__main__":
    unittest.main()
