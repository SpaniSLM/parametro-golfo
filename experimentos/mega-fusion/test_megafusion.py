"""Small CPU checks for the one NS5 architecture. No GPU or network required."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe
from flops_audit_megafusion import (
    ACTIVE_HEAD,
    CAP,
    CONFIDENCE_PARAMETERS,
    GATE_PARAMETERS,
    NEURAL_PARAMETERS,
    ledger,
)
from modeling_megafusion import (
    MegaFusionConfig,
    MegaFusionForCausalLM,
    MemoryConfidence,
    _eval_experts,
    apply_spline_kan7,
    corrected_mass,
    lexical_probs,
    phrase_keys,
    phrase_matches,
    prefix_weights,
    quote_weights,
)
from ngram_memory import _count_pairs, _load_table_buffers, build_ngram_tables
from train_megafusion import (
    apply_saved_head,
    calibration_row,
    check_causality,
    confidence_loss,
    configure_runtime,
    export_checkpoint,
    extract_rows,
    fit_head,
    interpolate_final,
    model_config,
    recipe_id,
)


def _tiny_cfg(**overrides) -> MegaFusionConfig:
    base = {
        "vocab_size": 256,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "attn_dim": 64,
        "head_dim": 16,
        "num_kv_heads": 2,
        "moe_experts": 4,
        "moe_topk": 2,
        "moe_expert_dim": 32,
        "moe_shared_dim": 48,
        "value_embeds": 1,
        "readout_layers": (1,),
        "backout_layer": 2,
        "lex_tables": 10,
        "lex_buckets": 64,
        "lex_dim": 8,
        "lex_ple_rank": 8,
        "engram_layers": (1, 2),
        "engram_post": True,
        "engram_tables": 2,
        "engram_buckets": 64,
        "engram_dim": 8,
        "morph_dim": 8,
        "morph_vocab_size": 32,
        "morph_nnz": 256,
        "mos_rank": 8,
        "delta_dim": 16,
        "delta_heads": 2,
        "pointer_dim": 16,
        "pointer_heads": 4,
        "pointer_dist_buckets": 8,
        "max_position_embeddings": 64,
        "loss_chunks": 2,
    }
    base.update(overrides)
    return MegaFusionConfig(**base)


def _populate_synthetic_morph(net: MegaFusionForCausalLM):
    v = net.config.vocab_size
    mv = net.config.morph_vocab_size
    tables = {
        "canon_table": torch.arange(v, dtype=torch.long) % max(2, v // 2),
        "suffix_table": torch.arange(v, dtype=torch.long) % max(2, v // 3),
        "prefix_table": torch.arange(v, dtype=torch.long) % max(2, v // 4),
        "suffix4_table": torch.arange(v, dtype=torch.long) % max(2, v // 5),
        "morph_indices": torch.arange(v, dtype=torch.long) % mv,
        "morph_offsets": torch.arange(v + 1, dtype=torch.long),
    }
    net.load_tokenizer_tables(tables)


def _perturb_zero_init_params(net: MegaFusionForCausalLM, seed: int = 777):
    """Non-zero all zero-initialized gates/scales/splines so causality tests truly exercise every path."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if p.abs().max().item() == 0.0:
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.15)
            elif "spline_coeff" in name:
                p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.1)


def reference_key(prefix):
    """Scalar, unsigned #264 fingerprint, computed afresh from a list."""
    mask = (1 << 64) - 1
    result, end = 0, 64
    for size, shift in ((4, 24), (5, 21), (7, 18), (11, 16), (19, 14)):
        if len(prefix) < size or min(prefix[-size:]) <= 1:
            break
        h = 0
        for token in reversed(prefix[-size:]):
            h = (h * 1_000_003 + token + 1) & mask
        h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & mask
        h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & mask
        h ^= h >> 31
        result |= (h >> (64 - end + shift)) << shift
        end = shift
    return result


def toy_model(p: Path):
    torch.manual_seed(101)
    row = [1] + [10, 4, 2, 15, 3, 5, 6, 8, 9] * 3 + [1] + [10, 4, 2, 15, 3, 5, 6, 8, 9] * 4
    rows = np.tile(np.array(row, dtype=np.uint16), (4, 1))
    rows[0, 7:11] = 3
    rows[1, 10:17] = 7
    rows[2, 19] = 12
    build_ngram_tables(rows, 4, p / "tables")
    buffers, sizes = _load_table_buffers(p / "tables", [3, 4, 5, 6, 7])
    phrases = sorted(
        reference_key(row[:i]) | row[i] for i in range(len(row)) if reference_key(row[:i]) and row[i] > 1
    )
    cfg = model_config(
        _tiny_cfg(
            ngram_sizes=sizes,
            br_records=len(phrases),
            br_pivot=sum(k < (1 << 63) for k in phrases),
            br_edges=2,
        ).to_dict(),
        "ck_010",
    )
    model = MegaFusionForCausalLM(cfg)
    model.br_index = torch.from_numpy(np.asarray(phrases, dtype=np.uint64).view(np.int64))
    model.br_edges = torch.tensor([2 << 14, (10 << 14) + 4])
    model.br_flags[1, [2, 4, 10]] = 1
    model.br_flags[2, 4] = 1
    model.br_bpe[5, 0] = 2
    _populate_synthetic_morph(model)
    _perturb_zero_init_params(model)
    for k, v in buffers.items():
        setattr(model, k, v)
    return model.eval(), torch.tensor(rows.astype("int64"))


def check_device(device: str) -> dict:
    """Run the actual packed router, phrase lookup and backward before transferring weights."""
    configure_runtime()
    with tempfile.TemporaryDirectory() as work:
        net, rows = toy_model(Path(work))
        net = net.to(device)
        checks = check_causality(net, rows)
        data = calibration_row(net, rows[:1].to(device))
        loss, _ = confidence_loss(net.confidence, data)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.confidence.parameters(), 0.5, error_if_nonfinite=True)
        if not (torch.isfinite(loss) and grad > 0):
            raise RuntimeError(f"Invalid correction gradient on {device}")
        return {"device": device, "checks": checks, "gradient_norm": float(grad)}


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.net, cls.rows = toy_model(Path(cls.temp.name))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_device_preflight(self):
        self.assertGreater(check_device("cpu")["gradient_norm"], 0)

    @torch.no_grad()
    def test_causal_with_real_memory_hits_and_eos_reset(self):
        net, ids = self.net, self.rows[:2, :-1]
        self.assertLess(max(check_causality(net, self.rows).values()), 1e-5)
        ctx = net.ng_context(ids)
        self.assertTrue(all(c[1].sum() > 0 for c in ctx))
        lp = net(ids).logits
        self.assertLess(lp.logsumexp(-1).abs().max(), 1e-6)
        alt = ids.clone()
        alt[0, 35:] = 18
        alt[1, :28] = 28
        changed = net(alt).logits
        self.assertEqual((changed[0, :35] - lp[0, :35]).abs().max(), 0.0)
        self.assertEqual((changed[1, 28:] - lp[1, 28:]).abs().max(), 0.0)
        self.assertTrue(torch.equal(net(ids[:1, :19]).logits, lp[:1, :19]))
        self.assertTrue(torch.equal(net(ids.flip(0)).logits, lp.flip(0)))
        self.assertTrue(torch.equal(net(ids[:1, :1]).logits, lp[:1, :1]))
        for window in (self.rows[:1], self.rows[:1, :0]):
            with self.assertRaises(ValueError):
                net(window)

    @torch.no_grad()
    def test_no_targets_in_gate_features(self):
        a = self.rows[:1]
        b = a.clone()
        b[0, -1] = 5
        fa = calibration_row(self.net, a)
        fb = calibration_row(self.net, b)
        for k in ("ids", "features", "base", "retained"):
            self.assertTrue(torch.equal(fa[k], fb[k]))
        self.assertFalse(torch.equal(fa["net_y"], fb["net_y"]))

    @torch.no_grad()
    def test_sparse_probability_assembly(self):
        ids = self.rows[:1, :-1]
        logp, hidden, mix = self.net.forward_with_state(ids)
        ctx, feat, base, retained, pn, q = self.net.confidence_inputs(ids, logp, hidden, mix)
        correction = self.net.confidence(ids, feat)
        alpha, beta = prefix_weights(ids, pn, q, base, retained, correction)
        # Reconstruct the entire small count distribution independently at every time.
        dense = []
        for tok in range(self.net.config.vocab_size):
            dense.append(self.net.ng_target(ctx, torch.full_like(ids, tok)))
        dense = torch.stack(dense, -1)
        torch.testing.assert_close(dense.sum(-1), retained)
        expected = alpha[..., None] * logp.exp() + torch.einsum("bto,btov->btv", beta, dense)
        actual = self.net._ngram_mix(ids, logp, hidden, mix)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-7)

    @torch.no_grad()
    def test_huggingface_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "ck_010"
            export_checkpoint(self.net, path)
            mapping = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
            self.assertEqual(mapping["br_index"], recipe.PHRASE_FILE)
            self.assertEqual(mapping["ng_g1.weight"], recipe.CORE_FILE)
            reloaded = AutoModelForCausalLM.from_pretrained(
                path, trust_remote_code=True, local_files_only=True, dtype=torch.float32
            ).eval()
            ids = self.rows[:1, :-1]
            self.assertTrue(torch.equal(self.net(ids).logits, reloaded(ids).logits))
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.assertEqual((tokenizer.bos_token_id, tokenizer.eos_token_id), (0, 1))
            self.assertEqual(len(tokenizer), 16_384)
            with self.assertRaises(FileExistsError):
                export_checkpoint(self.net, path)

    def test_training_cache_and_restore(self):
        net = copy.deepcopy(self.net)
        frozen_before = {n: p.clone() for n, p in net.named_parameters() if not p.requires_grad}
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            rows = self.rows[:2]
            features = extract_rows(net, rows, "cpu", work)
            with patch("train_megafusion.calibration_row", side_effect=AssertionError):
                cached = extract_rows(net, rows, "cpu", work)
            for k, v in cached.items():
                self.assertTrue(torch.equal(v, features[k]))
            with self.assertRaises(ValueError):
                extract_rows(net, rows.flip(0), "cpu", work)
            nll = fit_head(net.confidence, features)
            self.assertEqual(len(nll), recipe.EPOCHS)
            self.assertTrue(np.isfinite(nll).all())
            self.assertLess(nll[-1], nll[0])
            self.assertTrue(
                all(
                    torch.equal(p, frozen_before[n]) for n, p in net.named_parameters() if not p.requires_grad
                )
            )
            path = work / "confidence.safetensors"
            save_file(net.confidence.state_dict(), path)
            report = {
                "cut": "ck_010",
                "recipe_id": recipe_id("ck_010"),
                "confidence_sha256": recipe.sha256(path),
            }
            (work / "fit.json").write_text(json.dumps(report))
            other = copy.deepcopy(self.net)
            apply_saved_head(other, "ck_010", work)
            self.assertTrue(torch.equal(net(rows[:1, :-1]).logits, other(rows[:1, :-1]).logits))
            with self.assertRaises(ValueError):
                apply_saved_head(other, "ck_100", work)
            path.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                apply_saved_head(other, "ck_010", work)

    def test_final_only_mix_respects_gates_and_buffers(self):
        saved = self.net.state_dict()
        previous = {k: torch.zeros_like(v) for k, v in saved.items()}
        state = dict(saved)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "previous.safetensors"
            save_file(previous, path)
            count = interpolate_final(self.net, state, path)
        expected = {
            name for name, _ in self.net.named_parameters() if not name.startswith(("ng_", "confidence."))
        }
        self.assertEqual(count, sum(saved[k].numel() for k in expected))
        for key in saved:
            self.assertTrue(torch.equal(state[key], saved[key] * 0.8 if key in expected else saved[key]), key)
        for cut in recipe.CUTS:
            cfg = model_config({}, cut)
            self.assertEqual(cfg.final_weight_average is not None, cut == "ck_100")


class TestPhrases(unittest.TestCase):
    def test_signed_search_against_independent_prefixes(self):
        x = [1] + list(range(2, 43)) + [1, 4, 5, 6, 8, 9]
        want = [reference_key(x[: i + 1]) for i in range(len(x))]
        ids = torch.tensor([x])
        keys, age = phrase_keys(ids)
        self.assertEqual(keys.numpy().view("uint64")[0].tolist(), want)
        self.assertEqual(age[0, -6:].tolist(), [0, 1, 2, 3, 4, 5])
        entries = sorted(key | token for key in want if key for token in (2, 7, 7))
        pivot = sum(k < (1 << 63) for k in entries)
        self.assertTrue(0 < pivot < len(entries))
        table = torch.from_numpy(np.asarray(entries, dtype=np.uint64).view("int64"))
        depth, n, rows, cols, freq = phrase_matches(ids, table, pivot)
        self.assertEqual(depth[0].tolist(), [sum(a >= k for k in (4, 5, 7, 11, 19)) for a in age[0].tolist()])
        self.assertEqual(n[0].tolist(), [3 if k else 0 for k in want])
        found = {(r, c): f for r, c, f in zip(rows.tolist(), cols.tolist(), freq.tolist(), strict=True)}
        self.assertEqual(found, {(i, c): f for i, key in enumerate(want) if key for c, f in [(2, 1), (7, 2)]})
        crowded = torch.full((129,), table[0].item(), dtype=torch.long)
        self.assertEqual(int(phrase_matches(ids, crowded, 129)[1].sum()), 0)

    def test_dictionary_word_boundaries_and_bpe(self):
        ids = torch.tensor([[1, 2, 3, 4, 5, 1, 4]])
        probs = torch.full((1, ids.size(1), 16), 1.0 / 16)
        bpe = torch.zeros(16, 2, dtype=torch.uint8)
        bpe[4, 1] = 64  # candidate 9, MSB first
        flags = torch.zeros(3, 16, dtype=torch.uint8)
        flags[1, 2:6], flags[2, 5] = 1, 1
        edges = torch.tensor([(4 << 14) + 5, ((4 << 14) + 5) << 14])
        actual = lexical_probs(probs, ids, edges, flags, bpe)
        expected = probs.clone()
        expected[0, 3, 9] /= 256
        expected[0, [3, 6], 5] *= 1.65
        expected[0, 4] *= 1.65
        expected[0, 4, 5] /= 1.65
        torch.testing.assert_close(actual, expected / expected.sum(-1, keepdim=True))

    def test_quote_filter_chain_rule_and_reset(self):
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8]])
        depth = torch.tensor([[0, 0, 0, 0, 1, 2, 2, 3] * 2])
        counts = torch.where(depth > 0, 1, 0)
        observed = torch.full((1, 15), 0.02, dtype=torch.double)
        hits = torch.tensor([[0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0]])
        rates = quote_weights(ids, depth, counts, observed, hits)
        torch.testing.assert_close(rates[:, :8], rates[:, 8:], rtol=0, atol=0)
        self.assertAlmostEqual(rates[0, 4].item(), 0.0025)
        self.assertGreater(rates[0, 6].item(), rates[0, 5].item())
        # Compare probability of a whole segment to the exact 50/50 prior
        # over the two full sequence likelihoods, before seeing each token.
        posterior = 0.0
        p_filter = p_mixture = 1.0
        for i, start in enumerate([0.005, 0.014, 0.014], 4):
            w = start + 0.94 * (1 - start) * posterior
            follow = float(hits[0, i])
            step = w * follow + (1 - w) * 0.02
            posterior = w * follow / step
            p_filter *= step
            p_mixture *= 0.02 + rates[0, i].item() * (follow - 0.02)
        self.assertAlmostEqual(p_mixture, 0.5 * (0.02**3 + p_filter), places=14)
        with self.assertRaises(ValueError):
            quote_weights(ids, depth, counts, observed[:, :-1], hits)


class TestRouting(unittest.TestCase):
    def test_zero_start_and_all_components_train(self):
        torch.manual_seed(7)
        head = MemoryConfidence(64)
        ids = torch.randint(0, 64, (2, 41))
        x = torch.randn(2, 41, 41)
        self.assertEqual(head(ids, x).abs().max(), 0.0)
        with torch.no_grad():
            head.readout.weight.normal_(0, 0.15)
            head.latent.rad_b.fill_(0.4)
        delta = head(ids, x)
        self.assertLessEqual(delta.abs().max().item(), np.log(4.0) + 1e-6)
        delta.square().mean().backward()
        for k, p in head.named_parameters():
            self.assertIsNotNone(p.grad, k)
            self.assertTrue(p.grad.isfinite().all() and p.grad.abs().max() > 0, k)
        self.assertLess(int(head.mome.memory.grad.abs().sum(-1).count_nonzero()), 5 * 64)

    def test_sequential_posterior(self):
        torch.manual_seed(732)
        ids = torch.tensor([[1, 2, 5, 2, 0, 2, 1, 4, 1, 3, 4, 5]])
        t = ids.shape[1]
        base = torch.randn(1, t, 6).softmax(-1)
        retained = torch.rand(1, t, 5)
        correction = torch.randn(1, t, 5).tanh()
        q = torch.rand(1, t - 1, 5) * retained[:, :-1]
        pn = torch.rand(1, t - 1)
        alpha, beta = prefix_weights(ids, pn, q, base, retained, correction)
        prior = torch.tensor([0.08, 0.50, 0.08, 0.08, 0.08, 0.08, 0.10], dtype=torch.float64)
        posterior = prior
        for i in range(t):
            if ids[0, i] == 1:
                posterior = prior
            scale = torch.tensor([0, 1, 2, 4, 8, 16], dtype=torch.float64)[:, None].expand(6, 5)
            scale = torch.cat((scale, correction[0, i].double().exp()[None]), dim=0)
            a = base[0, i, 0].double() + (base[0, i, 1:].double() * (1 - retained[0, i].double())).sum()
            b = scale * base[0, i, 1:].double()
            z = a + (b * retained[0, i]).sum(-1)
            ref_a = posterior @ (a / z)
            ref_b = posterior @ (b / z[:, None])
            torch.testing.assert_close(alpha[0, i], ref_a.float())
            torch.testing.assert_close(beta[0, i], ref_b.float())
            if i + 1 < t and ids[0, i + 1] not in (0, 1):
                likelihood = (a * pn[0, i] + b @ q[0, i].double()) / z
                posterior = posterior * likelihood
                posterior = posterior / posterior.sum()
        torch.testing.assert_close(alpha + (beta * retained).sum(-1), torch.ones_like(alpha))
        a, b = corrected_mass(base, retained, correction)
        torch.testing.assert_close(a[..., 0] + (b * retained).sum(-1), torch.ones_like(alpha))

    def test_08_dpc_chunked_wy_exact_equivalence(self):
        """Verify chunked WY DeltaProduct-R2 & Hillis-Steele AxisWrite match naive token-by-token recurrence across EOS."""
        from modeling_megafusion import DPCNetLiteMixer

        torch.manual_seed(2026)
        b, t, h, dh, ad = 2, 37, 3, 16, 16
        mixer = DPCNetLiteMixer(d=h * dh + ad, heads=h, head_dim=dh, axis_dim=ad, axis_rank=8, chunk_size=8)
        q = torch.nn.functional.normalize(torch.randn(b, t, h, dh), dim=-1)
        k1 = torch.nn.functional.normalize(torch.randn(b, t, h, dh), dim=-1)
        k2 = torch.nn.functional.normalize(torch.randn(b, t, h, dh), dim=-1)
        v1 = torch.randn(b, t, h, dh).tanh()
        v2 = torch.randn(b, t, h, dh).tanh()
        a = torch.sigmoid(torch.randn(b, t, h)).clamp(0.05, 0.99)
        b1 = torch.sigmoid(torch.randn(b, t, h))
        b2 = torch.sigmoid(torch.randn(b, t, h))
        # Multiple doc boundaries: inside chunk 0 (pos 5), on chunk boundary (pos 16), inside chunk 3 (pos 27)
        eos_flags = torch.zeros((b, t), dtype=torch.long)
        eos_flags[0, [5, 16, 27]] = 1
        eos_flags[1, [0, 8, 19, 31]] = 1
        doc_id = eos_flags.cumsum(-1)

        y_wy = mixer._delta_r2_chunked(q, k1, v1, k2, v2, a, b1, b2, doc_id)

        # Naive token-by-token reference
        state = torch.zeros((b, h, dh, dh))
        prev_doc = torch.full((b,), -1, dtype=torch.long)
        ref_outs = []
        for ti in range(t):
            same = (doc_id[:, ti] == prev_doc).float()[:, None, None, None]
            state = state * (a[:, ti, :, None, None] * same)
            pred1 = torch.einsum("bhij,bhi->bhj", state, k1[:, ti])
            state = state + torch.einsum("bhi,bhj->bhij", k1[:, ti], (v1[:, ti] - pred1) * b1[:, ti, :, None])
            pred2 = torch.einsum("bhij,bhi->bhj", state, k2[:, ti])
            state = state + torch.einsum("bhi,bhj->bhij", k2[:, ti], (v2[:, ti] - pred2) * b2[:, ti, :, None])
            ref_outs.append(torch.einsum("bhij,bhi->bhj", state, q[:, ti]))
            prev_doc = doc_id[:, ti]
        y_ref = torch.stack(ref_outs, dim=1)
        self.assertLess(
            (y_wy - y_ref).abs().max().item(), 1e-5, "Chunked WY DeltaProduct-R2 mismatch vs exact recurrence"
        )

        # AxisWrite chunked scan vs naive recurrence (including signed negative f_gate!)
        f_gate = 1.0 - 2.0 * torch.sigmoid(torch.randn(b, t, ad))
        val = torch.randn(b, t, ad).tanh()
        ax_fast = mixer._axis_write_eos(f_gate, val, doc_id)
        s = torch.zeros((b, ad))
        prev_doc = torch.full((b,), -1, dtype=torch.long)
        ax_ref_l = []
        for ti in range(t):
            same = (doc_id[:, ti] == prev_doc).float()[:, None]
            ft = f_gate[:, ti] * same
            s = ft * s + (1.0 - ft.abs()) * val[:, ti]
            ax_ref_l.append(s)
            prev_doc = doc_id[:, ti]
        ax_ref = torch.stack(ax_ref_l, dim=1)
        self.assertLess(
            (ax_fast - ax_ref).abs().max().item(), 1e-5, "Chunked Hillis-Steele AxisWrite mismatch"
        )

    def test_packed_experts_match_independent_reference(self):
        torch.manual_seed(821)
        n, k, e, r, h = 131, 2, 6, 32, 16
        x = torch.randn(n, r)
        up = torch.randn(e, h, r) * 0.1
        down = torch.randn(e, r, h) * 0.1
        coeff = torch.randn(9, h) * 0.1
        # Two unused experts and one with >2 blocks.
        index = torch.stack([torch.zeros(n, dtype=torch.long), torch.randint(1, 4, (n,))], dim=1)
        weights = torch.randn(n, k).softmax(-1)
        loads = index.flatten().bincount(minlength=e).int()
        mid = torch.einsum("nr,nkhr->nkh", x, up[index])
        ref = torch.einsum("nkh,nkrh->nkr", apply_spline_kan7(mid, coeff), down[index])
        ref = (ref * weights.unsqueeze(-1)).sum(1)
        out = _eval_experts(x, index.flatten(), loads, weights, up, down, coeff)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


class TestInputs(unittest.TestCase):
    def test_private_archive_excludes_data_and_weights(self):
        from kaggle_job import pack, packed_code

        payload = packed_code()
        self.assertEqual(payload, packed_code())
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = archive.namelist()
            self.assertIn("experimentos/mega-fusion/modeling_megafusion.py", names)
            self.assertIn("LICENSE", names)
            self.assertFalse(any(k.endswith((".json", ".jsonl", ".parquet", ".safetensors")) for k in names))
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "job"
            pack(out, "sample", "sample/private-data")
            metadata = json.loads((out / "kernel-metadata.json").read_text())
            self.assertIs(metadata["is_private"], True)
            self.assertIs(metadata["enable_gpu"], True)
            script = (out / "run.py").read_text()
            self.assertIn(hashlib.sha256(payload).hexdigest(), script)
            compile(script, "run.py", "exec")

    def test_only_one_cut_per_device(self):
        from kaggle_job import run_cuts

        calls = []

        def fake_process(args, env, log_file, label):
            device = env["CUDA_VISIBLE_DEVICES"]
            path = Path(args[args.index("--checkpoint") + 1])
            action = Path(args[1]).stem
            calls.append((device, path.name, action))
            if action == "train_megafusion":
                path.mkdir()
            else:
                self.assertTrue(path.is_dir())
                target = Path(args[args.index("--out") + 1]) / "eval" / path.name
                target.mkdir(parents=True)
                (target / "score.json").write_text(json.dumps({"cut": path.name}))

        with tempfile.TemporaryDirectory() as work, patch("kaggle_job.run_logged", side_effect=fake_process):
            root = Path(work)
            report = run_cuts({}, root / "out", root / "cache", root)
            self.assertTrue(report["complete"])
            self.assertEqual(set(report["scores"]), set(recipe.CUTS))
            self.assertTrue(all(call[0] in ("0", "1") for call in calls))
            for cut in recipe.CUTS:
                used = [(gpu, cmd) for gpu, name, cmd in calls if name == cut]
                self.assertEqual(used, [(used[0][0], "train_megafusion"), (used[0][0], "evaluate")])
                self.assertFalse((root / cut).exists())

    def test_download_is_atomic_and_verified(self):
        with tempfile.TemporaryDirectory() as work:
            dest = Path(work) / "test.bin"
            expected = hashlib.sha256(b"correct").hexdigest()
            with (
                patch("recipe.urlopen", side_effect=[io.BytesIO(b"short"), io.BytesIO(b"correct")]),
                patch("recipe.time.sleep"),
            ):
                recipe.fetch("https://example.invalid", dest, expected)
            self.assertEqual([dest], list(Path(work).iterdir()))
            self.assertEqual(dest.read_bytes(), b"correct")

    def test_budget_and_parameters(self):
        with torch.device("meta"):
            net = MegaFusionForCausalLM(MegaFusionConfig())
        total = sum(v.numel() for v in net.parameters())
        self.assertEqual(total, NEURAL_PARAMETERS + GATE_PARAMETERS + CONFIDENCE_PARAMETERS)
        self.assertEqual(sum(v.numel() for v in net.parameters() if v.requires_grad), CONFIDENCE_PARAMETERS)
        self.assertEqual(ACTIVE_HEAD, 8293)
        info = ledger()
        self.assertLess(info["flops_ceiling"], CAP)
        self.assertEqual(info["new_feature_rows"], 2050)
        self.assertEqual(info["cached_row_passes"], 8200)
        self.assertEqual(info["phrase_buffers_final"], 535_401_760)
        self.assertEqual(info["safetensors_elements_final"], 1_850_979_456)
        self.assertEqual(sum(c["interpolation"] for c in info["cuts"].values()), 3 * NEURAL_PARAMETERS)
        with (
            patch.dict(recipe.SPLITS, {"ck_010": (62000, 76230, 76481, 76480)}),
            self.assertRaises(ValueError),
        ):
            ledger()
        with patch("flops_audit_megafusion.EPOCHS", 100), self.assertRaises(ValueError):
            ledger()

    def test_cached_checkpoint_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            bad = Path(temp) / "weights"
            bad.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                recipe.fetch("https://example.invalid", bad, "invalid")

    def test_memory_chunks_and_singletons(self):
        # Context 3 has two retained continuations and one discarded singleton.
        pairs = np.array(
            [3 * 16384 + 2] * 3 + [3 * 16384 + 7] * 2 + [3 * 16384 + 4, 9] + [4 * 16384 + 3] * 2,
            dtype=np.uint64,
        )
        ck, cb, cs, pk, pn = _count_pairs(pairs, chunk_size=2)
        self.assertEqual(ck.tolist(), [3 * 16384, 4 * 16384])
        self.assertEqual(cb.tolist(), [6, 2])
        self.assertEqual(cs.tolist(), [5, 2])
        self.assertEqual(pk.tolist(), [3 * 16384 + 2, 3 * 16384 + 7, 4 * 16384 + 3])
        self.assertEqual(pn.tolist(), [3, 2, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
