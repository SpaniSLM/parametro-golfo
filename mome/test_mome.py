"""Offline CPU checks. Run with python -m unittest mome.test_mome -v."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baseline.model import GPT
from mome import train
from mome.configuration_mome import PRESETS, MoMEGolfoConfig
from mome.data import ROOT, TOKENIZER, load_rows
from mome.flops_audit import MINIGOLFO_CAP, count_model_params
from mome.modeling_mome import (
    MoMEGolfoForCausalLM,
    bigram_hash,
    export_hf_checkpoint,
    layout,
)
from mome.optim import MoMEOptimizer, is_memory, lr_factor

torch.set_num_threads(min(torch.get_num_threads(), 6))


def small(preset="mome_super", **overrides):
    options = {
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_hidden_layers": 4,
        "intermediate_size": 48,
        "vocab_size": 128,
        "pointer_dim": 8,
    }
    options.update(overrides)
    return MoMEGolfoConfig(preset, **options)


class TestMoME(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.x = torch.tensor([[1, 23, 12, 12, 1, 17, 18, 19], [7, 18, 19, 20, 91, 23, 20, 24]])

    def test_seeded_reference(self):
        expected = GPT(128, 4, 32, 4, 48)
        for preset in PRESETS[:3]:
            torch.manual_seed(101)
            model = MoMEGolfoForCausalLM(small(preset))
            for k, v in expected.state_dict().items():
                self.assertTrue(torch.equal(v, model.state_dict()[k]), k)
            if preset == "baseline_ref":
                self.assertTrue(torch.equal(model(self.x).logits, expected(self.x)))

    def test_seeded_ablations(self):
        full = MoMEGolfoForCausalLM(small()).state_dict()
        for preset in ("mome_super_noptr", "mome_super_dense_ablation"):
            torch.manual_seed(101)
            control = MoMEGolfoForCausalLM(small(preset))
            for name, value in control.state_dict().items():
                self.assertTrue(torch.equal(full[name], value), name)

    def test_gradients_and_loss(self):
        for preset in PRESETS:
            with self.subTest(preset=preset):
                m = MoMEGolfoForCausalLM(small(preset))
                expected = m(self.x, labels=self.x).loss
                loss = m(self.x[:, :-1], targets=self.x[:, 1:])
                torch.testing.assert_close(loss, expected)
                loss.backward()
                for name, p in m.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(p.grad.isfinite().all() and p.grad.any(), name)
                    if is_memory(name):
                        self.assertTrue((p.grad == 0).any())
                        self.assertLessEqual(p.abs().max().item(), (3 / 32) ** 0.5)
                    if "router." in name or "value_gate." in name:
                        self.assertFalse(p.any(), name)
                opt = MoMEOptimizer(m, ema_decay=0.9)
                opt.step()
                self.assertTrue(all(p.isfinite().all() for p in m.parameters()))
                self.assertFalse(any(is_memory(n) for n in opt.ema))

    @torch.no_grad()
    def test_padding_and_causality(self):
        for preset in PRESETS:
            with self.subTest(preset=preset):
                m = MoMEGolfoForCausalLM(small(preset)).eval()
                for name, p in m.named_parameters():
                    if "router" in name or "value_gate" in name or "v0_mix" in name:
                        p.normal_(std=0.03)
                x = self.x[:1]
                logits = m(x).logits
                altered = x.clone()
                altered[:, 4:] = 33
                torch.testing.assert_close(m(altered).logits[:, :4], logits[:, :4])
                if m.config.modern:
                    torch.testing.assert_close(m(x[:, 4:]).logits, logits[:, 4:])
                if m.pointer is not None:
                    torch.testing.assert_close(logits.exp().sum(-1), torch.ones_like(x).float())
                for side in ("left", "right"):
                    pad = (3, 0) if side == "left" else (0, 3)
                    ids = torch.nn.functional.pad(self.x, pad, value=1)
                    mask = torch.nn.functional.pad(torch.ones_like(self.x), pad)
                    mask[1].fill_(1)
                    actual = m(ids, attention_mask=mask).logits
                    self.assertTrue(actual.isfinite().all())
                    torch.testing.assert_close(actual[0, mask[0].bool()], logits[0], atol=1e-5, rtol=0)
                    if side == "right":
                        torch.testing.assert_close(m(ids).logits[:1, :8], logits, atol=1e-5, rtol=0)
                self.assertTrue(m(x, attention_mask=torch.zeros_like(x)).logits.isfinite().all())

    def test_boundaries(self):
        pos, valid, allow = layout(self.x, None, 1, True)
        self.assertEqual(pos[0].tolist(), [0, 1, 2, 3, 0, 1, 2, 3])
        self.assertFalse(allow[0, 4:, :4].any())
        hashes = bigram_hash(self.x, valid, 128, 1)
        self.assertEqual(hashes[0, [0, 1, 4, 5]].tolist(), [127] * 4)
        self.assertEqual(hashes[0, 2].item(), ((36313 * 12) ^ (27191 * 23)) % 127)
        model = MoMEGolfoForCausalLM(small())
        for length in (1, 2, 3, 997, 1000):
            ids = torch.ones(1, length, dtype=torch.long)
            with torch.no_grad():
                self.assertTrue(model(ids).logits.isfinite().all())
        with self.assertRaises(ValueError):
            model(torch.ones(1, 1001, dtype=torch.long))

    def test_bfloat16(self):
        m = MoMEGolfoForCausalLM(small())
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = m(self.x, targets=self.x)
        loss.backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in m.parameters()))
        self.assertTrue(m.bfloat16()(self.x).logits.isfinite().all())

    def test_hf_roundtrip(self):
        for preset in PRESETS:
            with self.subTest(preset=preset), tempfile.TemporaryDirectory() as d:
                model = MoMEGolfoForCausalLM(small(preset, vocab_size=16384, bigram_buckets=512)).eval()
                export_hf_checkpoint(model, TOKENIZER, d)
                self.assertEqual((Path(d) / "tokenizer.json").read_bytes(), TOKENIZER.read_bytes())
                tok = AutoTokenizer.from_pretrained(d, trust_remote_code=True)
                self.assertEqual((len(tok), tok.bos_token_id, tok.eos_token_id), (16384, 0, 1))
                loaded = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
                diff = (loaded(self.x).logits - model(self.x).logits).abs().max()
                self.assertLess(diff.item(), 1e-5)
                self.assertEqual(loaded.config.max_position_embeddings, 1000)

    def test_lm_eval(self):
        from lm_eval.models.huggingface import HFLM

        with tempfile.TemporaryDirectory() as d:
            model = MoMEGolfoForCausalLM(small(vocab_size=16384, bigram_buckets=512)).eval()
            export_hf_checkpoint(model, TOKENIZER, d)
            hf = HFLM(
                pretrained=d,
                prefix_token_id=1,
                trust_remote_code=True,
                dtype="float32",
                device="cpu",
                batch_size=2,
            )
            self.assertEqual((hf.prefix_token_id, hf.max_length), (1, 1000))
            torch.testing.assert_close(hf._model_call(self.x), model(self.x).logits)

    def test_optimizer_groups_and_cli(self):
        args = train.parse_args(["--mome-slots", "10", "--bigram-slots", "6", "--no-use-pointer"])
        cfg = train.model_config(args)
        self.assertEqual((cfg.mome_slots, cfg.bigram_slots, cfg.use_pointer_head), (10, 6, False))
        for preset in PRESETS:
            args = train.parse_args(["--preset", preset])
            self.assertEqual(train.model_config(args).to_dict(), MoMEGolfoConfig(preset).to_dict())
            model = MoMEGolfoForCausalLM(small(preset))
            opt = MoMEOptimizer(model)
            groups = {g["name"]: g for g in opt.adam.param_groups}
            if preset == "baseline_mome_adamw_uniform":
                self.assertEqual({g["lr"] for g in groups.values()}, {6e-4})
            elif model.config.use_mome:
                self.assertEqual(groups["memory"]["betas"], (0.8, 0.995))
            if model.config.modern:
                self.assertEqual(len(opt.groups[(16, 32)]), 8)
            self.assertGreater(opt.total_flops(1), 0)
        for schedule in ("cosine", "wsd"):
            self.assertLess(lr_factor(0, 100, schedule), lr_factor(1, 100, schedule))
            self.assertGreater(lr_factor(20, 100, schedule), lr_factor(99, 100, schedule))

    def test_resume(self):
        rows = np.random.default_rng(42).integers(0, 128, (4, 1001), dtype=np.uint16)
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(train, "load_rows", return_value=rows),
            patch.object(train, "model_config", side_effect=lambda a: small()),
        ):
            args = train.parse_args(
                [
                    "--device",
                    "cpu",
                    "--max-rows",
                    "4",
                    "--batch",
                    "2",
                    "--microbatch",
                    "1",
                    "--cuts",
                    "50,100",
                    "--ema-decay",
                    ".95",
                    "--salida",
                    str(Path(d) / "full"),
                ]
            )
            train.train(args)
            expected = torch.load(args.salida / "resume.pt", weights_only=True)
            args.salida = Path(d) / "split"
            with (
                patch.object(train, "export_hf_checkpoint", side_effect=[None, RuntimeError("interrupt")]),
                self.assertRaisesRegex(RuntimeError, "interrupt"),
            ):
                train.train(args)
            train.train(args)
            actual = torch.load(args.salida / "resume.pt", weights_only=True)
            # Optimizer group metadata includes strings and None, outside assert_close's domain.
            self.assertEqual(
                actual["optimizer"]["adam"].pop("param_groups"),
                expected["optimizer"]["adam"].pop("param_groups"),
            )
            for key in ("model", "optimizer", "rng"):
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            args.semilla += 1
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                train.train(args)

    def test_official_verifiers(self):
        for path, marker in [
            (TOKENIZER.parent / "verify.py", "Tokenizador verificado"),
            (ROOT / "evals/bpb_heldout/tools/verify_bpb_heldout.py", "RESULTADO: ok"),
        ]:
            result = subprocess.run([sys.executable, path], text=True, capture_output=True, check=True)
            self.assertIn(marker, result.stdout)
        for n in (0, 500001):
            with self.assertRaises(ValueError):
                load_rows(None, n)

    def test_production_flops(self):
        for preset in PRESETS:
            with self.subTest(preset=preset):
                m = MoMEGolfoForCausalLM(MoMEGolfoConfig(preset))
                p = count_model_params(m)
                args = train.parse_args(["--preset", preset, "--device", "cpu"])
                actual = train.budget(m, MoMEOptimizer(m), args)
                self.assertTrue(actual["within_minigolfo_cap"])
                self.assertEqual(actual["steps"], 3906 if m.config.modern else 3636)
                report = actual.get("requested_comparison", actual)
                print(preset, json.dumps(report), flush=True)
                self.assertTrue(m.training)
                self.assertTrue(all(v.grad is None for v in m.parameters()))
                self.assertEqual(
                    p["backbone_dense"] + p["router_and_gate"] + p["mome_memory_total"], p["total"]
                )
                self.assertLessEqual(report["flops_6nd_active"], MINIGOLFO_CAP)
                if m.config.modern:
                    self.assertTrue(report["within_minigolfo_cap"])
                    self.assertLessEqual(report["flops_reported"], 295_000_000_000_000_000)
                else:
                    self.assertEqual(p["backbone_dense"], 97_638_912)
                    self.assertFalse(report["within_minigolfo_cap"])
                    self.assertLessEqual(report["flops_reported"] // 3906 * 3636, MINIGOLFO_CAP)
                del m


if __name__ == "__main__":
    unittest.main(verbosity=2)
