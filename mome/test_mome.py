"""Offline CPU checks. Run with python -m unittest mome.test_mome -v."""

import copy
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
from mome.flops_audit import MINIGOLFO_CAP, audit_flops, count_model_params
from mome.modeling_mome import (
    MoMEGolfoForCausalLM,
    _moe_bmm_dispatch,
    _moe_exact_dispatch,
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
    if preset.startswith("mome_ultra"):
        options.update(
            head_dim=6,
            num_moe_experts=4,
            moe_topk=2,
            moe_expert_dim=16,
            moe_shared_dim=24,
            pointer_heads=2,
            bigram_buckets=256,
        )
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
        x_suf = torch.tensor([[1, 12, 99, 12, 17, 12, 17, 19], [7, 18, 55, 18, 19, 18, 19, 24]])
        for preset in PRESETS:
            with self.subTest(preset=preset):
                m = MoMEGolfoForCausalLM(small(preset))
                x = x_suf if preset.startswith("mome_ultra") else self.x
                m.eval()
                expected = m(x, labels=x).loss
                eval_loss = m(x[:, :-1], targets=x[:, 1:])
                torch.testing.assert_close(eval_loss, expected)
                m.train()
                loss = m(x[:, :-1], targets=x[:, 1:])
                if m.config.num_moe_experts == 0:
                    torch.testing.assert_close(loss, expected)
                loss.backward()
                for name, p in m.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(p.grad.isfinite().all() and p.grad.any(), name)
                    if is_memory(name):
                        self.assertTrue((p.grad == 0).any())
                        self.assertLessEqual(p.abs().max().item(), (3 / 32) ** 0.5)
                    if ".mome.router." in name or ".bigram.router." in name or "value_gate." in name:
                        self.assertFalse(p.any(), name)
                opt = MoMEOptimizer(m, ema_decay=0.9)
                opt.step()
                self.assertTrue(all(p.isfinite().all() for p in m.parameters()))
                self.assertFalse(any(is_memory(n) for n in opt.ema))

    def test_moe_bmm_and_zero_suffix_matches(self):
        torch.manual_seed(7)
        x = torch.randn(19, 32, requires_grad=True)
        w1 = torch.randn(4, 16, 32, requires_grad=True)
        w2 = torch.randn(4, 32, 16, requires_grad=True)
        idx = torch.randint(0, 4, (19, 2))
        w = torch.rand(19, 2, requires_grad=True)
        out_exact = _moe_exact_dispatch(x, idx, w, w1, w2)
        g_exact = torch.autograd.grad(out_exact.square().mean(), (x, w1, w2, w))
        out_bmm = _moe_bmm_dispatch(x, idx, w, w1, w2)
        g_bmm = torch.autograd.grad(out_bmm.square().mean(), (x, w1, w2, w))
        torch.testing.assert_close(out_bmm, out_exact, atol=1e-4, rtol=1e-4)
        for a, b in zip(g_bmm, g_exact):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
        # Ensure zero suffix matches produce finite loss and finite gradients.
        m = MoMEGolfoForCausalLM(small("mome_ultra")).train()
        uniq = torch.arange(2, 18).view(2, 8)
        loss = m(uniq[:, :-1], targets=uniq[:, 1:])
        self.assertTrue(loss.isfinite())
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))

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

    @torch.no_grad()
    def test_v2_exact_causality_and_eos(self):
        x = torch.tensor([[1, 3, 4, 3, 4, 3, 1, 6, 7, 6, 7, 6]])
        for mode in ("off", "bigram_only", "all"):
            model = MoMEGolfoForCausalLM(small("mome_ultra_v2", use_trigram_mome=True, xsa_mode=mode)).eval()
            for name, p in model.named_parameters():
                if any(k in name for k in ("key_mix", "rosa.", "router", "value_gate", "v0_mix")):
                    p.normal_(std=0.03)
            logits = model(x).logits
            torch.testing.assert_close(logits.exp().sum(-1), torch.ones_like(x).float())
            for cut in (3, 5, 6, 8):
                changed = x.clone()
                changed[:, cut:] = 33
                self.assertTrue(torch.equal(model(changed).logits[:, :cut], logits[:, :cut]))
            changed = x.clone()
            changed[:, :6] = 33
            self.assertTrue(torch.equal(model(changed).logits[:, 6:], logits[:, 6:]))
            for pad in ((3, 0), (0, 3)):
                ids = torch.nn.functional.pad(x, pad, value=1)
                mask = torch.nn.functional.pad(torch.ones_like(x), pad)
                actual = model(ids, attention_mask=mask).logits
                torch.testing.assert_close(actual[:, mask[0].bool()], logits, atol=1e-5, rtol=0)

    def test_v2_fast_paths(self):
        from mome.research import fast_moe

        ref = MoMEGolfoForCausalLM(small("mome_ultra_v2", use_trigram_mome=True)).train()
        # A ReLU² fallback would appear correct if the spline were still at its prior.
        with torch.no_grad():
            for n, p in ref.named_parameters():
                if "spline.controls" in n or "key_mix" in n or "router." in n:
                    p.add_(torch.randn_like(p) * 0.02)
        model = train.install_fast_paths(copy.deepcopy(ref), grouped=False)
        x = torch.tensor([[1, 3, 4, 3, 4, 3, 4, 5], [2, 2, 1, 5, 2, 5, 2, 5]])
        targets = x.roll(-1, 1)
        expected = ref(x, targets=targets)
        expected.backward()
        with patch.object(
            fast_moe, "fast_moe_bmm_dispatch", wraps=fast_moe.fast_moe_bmm_dispatch
        ) as dispatch:
            actual = model(x, targets=targets)
            actual.backward()
            self.assertEqual(dispatch.call_count, len(model.blocks))
        torch.testing.assert_close(actual, expected)
        for (n, p), (other, q) in zip(ref.named_parameters(), model.named_parameters(), strict=True):
            self.assertEqual(n, other)
            self.assertIsNotNone(q.grad, n)
            torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4, msg=n)
        model.zero_grad(set_to_none=True)
        self.assertTrue(audit_flops(model, 1, 2, seq_len=8)["within_minigolfo_cap"])

    def test_v2_toggles_and_audit(self):
        args = train.parse_args(
            [
                "--preset",
                "mome_ultra_v2",
                "--moe-shared-dim",
                "1216",
                "--no-use-rosa",
                "--xsa-mode",
                "bigram_only",
                "--use-trigram-mome",
                "--optimizer",
                "normuon",
                "--emb-lr",
                ".01",
                "--emb-beta2",
                ".97",
                "--adam-lr",
                ".004",
                "--muon-wd",
                ".03",
                "--warmdown-frac",
                ".2",
                "--min-lr-frac",
                ".1",
            ]
        )
        cfg = train.model_config(args)
        self.assertEqual((cfg.moe_shared_dim, cfg.use_rosa, cfg.xsa_mode), (1216, False, "bigram_only"))
        self.assertEqual(cfg.trigram_layers, [10, 12, 14, 16])
        self.assertFalse(hasattr(cfg, "use_ademamix"))
        self.assertEqual(train.schedule_factor(args, 99, 100), 0.1)
        m = MoMEGolfoForCausalLM(small("mome_ultra_v2"))
        opt = train.make_optimizer(m, args, 100)
        self.assertEqual(opt.wd, 0.03)
        groups = {g["name"]: g for g in opt.adam.param_groups}
        self.assertEqual(groups["embedding"]["betas"], (0.9, 0.97))
        self.assertEqual(groups["embedding"]["lr"], 0.01)
        self.assertEqual(groups["no_decay"]["lr"], 0.004)
        fields = (
            "use_mome_shared_slot",
            "use_dual_bigram",
            "use_trigram_mome",
            "use_mome_kv",
            "use_rosa",
            "use_adaptive_head",
            "use_shared_spline",
            "use_smear_gate",
            "use_resid_lambdas",
        )
        for field in fields:
            with self.subTest(field=field):
                cfg = small("mome_ultra_v2", **{field: not getattr(m.config, field)})
                model = MoMEGolfoForCausalLM(cfg)
                report = audit_flops(model, 1, 2, seq_len=8)
                hashes = 1 + cfg.use_dual_bigram + cfg.use_trigram_mome
                self.assertEqual(report["breakdown"]["bigram_hash"], 16 * 16 * hashes)
                readers = 4 + 2 * cfg.use_dual_bigram + cfg.use_trigram_mome
                reads = readers * cfg.num_key_value_heads * cfg.head_dim * (2 + cfg.use_mome_shared_slot)
                self.assertEqual(report["params"]["mome_memory_active_per_token"], reads)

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

        for preset in ("mome_super", "mome_ultra", "mome_ultra_v2"):
            with self.subTest(preset=preset), tempfile.TemporaryDirectory() as d:
                model = MoMEGolfoForCausalLM(small(preset, vocab_size=16384, bigram_buckets=512)).eval()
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
                kv = model.config.num_key_value_heads * model.config.head_dim
                self.assertEqual(len(opt.groups[(kv, model.config.hidden_size)]), 8)
            self.assertGreater(opt.total_flops(1), 0)
        for schedule in ("cosine", "wsd"):
            self.assertLess(lr_factor(0, 100, schedule), lr_factor(1, 100, schedule))
            self.assertGreater(lr_factor(20, 100, schedule), lr_factor(99, 100, schedule))

    def test_resume(self):
        rows = np.random.default_rng(42).integers(0, 128, (4, 1001), dtype=np.uint16)
        for preset in ("mome_super", "mome_ultra", "mome_ultra_v2"):
            with (
                self.subTest(preset=preset),
                tempfile.TemporaryDirectory() as d,
                patch.object(train, "load_rows", return_value=rows),
                patch.object(train, "model_config", side_effect=lambda a, p=preset: small(p)),
            ):
                args = train.parse_args(
                    [
                        "--preset",
                        preset,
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
                        *(
                            [
                                "--optimizer",
                                "normuon",
                                "--use-ademamix",
                                "--swa-steps",
                                "2",
                                "--min-lr-frac",
                                ".2",
                                "--fast-moe",
                                "bmm",
                            ]
                            if preset == "mome_ultra_v2"
                            else ["--ema-decay", ".95"]
                        ),
                        "--salida",
                        str(Path(d) / "full"),
                    ]
                )
                train.train(args)
                expected = torch.load(args.salida / "resume.pt", weights_only=True)
                args.salida = Path(d) / "split"
                with (
                    patch.object(
                        train, "export_hf_checkpoint", side_effect=[None, RuntimeError("interrupt")]
                    ),
                    self.assertRaisesRegex(RuntimeError, "interrupt"),
                ):
                    train.train(args)
                train.train(args)
                actual = torch.load(args.salida / "resume.pt", weights_only=True)
                # Optimizer group metadata includes strings and None, outside assert_close's domain.
                if preset == "mome_ultra_v2":
                    self.assertEqual(actual["optimizer"]["swa_count"], 2)
                    self.assertEqual(actual["optimizer"].pop("recipe"), expected["optimizer"].pop("recipe"))
                    self.assertTrue(actual["optimizer"]["mix"]["state"])
                    self.assertIn("research/fast_moe.py", actual["recipe"]["code"])
                    self.assertIn("research/optim_variants.py", actual["recipe"]["code"])
                    live = actual["model"]
                    exported = AutoModelForCausalLM.from_pretrained(
                        args.salida / "ck_100", trust_remote_code=True
                    ).state_dict()
                    for name, avg in actual["optimizer"]["swa"].items():
                        self.assertTrue(torch.equal(exported[name], avg), name)
                    self.assertTrue(any(not torch.equal(live[n], exported[n]) for n in live))
                for group in ("adam", "mix"):
                    if group in actual["optimizer"]:
                        self.assertEqual(
                            actual["optimizer"][group].pop("param_groups"),
                            expected["optimizer"][group].pop("param_groups"),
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
        # Total parameters, active parameters and measured math FLOPs per row.
        expected = {
            "baseline_ref": (97_638_912, 97_638_912, 695_697_408_000),
            "baseline_mome": (173_803_104, 98_314_848, 699_692_544_000),
            "baseline_mome_adamw_uniform": (173_803_104, 98_314_848, 699_692_544_000),
            "mome_super": (361_741_803, 84_927_339, 632_389_440_000),
            "mome_super_noptr": (361_659_242, 84_844_778, 631_510_080_000),
            "mome_super_dense_ablation": (84_030_759, 84_030_759, 627_075_840_000),
            "mome_ultra": (713_910_859, 79_859_275, 590_033_664_000),
            "mome_ultra_nomome": (335_590_459, 79_017_019, 585_043_200_000),
            "mome_ultra_v2": (736_457_058, 80_388_578, 592_598_016_000),
        }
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
                self.assertEqual(
                    (p["total"], p["active_per_token"], report["breakdown"]["row_flops_math"]),
                    expected[preset],
                )
                if preset == "mome_ultra_v2":
                    self.assertEqual(m.primes, (98299, 98317))
                    self.assertEqual(report["flops_reported"], 282_274_843_739_853_888)
                    for batch, total in ((128, 282_278_667_942_011_160), (64, 295_757_628_166_390_320)):
                        args.optimizer = "normuon"
                        args.batch = batch
                        steps = 500_000 // batch
                        audited = train.budget(m, train.make_optimizer(m, args, steps), args)
                        self.assertEqual(audited["steps"], steps)
                        self.assertTrue(audited["within_minigolfo_cap"])
                        self.assertEqual(audited["flops_reported"], total)
                self.assertTrue(m.training)
                self.assertTrue(all(v.grad is None for v in m.parameters()))
                self.assertEqual(
                    p["backbone_dense"]
                    + p["router_and_gate"]
                    + p["mome_memory_total"]
                    + p["moe_routed_inactive"],
                    p["total"],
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
