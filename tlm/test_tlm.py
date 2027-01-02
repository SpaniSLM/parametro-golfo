"""Offline regression and integration tests. Run python -m unittest tlm/test_tlm.py -v."""
import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline.model import GPT
from tlm import train
from tlm.configuration_tlm import TaperedLMConfig
from tlm.data import ROOT, ROWS, TOKENIZER, VAL_START, get_shard, load_rows, local_shard
from tlm.flops_audit import audit_model, document_pairs
from tlm.modeling_tlm import TaperedLMForCausalLM, export_hf_checkpoint, positions_and_mask
from tlm.novelty import interior_pearson, measure_novelty, validation_batch
from tlm.optim import build_adamw, build_muon_adamw, lr_at, orthogonalize
from tlm.schedules import SCHEDULES, compute_tapered_widths, validate_widths


def setUpModule():
    old = torch.get_num_threads()
    torch.set_num_threads(min(old, 4))
    unittest.addModuleCleanup(torch.set_num_threads, old)


def tiny(arch="tlm_gated", vocab=128, **kwargs):
    return TaperedLMConfig(arch=arch, vocab_size=vocab, num_hidden_layers=4,
                           hidden_size=32, num_attention_heads=4, intermediate_size=64, **kwargs)


class Schedules(unittest.TestCase):
    def test_exact_widths(self):
        for n, mean in ((12, 3072), (16, 1984), (7, 640)):
            for kind in SCHEDULES:
                for start in (1.375, 1.5, 1.625):
                    widths = compute_tapered_widths(n, mean, kind, start, 2 - start)
                    self.assertEqual(len(widths), n)
                    self.assertEqual(sum(widths), n * mean)
                    self.assertEqual(widths, sorted(widths, reverse=True))
                    self.assertTrue(all(w % 16 == 0 and w > 0 for w in widths))
                    if kind == "uniform":
                        self.assertEqual(widths, [mean] * n)
                    else:
                        self.assertEqual(widths[0], round(mean * start / 16) * 16)
                        self.assertEqual(widths[-1], round(mean * (2 - start) / 16) * 16)

    def test_formula_and_repair(self):
        for kind, interior in (("cosine", 4160), ("linear", 3840), ("sigmoid", 4368)):
            widths = compute_tapered_widths(5, 3072, kind)
            self.assertEqual(widths, [4608, interior, 3072, 6144 - interior, 1536])
        for start, end in ((1.5, 0.6), (1.4, 0.5)):
            widths = compute_tapered_widths(9, 640, "linear", start, end)
            validate_widths(widths, 9, 640, 16, round(640 * start), round(640 * end))

    def test_invalid(self):
        for args in [(0, 64), (1, 64), (2, 64, "linear", 2, 0.5), (3, 65),
                     (6, 32, "other"), (6, 64, "cosine", 0.5, 1.5), (3, 64, "uniform", 1, 1, 0)]:
            with self.assertRaises(ValueError):
                compute_tapered_widths(*args)
        with self.assertRaises(ValueError):
            tiny(mlp_dims=[96, 96, 32, 32])
        with self.assertRaises(ValueError):
            tiny(num_key_value_heads=3)


class ParityAndAudit(unittest.TestCase):
    @torch.no_grad()
    def test_full_baseline(self):
        torch.manual_seed(101)
        ref = GPT(16384, 12, 768, 12, 3072)
        torch.manual_seed(101)
        model = TaperedLMForCausalLM(TaperedLMConfig(schedule="uniform"))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 97_638_912)
        self.assertTrue(all(torch.equal(t, model.state_dict()[k]) for k, t in ref.state_dict().items()))
        model.load_state_dict(ref.state_dict(), strict=True)
        ids = torch.randint(0, 16384, (2, 31))
        ids[:, 6] = 1
        self.assertLess(float((ref(ids) - model(ids).logits).abs().max()), 1e-5)

    def test_all_presets_iso_flops(self):
        for arch, n, expected in (("baseline", 97_638_912, 292_897_989_328_896_000),
                                  ("tlm_gated", 97_671_808, 292_996_671_012_864_000)):
            reference = None
            for kind in SCHEDULES:
                with torch.device("meta"):
                    model = TaperedLMForCausalLM(TaperedLMConfig(arch=arch, schedule=kind))
                audit = audit_model(model)
                self.assertEqual(audit["params"], n)
                self.assertEqual(audit["flops_6nd"], expected)
                self.assertLessEqual(expected, 2.94e17)
                self.assertEqual(audit["matmul"], audit["uniform_matmul"])
                totals = {k: v for k, v in audit.items() if k != "layers"}
                if reference is None:
                    reference = totals
                self.assertEqual(totals, reference)
                if arch == "tlm_gated":
                    self.assertEqual(audit["breakdown"]["g_proj"], 16 * 640 * 640)
                    self.assertEqual(model.config.intermediate_size, 1984)

    def test_attention_pairs(self):
        rows = np.array([[8, 1, 8, 1, 8, 3], [1, 2, 3, 4, 5, 1]])
        self.assertEqual(document_pairs(rows), 7 + 15)
        model = TaperedLMForCausalLM(tiny(max_position_embeddings=5))
        audit = audit_model(model, 10, 22)
        self.assertEqual(audit["matmul_plus_allowed_attention"] - audit["matmul"], 4 * 12 * 32 * 22)


class Models(unittest.TestCase):
    def test_mask_and_positions(self):
        ids = torch.tensor([[9, 2, 1, 1, 4, 5, 6, 1]])
        valid = torch.tensor([[0, 1, 1, 1, 1, 0, 1, 0]])
        pos, allow = positions_and_mask(ids, valid, 1)
        self.assertEqual(pos[valid.bool()].tolist(), [0, 0, 0, 1, 2])
        self.assertEqual(allow[0, 0, 6].tolist(), [False, False, False, True, True, False, True, False])
        self.assertEqual(allow[0, 0, 2].sum(), 1)
        self.assertEqual(allow[0, 0, 4].sum(), 2)

    @torch.no_grad()
    def test_packed_matches_prefix_and_no_future(self):
        model = TaperedLMForCausalLM(tiny(use_value_residual=True, use_x0_residual=True))
        packed = torch.tensor([[10, 6, 3, 4, 1, 8, 11, 12]])
        y = model(packed).logits
        torch.testing.assert_close(y[:, 4:], model(packed[:, 4:]).logits)
        packed[:, 7] = 16
        torch.testing.assert_close(y[:, :-1], model(packed).logits[:, :-1])

    @torch.no_grad()
    def test_padding_both_sides(self):
        for arch in ("baseline", "tlm_gated"):
            model = TaperedLMForCausalLM(tiny(arch))
            ids = torch.tensor([[1, 1, 9, 7, 1], [1, 9, 7, 1, 1]])
            mask = torch.tensor([[0, 1, 1, 1, 0], [1, 1, 1, 0, 0]])
            actual = model(ids, attention_mask=mask).logits
            self.assertTrue(torch.isfinite(actual).all())
            exp = model(ids[1:, :3]).logits
            torch.testing.assert_close(actual[mask.bool()].view(2, 3, -1), exp.expand(2, -1, -1))

    def test_gradients_and_blends(self):
        ids = torch.randint(2, 128, (2, 7))
        model = TaperedLMForCausalLM(tiny(use_x0_residual=True, use_value_residual=True))
        out = model(ids, labels=ids)
        torch.testing.assert_close(out.loss, F.cross_entropy(out.logits[:, :-1].flatten(0, 1),
                                                            ids[:, 1:].reshape(-1)))
        out.loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all() and p.grad.abs().sum() > 0, name)
        with torch.no_grad():
            model.blocks[1].x0_mix.fill_(0.5)
            model.blocks[1].v0_mix.fill_(0.5)
        self.assertFalse(torch.allclose(model(ids).logits, out.logits))

    def test_hf_roundtrip_and_lm_eval(self):
        from lm_eval.models.huggingface import HFLM
        for arch in ("baseline", "tlm_gated"):
            with tempfile.TemporaryDirectory() as d:
                m = TaperedLMForCausalLM(tiny(arch, vocab=16384))
                export_hf_checkpoint(m, TOKENIZER, d)
                self.assertTrue((Path(d) / "model.safetensors").exists())
                self.assertEqual((Path(d) / "tokenizer.json").read_bytes(), TOKENIZER.read_bytes())
                tok = AutoTokenizer.from_pretrained(d)
                self.assertEqual((len(tok), tok.bos_token_id, tok.eos_token_id), (16384, 0, 1))
                loaded = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
                self.assertFalse(loaded.config.use_cache)
                self.assertTrue(loaded.config.tie_word_embeddings)
                x = torch.tensor([[1, 34, 55, 1, 36]])
                torch.testing.assert_close(m(x).logits, loaded(x).logits, rtol=0, atol=0)
                hf = HFLM(pretrained=d, trust_remote_code=True, prefix_token_id=1,
                          device="cpu", batch_size=1)
                self.assertEqual((hf.prefix_token_id, hf.max_length), (1, 1000))
                torch.testing.assert_close(hf._model_call(x), m(x).logits)


class Optimization(unittest.TestCase):
    def test_adam_and_schedules(self):
        spec = importlib.util.spec_from_file_location("ref_train", ROOT / "baseline/train.py")
        ref = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"model": sys.modules["baseline.model"]}):
            spec.loader.exec_module(ref)
        for total in (1, 2, 100, 3906):
            for i in range(total):
                self.assertEqual(lr_at(i, total), ref.lr_at(i, total))
        self.assertEqual(lr_at(0, 100, 1, "wsd_sqrt"), 0.5)
        self.assertEqual(lr_at(80, 100, 1, "wsd_sqrt"), 1)
        self.assertAlmostEqual(lr_at(90, 100, 1, "wsd_sqrt"), 1 - 0.95 * math.sqrt(10 / 19))
        self.assertEqual(lr_at(99, 100, 1, "wsd_sqrt"), 0.05)
        for group in build_adamw(TaperedLMForCausalLM(tiny("baseline"))).param_groups:
            self.assertEqual(group["betas"], (0.9, 0.95))
            self.assertFalse(group["fused"])
            for p in group["params"]:
                self.assertEqual(group["weight_decay"], 0.1 if p.ndim >= 2 else 0)

    def test_muon_split_and_state(self):
        m = TaperedLMForCausalLM(tiny())
        opt = build_muon_adamw(m)
        matrices = {id(p) for p in opt.muon.param_groups[0]["params"]}
        for name, p in m.named_parameters():
            self.assertEqual(id(p) in matrices, p.ndim == 2 and name != "emb.weight" and
                             not name.endswith(".g_proj.weight"))
        self.assertEqual(sum(len(g["params"]) for g in opt.param_groups), len(list(m.parameters())))
        x = torch.randint(1, 128, (2, 8))
        m(x, labels=x).loss.backward()
        opt.step()
        clone = build_muon_adamw(m)
        clone.load_state_dict(opt.state_dict())
        self.assertEqual(len(opt.muon.state), len(clone.muon.state))
        self.assertEqual(len(opt.adamw.state), len(clone.adamw.state))
        self.assertTrue(all(torch.isfinite(p).all() for p in m.parameters()))
        a = torch.randn(32, 64)
        torch.testing.assert_close(orthogonalize(a), orthogonalize(a.T).T)
        torch.testing.assert_close(orthogonalize(a * 0), a * 0)


class Diagnostic(unittest.TestCase):
    def test_validation_excludes_continuations(self):
        rows = np.array([[7, 8, 1, 2, 3], [3, 5, 6, 8, 1], [1, 4, 9, 0, 7]])
        ids, mask = validation_batch(rows)
        self.assertEqual(ids[mask].tolist(), [1, 2, 1, 4, 9, 0])

    def test_novelty(self):
        self.assertAlmostEqual(interior_pearson([100, 1, 2, 3, -100]), 1)
        self.assertAlmostEqual(interior_pearson([-100, 3, 2, 1, 100]), -1)
        self.assertIsNone(interior_pearson([1, 1, 1, 1]))
        m = TaperedLMForCausalLM(tiny())
        x = torch.randint(1, 128, (3, 9))
        mask = torch.ones_like(x)
        mask[-1, 4:] = 0
        result = measure_novelty(m, x, mask, batch_size=2)
        self.assertTrue(m.training)
        self.assertEqual(result["tokens"], 22)
        before, after, mlp = [], [], []
        def capture(module, args, out):
            before.append(args[0])
            after.append(out[0])
            mlp.append(out[2])

        for b in m.blocks:
            b.register_forward_hook(capture)
        m(x, attention_mask=mask)
        for i in range(4):
            for key, update in (("rho_block", after[i] - before[i]), ("rho_mlp", mlp[i])):
                expected = F.cosine_similarity(update, before[i], dim=-1)[mask.bool()].mean().item()
                self.assertAlmostEqual(result[key][i], expected, places=5)


class Trainer(unittest.TestCase):
    def test_presets_and_cuts(self):
        for preset, (arch, schedule) in train.PRESETS.items():
            args = train.parse_args(["--preset", preset])
            cfg = train.model_config(args)
            self.assertEqual((cfg.arch, cfg.schedule), (arch, schedule))
        self.assertEqual(list(train.checkpoint_steps(3906).values()), [391, 976, 1953, 2930, 3906])
        self.assertEqual(len(train.checkpoint_steps(2)), 5)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            train.parse_args(["--pasos", "3907"])
        with self.assertRaises(ValueError):
            load_rows(stop=ROWS + 1)
        with self.assertRaises(ValueError):
            get_shard(TOKENIZER)

    def test_short_run_and_resume(self):
        shard = local_shard()
        if shard is None:
            self.skipTest("Set TLM_SHARD for integration with the verified training parquet")
        with tempfile.TemporaryDirectory() as d, patch.object(train, "model_config",
                side_effect=lambda args: tiny(vocab=16384)), contextlib.redirect_stdout(io.StringIO()):
            args = ["--preset", "tlm_gated_16l", "--device", "cpu", "--pasos", "2",
                    "--batch", "2", "--microbatch", "1", "--no-compile",
                    "--data-path", str(shard), "--salida", d]
            out = Path(d)
            def interrupt(model, tok, dest):
                if dest.name == "ck_075":
                    raise InterruptedError()
                export_hf_checkpoint(model, tok, dest)

            with patch.object(train, "export_hf_checkpoint", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    train.main(args)
            self.assertEqual(torch.load(out / "resume.pt", weights_only=True)["step"], 1)
            summary = train.main(args)
            self.assertEqual(summary["tokens"], 4000)
            self.assertEqual(summary["filas_repetidas"], 0)
            for name in train.checkpoint_steps(2):
                self.assertTrue((out / name / "model.safetensors").exists())
            self.assertEqual(json.loads((out / "flops_audit.json").read_text())["flops_6nd"],
                             summary["flops_6nd"])
            self.assertEqual(len((out / "log.jsonl").read_text().splitlines()), 2)
            self.assertEqual(train.main(args), summary)
            with self.assertRaises(ValueError):
                train.main(args + ["--semilla", "7"])
            self.assertEqual(load_rows(shard, VAL_START).shape, (32, 1001))


def small_moe(**kwargs):
    return tiny("tlm_moe", moe_mean_experts=4, moe_expert_dim=32, moe_shared_dim=32, **kwargs)


class ModernArchitecture(unittest.TestCase):
    def test_counts_reverse_and_validation(self):
        from tlm.schedules import compute_tapered_counts
        for kind in SCHEDULES:
            counts = compute_tapered_counts(16, 16, kind)
            self.assertEqual(counts, compute_tapered_widths(16, 16, kind, align=1))
            self.assertEqual(sum(counts), 256)
            self.assertEqual(counts[::-1], compute_tapered_counts(16, 16, kind, reverse=True))
        widths = compute_tapered_widths(6, 64, "cosine", 0.5, 1.5, reverse=True)
        validate_widths(widths, 6, 64, reverse=True)
        with self.assertRaises(ValueError):
            validate_widths(widths, 6, 64)
        for kwargs in (dict(moe_top_k=3), dict(moe_top_k=0), dict(moe_router_act="relu"),
                       dict(moe_expert_counts=[4] * 4), dict(moe_expert_dims=[16] * 4)):
            with self.assertRaises(ValueError):
                small_moe(**kwargs)

    def test_presets_and_budgets(self):
        for arch, total, active, flops in (
            ("tlm_v2", 97_712_798, 97_712_798, 293_119_633_142_784_000),
            ("tlm_moe", 371_161_758, 95_910_558, 287_713_259_172_864_000),
        ):
            for suffix in ("", "_uniform"):
                args = train.parse_args(["--preset", arch + "_16l" + suffix])
                self.assertEqual(args.optimizer, "normuon_mup")
                cfg = train.model_config(args)
                if arch == "tlm_moe":
                    counts = cfg.moe_expert_counts
                    self.assertEqual(sum(counts), 256)
                    self.assertEqual(counts if suffix else counts[::15], [16] * 16 if suffix else [24, 8])
                with torch.device("meta"):
                    model = TaperedLMForCausalLM(cfg)
                a = audit_model(model)
                self.assertEqual((a["params"], a["active_params"], a["flops_6nd"]), (total, active, flops))
                self.assertLessEqual(flops, 3e17)
                self.assertEqual(a["matmul"], a["uniform_matmul"])
                self.assertEqual(a["layers"][0]["projections"]["canon"], 6 * 640 * 4 * a["tokens"])

    def test_controls_and_optimizer_overrides(self):
        args = train.parse_args(["--preset", "tlm_moe_16l", "--moe-mean-experts", "8",
                                 "--moe-top-k", "1", "--moe-expert-dim", "320", "--moe-shared-dim", "480",
                                 "--moe-count-start", "1.25", "--moe-count-end", "0.75",
                                 "--moe-aux-loss-coef", "0", "--moe-bias-lr", "0.002", "--no-canon-conv",
                                 "--use-unet-skip", "--lr", "0.01", "--adam-lr", "0.004",
                                 "--aux-lr", "0.002", "--weight-decay", "0.02"])
        cfg = train.model_config(args)
        self.assertEqual(cfg.moe_expert_counts[::15], [10, 6])
        self.assertEqual((cfg.moe_aux_loss_coef, cfg.moe_bias_lr), (0, 0.002))
        with torch.device("meta"):
            model = TaperedLMForCausalLM(cfg)
        self.assertIsNone(model.blocks[0].canon)
        self.assertEqual(audit_model(model)["breakdown"]["skip_scale"], 8)
        opt = train.OPTIMIZERS[args.optimizer](model, **train.optimizer_options(args))
        self.assertEqual([g["peak"] for g in opt.param_groups], [0.01, 0.004, 0.002])
        self.assertEqual([g["weight_decay"] for g in opt.param_groups], [0.02, 0, 0])

    def test_width_budget_and_joint_taper(self):
        for count in ("uniform", "cosine"):
            args = train.parse_args(["--preset", "tlm_moe_16l", "--moe-count-schedule", count,
                                     "--moe-width-schedule", "cosine", "--moe-width-start", "1.5",
                                     "--moe-width-end", "0.5"])
            cfg = train.model_config(args)
            self.assertEqual(cfg.moe_expert_dims[::15], [960, 320])
            self.assertEqual(cfg.moe_expert_dims, cfg.moe_shared_dims)
            with torch.device("meta"):
                model = TaperedLMForCausalLM(cfg)
            audit = audit_model(model)
            self.assertEqual(audit["active_params"], 95_910_558)
            self.assertEqual(audit["matmul"], 287_643_669_626_880_000)
            self.assertEqual(audit["uniform_params"], 371_161_758)
            self.assertEqual(audit["params"] == audit["uniform_params"], count == "uniform")

    @torch.no_grad()
    def test_document_reset_causality_and_skips(self):
        ids = torch.tensor([[10, 6, 3, 4, 1, 8, 11, 12]])
        for cfg in (tiny("tlm_v2", use_unet_skip=True), small_moe(use_unet_skip=True)):
            model = TaperedLMForCausalLM(cfg).eval()
            self.assertFalse(hasattr(model.blocks[0], "qkv"))
            for i, block in enumerate(model.blocks):
                self.assertEqual(block.canon.weight.count_nonzero(), 0)
                # Exercise every tap and residual, including nonzero long skips.
                block.canon.weight.uniform_(-0.5, 0.5)
                if i:
                    self.assertEqual(block.x0_scale.item(), 0)
                    self.assertEqual(block.v0_logit.item(), -2)
                    block.x0_scale.fill_(0.1)
                if i >= 2:
                    block.skip_scale.fill_(0.2)
            y = model(ids).logits
            torch.testing.assert_close(y[:, 4:], model(ids[:, 4:]).logits)
            torch.testing.assert_close(y[:, :2], model(ids[:, :2]).logits)
            mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
            torch.testing.assert_close(y[:, 4:], model(ids, attention_mask=mask).logits[:, 4:])
            novelty = measure_novelty(model, ids, mask)
            self.assertEqual(novelty["tokens"], 4)
            self.assertTrue(all(math.isfinite(x) for x in novelty["rho_block"] + novelty["rho_mlp"]))

    def test_moe_loss_and_accumulated_bias(self):
        ids = torch.tensor([[1, 3, 9, 7, 6], [1, 2, 8, 5, 4]])
        for act, coef in (("softmax", 0.0), ("sigmoid", 0.005)):
            model = TaperedLMForCausalLM(small_moe(moe_router_act=act, moe_aux_loss_coef=coef))
            block = model.blocks[0]
            block.router_bias[:2].fill_(2)
            before = block.router_bias.clone()
            for chunk in ids.split(1):
                out = model(chunk, labels=chunk)
                ce = F.cross_entropy(out.logits[:, :-1].flatten(0, 1), chunk[:, 1:].flatten())
                torch.testing.assert_close(out.ce_loss, ce)
                self.assertTrue(torch.isfinite(out.aux_loss))
                torch.testing.assert_close(out.loss, ce + coef * out.aux_loss)
                out.loss.backward()
            self.assertTrue(torch.equal(block.router_bias, before))
            self.assertEqual(block.router_counts.tolist(), [10, 10, 0, 0, 0, 0])
            self.assertTrue(block.router.weight.grad.abs().sum() > 0)
            model.update_router_biases()
            expected = before + 0.005 * torch.tensor([-1, -1, 1, 1, 1, 1])
            torch.testing.assert_close(block.router_bias, expected)
            self.assertEqual(block.router_counts.sum(), 0)
            out = model.eval()(ids, labels=ids)
            self.assertEqual(list(out.keys()), ["loss", "logits"])
            torch.testing.assert_close(out.loss, F.cross_entropy(out.logits[:, :-1].flatten(0, 1),
                                                                ids[:, 1:].flatten()))
            model.update_router_biases()
            torch.testing.assert_close(block.router_bias, expected)
            self.assertEqual(block.router_counts.sum(), 0)

    def test_sorted_dispatch_reference(self):
        for dtype in (torch.float32, torch.bfloat16):
            block = TaperedLMForCausalLM(small_moe()).to(dtype).blocks[0]
            z = torch.randn(1, 3, 32, dtype=dtype, requires_grad=True)
            indices = torch.tensor([[[3, 1], [1, 4], [4, 3]]])
            weights = torch.tensor([[[0.6, 0.4], [0.8, 0.2], [0.5, 0.5]]])
            counts = torch.bincount(indices.flatten(), minlength=6)
            y = block._run_routed_experts(z, indices, weights, counts)
            dense = torch.stack([F.linear(F.silu(F.linear(z, g)) * F.linear(z, u), d)
                                 for g, u, d in zip(block.w_gate, block.w_up, block.w_down)], dim=2)
            mix = torch.zeros(1, 3, 6).scatter_(2, indices, weights)
            torch.testing.assert_close(y, (dense * mix.to(dtype).unsqueeze(-1)).sum(2))
            y.float().sum().backward()
            self.assertTrue(z.grad.isfinite().all())

    def test_grouped_padding_and_gradients(self):
        from tlm.modeling_tlm import _grouped_swiglu, _sorted_swiglu
        sizes = [17, 0, 3, 32, 0, 1]
        args = [torch.randn(*shape, dtype=torch.float64, requires_grad=True) for shape in
                [(sum(sizes), 32), (6, 16, 32), (6, 16, 32), (6, 32, 16)]]
        x, *bank = args
        ref = _sorted_swiglu(x, sizes, *bank)

        def grouped(t, w, offs):
            self.assertTrue((offs % 16 == 0).all())
            self.assertEqual(offs.dtype, torch.int32)
            self.assertEqual(offs[-1], len(t))
            chunks = torch.tensor_split(t, offs[:-1].long())
            return torch.cat([a @ b for a, b in zip(chunks, w)])

        with patch.object(torch, "_grouped_mm", grouped, create=True):
            actual = _grouped_swiglu(x, torch.tensor(sizes), *bank)
        torch.testing.assert_close(actual, ref)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), args),
                                   torch.autograd.grad(ref.sum(), args))

    @torch.no_grad()
    def test_modern_hf_roundtrip(self):
        from lm_eval.models.huggingface import HFLM
        ids = torch.tensor([[1, 34, 55, 1, 36]])
        for cfg in (tiny("tlm_v2", vocab=16384, reverse=True), small_moe(vocab=16384)):
            with tempfile.TemporaryDirectory() as d:
                model = TaperedLMForCausalLM(cfg).eval()
                if cfg.arch == "tlm_moe":
                    model.blocks[0].router_bias[0] = 0.5
                export_hf_checkpoint(model, TOKENIZER, d)
                loaded = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
                self.assertEqual(model.state_dict().keys(), loaded.state_dict().keys())
                torch.testing.assert_close(loaded(ids).logits, model(ids).logits, rtol=1e-6, atol=1e-6)
                self.assertEqual(measure_novelty(loaded, ids)["tokens"], 5)
                hf = HFLM(pretrained=d, trust_remote_code=True, prefix_token_id=1,
                          device="cpu", batch_size=1)
                torch.testing.assert_close(hf._model_call(ids), model(ids).logits)


class ModernOptimizer(unittest.TestCase):
    def test_normuon_scaling_and_routing(self):
        from tlm.optim import build_normuon_adamw
        for cfg in (tiny("tlm_v2"), small_moe()):
            model = TaperedLMForCausalLM(cfg)
            opt = build_normuon_adamw(model, weight_decay=0)
            self.assertEqual([g["lr"] for g in opt.param_groups], [0.02, 0.006, 0.003])
            groups = {id(p): i for i, g in enumerate(opt.param_groups) for p in g["params"]}
            for name, p in model.named_parameters():
                aux = p.ndim < 2 or name.endswith((".canon.weight", ".router.weight"))
                self.assertEqual(groups[id(p)], 1 if name == "emb.weight" else 2 if aux else 0)
            block = model.blocks[0]
            params = ((block.w_gate, block.w_down) if block.moe else
                      (block.gate_proj.weight, block.down_proj.weight))
            for p in params:
                p.data.zero_()
                p.grad = torch.randn_like(p)
            opt.step()
            for p in params:
                ortho = orthogonalize(p.grad.lerp(p.grad * 0.05, 0.95))
                expected_norm = ortho.norm(dim=(-2, -1)) * (0.02 * math.sqrt(p.size(-2) / p.size(-1)))
                torch.testing.assert_close(p.norm(dim=(-2, -1)), expected_norm)
                variance = opt.muon.state[p]["variance"]
                torch.testing.assert_close(variance, 0.05 * ortho.square().mean(-1, keepdim=True))

    def test_independent_expert_steps(self):
        from tlm.optim import NorMuon
        bank = torch.nn.Parameter(torch.randn(4, 24, 16))
        slices = [torch.nn.Parameter(x.detach().clone()) for x in bank]
        opt = NorMuon([bank, *slices])
        for _ in range(2):
            bank.grad = torch.randn_like(bank)
            bank.grad[1].zero_()
            for x, g in zip(slices, bank.grad):
                x.grad = g
            opt.step()
            torch.testing.assert_close(bank, torch.stack(slices), rtol=1e-5, atol=1e-6)

    def test_ema_export_resume(self):
        from safetensors.torch import load_file
        shard = local_shard()
        if shard is None:
            self.skipTest("Set TLM_SHARD to exercise trainer resume")
        rows = load_rows(shard, stop=3)
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(train, "load_rows", return_value=rows), \
                patch.object(train, "model_config", side_effect=lambda args: small_moe(vocab=16384)):
            args = ["--preset", "tlm_moe_16l", "--device", "cpu", "--pasos", "3", "--ema-decay", "0.9",
                    "--batch", "1", "--microbatch", "1", "--no-compile", "--salida"]
            full, resumed = Path(d) / "full", Path(d) / "resumed"
            summary = train.main(args + [str(full)])
            self.assertGreater(summary["parametros"], summary["parametros_activos"])
            self.assertEqual(summary["flops_6nd"], 6 * 3000 * summary["parametros_activos"])

            def interrupt(model, tok, dest, **kwargs):
                if dest.name == "ck_100":
                    raise InterruptedError()
                export_hf_checkpoint(model, tok, dest, **kwargs)

            with patch.object(train, "export_hf_checkpoint", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    train.main(args + [str(resumed)])
            train.main(args + [str(resumed)])
            a, b = [torch.load(out / "resume.pt", weights_only=True) for out in (full, resumed)]
            for key in ("model", "ema", "opt"):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            saved = load_file(resumed / "ck_100/model.safetensors")
            self.assertFalse(torch.equal(b["model"]["emb.weight"], b["ema"]["emb.weight"]))
            for name, value in b["model"].items():
                self.assertTrue(torch.equal(saved[name], b["ema"].get(name, value)))
            log = [json.loads(x) for x in (resumed / "log.jsonl").read_text().splitlines()]
            self.assertEqual(len(log), 3)
            self.assertTrue(all(math.isfinite(x["aux_loss"]) for x in log))


if __name__ == "__main__":
    unittest.main()
