"""Run python test_integrity.py to include all four real 1,000-token CPU probes.

Adapted from Iznardo, alberti-v3 (CervantesLabs/parametro-golfo PR #159).
"""
from __future__ import annotations

import gc
import json
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import modeling_latentmoe as model
import train_latentmoe as train
from flops_audit import MINIGOLFO_CAP, audit_flops, count_model_params
from optim_latentmoe import AdEMAMixOptim, NorMuonV4Optim

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "leaderboard"))
import verificar

torch.set_num_threads(min(4, torch.get_num_threads()))


def small(latent=32, norm=False, k=3, stable=False):
    cfg = model.make_preset_config("alberti_v3")
    cfg.update(dict(
        vocab_size=256, hidden_size=96, num_hidden_layers=2, moe_layers=(0, 1),
        attn_dim=64, head_dim=16, num_kv_heads=2, pointer=32,
        lex_v4_buckets=257, lex_v4_dim=8, lex_ple_rank=16,
        ffn_act=("situglu" if stable else "splinekan7"),
        moe_experts=8, moe_topk=k, moe_latent_dim=latent, moe_latent_norm=norm,
        moe_latent_up_norm=stable, moe_quantile_balance=stable,
        moe_shared_dim=96 if stable else 128, moe_expert_dim=48 if stable else 64,
        moe_shared_spline=not stable, moe_bias_balance=not stable,
        moe_aux_with_bias=not stable, moe_aux_weight=(0.0 if stable else 0.005),
        moe_weighted_balance=not stable, max_position_embeddings=64,
    ))
    return model.LatentMoEForCausalLM(cfg)


def optimizer(net, preset="latentmoe_a4"):
    args = train.build_parser().parse_args(["--preset", preset, "--out", "unused"])
    return train.build_optimizer_for_preset(preset, net, args)[0]


class Integrity(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)

    @torch.no_grad()
    def test_causality_eos_padding_and_nll(self):
        for latent, norm, stable in ((0, False, False), (32, False, False), (32, True, False), (32, False, True)):
            with self.subTest(latent=latent, norm=norm, stable=stable):
                net = small(latent, norm, stable=stable).eval()
                # Exercise initially zero residuals and learned suffix gates.
                for p in (net.lag, net.lag2, net.rosa_scale, net.rosa_mid_scale,
                          net.ptr_lex_bias_h, net.ptr_freq_scale, net.suf_v4_gate.weight):
                    p.normal_(std=0.1)
                for layer in net.layers:
                    layer.canon_c.weight[1:].normal_(std=0.1)
                ids = torch.randint(2, 256, (2, 40))
                ids[:, 16] = 1
                repeated = torch.tensor([[2, 3, 4, 5, 6, 7] * 3 + [1, 1] + [2, 3, 4, 5, 6, 7] * 4 + [2, 3, 80]])
                for x, boundary in ((ids, 16), (repeated, 18)):
                    lp = net(x).logits
                    changed = x.clone()
                    changed[:, :boundary] = torch.randint_like(x[:, :boundary], 2, 256)
                    torch.testing.assert_close(net(changed).logits[:, boundary:], lp[:, boundary:], atol=1e-5, rtol=0)
                    for end in (1, 13, boundary + 2, x.size(1) - 3):
                        changed = x.clone()
                        changed[:, end:] = torch.randint_like(x[:, end:], 2, 256)
                        torch.testing.assert_close(net(changed).logits[:, :end], lp[:, :end], atol=1e-5, rtol=0)
                    padded = torch.randint(2, 256, (4, 64))
                    padded[0] = F.pad(x[0], (0, 64 - x.size(1)))
                    torch.testing.assert_close(net(padded).logits[0, :x.size(1)], lp[0], atol=1e-5, rtol=0)
                    _, nll = net.objective(x[:, :-1], x[:, 1:])
                    expected = -lp[:, :-1].log_softmax(-1).gather(-1, x[:, 1:, None]).squeeze(-1)
                    torch.testing.assert_close(nll, expected, atol=1e-5, rtol=0)
                    torch.testing.assert_close(net(x, labels=x).loss, nll.mean(), atol=1e-5, rtol=0)
                for length in (1, 2, 63, 64):
                    pred = net(torch.randint(2, 256, (1, length))).logits
                    self.assertEqual(pred.shape, (1, length, 256))
                    self.assertTrue(pred.isfinite().all())

    @torch.no_grad()
    def test_cpu_dispatch_against_equation(self):
        for latent, norm, k, stable in (
            (0, False, 3, False),
            (32, False, 3, False),
            (32, True, 3, False),
            (32, False, 1, False),
            (32, False, 3, True),
        ):
            layer = small(latent, norm, k, stable=stable).eval().layers[0]
            z = torch.randn(2, 7, 96)
            layer.router_bias[:2] = -100  # force empty groups
            scores = layer.router(z)
            if stable:
                s_sig = scores.sigmoid()
                idx = (s_sig + layer.router_bias).topk(k).indices
                raw_sig = s_sig.gather(-1, idx)
                gates = raw_sig / raw_sig.sum(-1, keepdim=True).clamp_min(1e-6)
            else:
                idx = (scores + layer.router_bias).topk(k).indices
                gates = scores.gather(-1, idx).sigmoid()
                gates = gates / gates.sum(-1, keepdim=True) if k > 1 else 2 * gates
            r = layer.latent_down(z) if latent else z
            if norm:
                r = model.rms_norm(r)
            if stable:
                experts = torch.stack([
                    down(model.apply_situ_glu(up(r), layer.situglu_beta1, layer.situglu_beta2))
                    for up, down in zip(layer.expand, layer.reduce)
                ], dim=2)
            else:
                experts = torch.stack([
                    down(model.apply_spline_kan(up(r), layer.moe_spline_coeff))
                    for up, down in zip(layer.expand, layer.reduce)
                ], dim=2)
            selected = experts.gather(2, idx[..., None].expand(-1, -1, -1, r.shape[-1]))
            expected = (gates[..., None] * selected).sum(2)
            if latent:
                if stable:
                    expected = model.rms_norm(expected)
                expected = layer.latent_up(expected)
            actual, _ = layer._route_moe(z)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_quantile_balancing_and_optimizer(self):
        net = small(32, stable=True).train()
        opt = optimizer(net, "stable_latentmoe_a4_mini")
        layer = net.layers[0]
        ids = torch.randint(2, 256, (4, 33))
        for step in range(3):
            net.zero_grad(set_to_none=True)
            loss, _ = net.objective(ids[:, :-1], ids[:, 1:])
            self.assertIsNotNone(layer._last_qbias)
            self.assertEqual(layer._last_qcount, 1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step(step, 10)
            bias_before = layer.router_bias.clone()
            net.update_router_biases(0.005)
            self.assertIsNone(layer._last_qbias)
            self.assertEqual(layer._last_qcount, 0)
            self.assertTrue(layer.router_bias.isfinite().all())
            self.assertFalse(torch.equal(bias_before, layer.router_bias))

    def test_weighted_router_and_optimizer(self):
        for latent in (0, 32):
            net = small(latent).train()
            opt = optimizer(net)
            self.assertIsInstance(opt, NorMuonV4Optim)
            self.assertIsInstance(opt.ademamix, AdEMAMixOptim)
            layer = net.layers[0]
            watched = [layer.router.weight, layer.shared_ffn.up.weight, net.tokens.weight]
            if latent:
                watched.extend([layer.latent_down.weight, layer.latent_up.weight])
            original = [p.detach().clone() for p in watched]
            weights = torch.tensor([0.25, 0.5, 1.0, 2.25])
            ids = torch.randint(2, 256, (4, 33))
            for step in range(3):
                net.zero_grad(set_to_none=True)
                scores = []
                hook = layer.router.register_forward_hook(lambda m, x, y: scores.append(y.detach()))
                loss, _ = net.objective(ids[:, :-1], ids[:, 1:], row_weights=weights,
                                        router_row_weights=weights, global_rw_norm=True)
                hook.remove()
                selected = (scores[0] + layer.router_bias).topk(3).indices
                expected = (F.one_hot(selected, 8).sum(1) * weights.repeat_interleave(32)[:, None]).sum(0)
                torch.testing.assert_close(layer._last_load, expected)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step(step, 10)
                bias = layer.router_bias.clone()
                net.update_router_biases(0.005)
                torch.testing.assert_close(layer.router_bias - bias, 0.005 * (expected.mean() - expected).sign())
                self.assertIsNone(layer._last_load)
            for before, after in zip(original, watched):
                self.assertFalse(torch.equal(before, after))
                self.assertTrue(after.isfinite().all())
            self.assertEqual(opt.ademamix.step_count, 3)

    def test_hf_export_and_verifier(self):
        for latent, stable in ((0, False), (32, False), (32, True)):
            with tempfile.TemporaryDirectory() as tmp:
                net = small(latent, norm=(bool(latent) and not stable), stable=stable).eval()
                tok = train.ensure_tokenizer(Path(tmp))
                dst = Path(tmp) / "ck_100"
                train.save_hf_checkpoint(net, net.state_dict(), tok, dst)
                self.assertTrue(verificar.preparar_modelo(dst, codigo_revisado=True))
                self.assertEqual(verificar.contar_parametros(dst), sum(t.numel() for t in net.state_dict().values()))
                tokenizer = AutoTokenizer.from_pretrained(dst, local_files_only=True)
                self.assertEqual(tokenizer.eos_token_id, 1)
                reloaded = AutoModelForCausalLM.from_pretrained(dst, trust_remote_code=True, local_files_only=True)
                self.assertEqual(reloaded.config.moe_latent_dim, latent)
                self.assertEqual(reloaded.config.moe_latent_norm, bool(latent) and not stable)
                self.assertEqual(reloaded.config.moe_latent_up_norm, stable)
                self.assertEqual(reloaded.config.moe_quantile_balance, stable)
                x = torch.randint(2, 256, (2, 32))
                with torch.no_grad():
                    torch.testing.assert_close(net(x).logits, reloaded(x).logits, atol=0, rtol=0)

    def test_trainer_cuts_and_ema(self):
        # Exercise the actual trainer on a miniature local prefix, including
        # gradient accumulation, EMA, lexical tables, and all HF cut paths.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            cfg = small().config
            cfg.vocab_size = 16384
            data = (np.random.default_rng(42).integers(2, 16384, (20, 17), dtype=np.uint16),
                    np.arange(20) % 4, np.arange(20) % 2)
            args = train.build_parser().parse_args([
                "--preset", "latentmoe_a4", "--batch", "2", "--micro", "1",
                "--max-rows", "20", "--out", str(out), "--cache-dir", tmp,
            ])
            with (patch.object(train, "SEQ_LEN", 16), patch.object(train, "open_prefix", return_value=data),
                  patch.object(train, "make_preset_config", return_value=cfg),
                  patch.object(torch.cuda, "is_available", return_value=False),
                  contextlib.redirect_stdout(io.StringIO())):
                summary = train.run_training(args)
            self.assertTrue(summary["use_ema"])
            self.assertEqual(summary["tokens"], 320)
            for pct in (10, 25, 50, 75, 100):
                dst = out / f"ck_{pct:03d}"
                self.assertTrue((dst / "modeling_latentmoe.py").is_file())
                self.assertTrue(verificar.preparar_modelo(dst, codigo_revisado=True))

    def compare_grouped_mm(self, device):
        for latent in (0, 32):
            layer = small(latent).to(device).eval().layers[0]
            layer.router_bias[:2] = -100
            x = torch.randn(4, 64, 96, device=device, requires_grad=True)
            with patch.object(model, "_grouped_mm_fn", return_value=None), torch.autocast(device, torch.bfloat16):
                reference = layer._route_moe(x)[0]
            # CPU dispatch normally selects the fallback. Force the actual
            # grouped kernel here on torch builds that implement it for CPU.
            enable = (patch.object(model, "_grouped_mm_available", return_value=True)
                      if device == "cpu" else contextlib.nullcontext())
            grouped = Mock(wraps=model._grouped_mm_fn())
            with patch.object(model, "_grouped_mm_fn", return_value=grouped), enable:
                with torch.autocast(device, torch.bfloat16):
                    actual = layer._route_moe(x)[0]
                self.assertEqual(grouped.call_count, 2)
            torch.testing.assert_close(actual.float(), reference.float(), atol=1e-3, rtol=0.03)
            upstream = torch.randn_like(reference)
            params = [x, layer.expand[3].weight, layer.reduce[3].weight]
            if latent:
                params.extend((layer.latent_down.weight, layer.latent_up.weight))
            ga = torch.autograd.grad(actual, params, upstream)
            gr = torch.autograd.grad(reference, params, upstream)
            for a, b in zip(ga, gr):
                self.assertLess((a - b).norm().item(), 0.04 * b.norm().item() + 1e-6)

    @unittest.skipUnless(hasattr(F, "grouped_mm"), "no F.grouped_mm")
    def test_grouped_mm_cpu_bf16(self):
        try:
            self.compare_grouped_mm("cpu")
        except NotImplementedError:
            self.skipTest("torch has no CPU grouped_mm kernel")

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9
                         and model._grouped_mm_fn(), "requires CUDA SM90+ and grouped_mm")
    def test_grouped_mm_cuda_bf16(self):
        self.compare_grouped_mm("cuda")


class Minigolfo(unittest.TestCase):
    def test_all_presets(self):
        self.assertEqual(
            set(model.PRESETS),
            {
                "alberti_v3",
                "latentmoe_a4",
                "latentmoe_a25",
                "latentmoe_a2",
                "alberti_mini",
                "latentmoe_a4_mini",
                "stable_latentmoe_a4_mini",
            },
        )
        for name in model.PRESETS:
            with self.subTest(preset=name):
                self.audit(name)
            gc.collect()

    def audit(self, name):
        torch.manual_seed(101)
        cfg = model.make_preset_config(name)
        net = model.LatentMoEForCausalLM(cfg)
        batch = 80 if name.endswith("_mini") else 50
        steps = 500_000 // batch
        opt = optimizer(net, name)
        r, n, k, m, shared, d, layers, attn_dim, kv_heads, *_ = model.PRESETS[name]
        is_glu = cfg.ffn_act == "situglu"
        exp_mult = 3 if is_glu else 2
        self.assertTrue(all(v % 16 == 0 for v in (r, m, shared)))
        p = count_model_params(net)
        lex_inactive = sum((tbl.num_embeddings - 1) * tbl.embedding_dim for tbl in net.lex_v4_embs)
        self.assertEqual(p["inactivos_moe"], layers * (n - k) * exp_mult * (r or d) * m)
        self.assertEqual(p["activos"], p["totales"] - p["inactivos_moe"] - lex_inactive)
        if r:
            for shape in ((r, d, "latent_down"), (d, r, "latent_up")):
                self.assertEqual(len(opt.groups[shape]), layers)
        with torch.no_grad():
            z = model.rms_norm(torch.randn(1, 256, d))
            block = net.layers[0].eval()
            if r:
                self.assertAlmostEqual(block.latent_down(z).std().item(), 1, delta=0.05)
            rms = block._route_moe(z)[0].square().mean().sqrt().item()
            block.train()
            self.assertTrue(0.005 < rms < 0.02, rms)
        report = audit_flops(net, opt, batch, steps, 1_000, "cpu")
        print(f"\n{name} routed_rms={rms:.6f} {json.dumps(report)}", flush=True)
        self.assertTrue(net.training and all(layer._last_load is None for layer in net.layers))
        self.assertEqual(report["tokens"], 500_000_000)
        self.assertEqual(report["flops_6nd_active"], 3_000_000_000 * p["activos"])
        b = report["breakdown"]
        self.assertEqual(report["flops_extended_causal"], sum(b[key] for key in
            ("model_and_attn", "canon_6n", "optimizer", "ema", "lexical_indices", "rosa_reserve")))
        # Independent check of both projections, routed experts, shared branch and router for full 18L presets.
        if layers == 18 and d == 640 and not is_glu:
            delta = 18 * (2 * 640 * r + 640 * (n - 32) + 2 * k * (r or 640) * m
                          - 2 * 3 * 640 * 384 + 2 * 640 * (shared - 1024))
            self.assertEqual(b["row_flops_math"], 596_067_632_000 + 6_000 * delta)
        # Independently sum NS products for Q1/Q2/K/V, projection, shared
        # MLP, latent pair and every routed expert, including empty ones.
        def ns(a, b, iterations=5):
            return iterations * (4 * a * b * min(a, b) + 2 * min(a, b) ** 3)
        kv_dim = kv_heads * 64
        shared_up = (2 * shared) if is_glu else shared
        exp_up = (2 * m) if is_glu else m
        layer_cost = (
            2 * ns(attn_dim // 2, d)
            + 2 * ns(kv_dim, d)
            + ns(attn_dim, d)
            + ns(shared_up, d)
            + ns(shared, d)
            + (2 * ns(r, d) if r else 0)
            + n * (ns(exp_up, r or d, 3) + ns(r or d, m, 3))
        )
        self.assertEqual(b["optimizer"], (layers * layer_cost + 8 * opt.ademamix.num_params()) * steps)
        self.assertEqual(b["ema"], 3 * p["totales"] * steps)
        self.assertTrue(report["within_minigolfo_cap"])
        cap = 297_000_000_000_000_000 if name in ("latentmoe_a25", "latentmoe_a2") else MINIGOLFO_CAP
        self.assertLessEqual(max(report["flops_extended_causal"], report["flops_6nd_active"]), cap)


if __name__ == "__main__":
    unittest.main(verbosity=2)
