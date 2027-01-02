"""Run python test_integrity.py to include all eleven real 1,000-token CPU probes.

Adapted from Iznardo, alberti-v3 (CervantesLabs/parametro-golfo PR #159).
"""
from __future__ import annotations

import gc
import json
import math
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


NEW_PRESETS = ("stable_v2_fixed", "latentmoe_pp_e4", "latentmoe_pp_e1", "latentmoe_pp_e1e4")
V2_PRESETS = (*NEW_PRESETS, "stable_latentmoe_pp_full")


def compact(name):
    cfg = model.make_preset_config(name)
    cfg.update(dict(
        vocab_size=256, hidden_size=96, num_hidden_layers=4, moe_layers=tuple(range(4)),
        attn_dim=64, head_dim=16, num_kv_heads=2, pointer=32,
        lex_v4_buckets=257, lex_v4_dim=8, lex_ple_rank=16, moe_experts=8,
        moe_topk=4, moe_latent_dim=32, moe_shared_dim=96, moe_expert_dim=48,
        max_position_embeddings=64,
    ))
    return model.LatentMoEForCausalLM(cfg)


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
        legacy = [(0, False, False), (32, False, False), (32, True, False), (32, False, True)]
        for case in legacy + list(V2_PRESETS):
            with self.subTest(case=case):
                if isinstance(case, str):
                    net = compact(case).eval()
                    net.unet_scales.normal_(std=0.1)
                    if net.attnres_q is not None:
                        net.attnres_q.normal_(std=0.1)
                    for layer in net.layers:
                        layer.rad_b.fill_(0.4)
                        layer.rad_t.fill_(-0.2)
                        if layer.moe_spline_theta is not None:
                            layer.moe_spline_theta.normal_(std=0.1)
                else:
                    latent, norm, stable = case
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

    def test_impulse_and_groups(self):
        def impulse(fast, slow, lr=0.0017):
            p = torch.nn.Parameter(torch.zeros(1))
            group = dict(params=[p], lr=lr, weight_decay=0., no_slow_mom=fast)
            opt = AdEMAMixOptim([group], beta2=0.96 ** 0.8, alpha=4., ademamix_slow_v=slow)
            for t in range(1, 2501):
                p.grad = torch.tensor([float(t == 1500)])
                opt.step(6250)
            self.assertEqual("exp_avg_sq_slow" in opt.state[0], slow and not fast)
            return p.item()

        legacy, fast, slow, both = [impulse(a, b) for a, b in ((False, False), (True, False),
                                                                (False, True), (True, True))]
        print(f"\nimpulse legacy={legacy} fast_only={fast} slow_v={slow} both={both}", flush=True)
        self.assertLess(legacy, -8000)
        self.assertEqual(fast, both)
        self.assertLess(abs(both), 0.05)
        # With slow momentum still active, the specified denominator bounds
        # each update, but 1000 updates at LR .0017 sum to more than .05.
        self.assertLess(abs(slow), 0.16)
        self.assertLess(abs(impulse(False, True, 0.0005)), 0.05)
        for name in V2_PRESETS:
            net = compact(name)
            opt = optimizer(net, name)
            self.assertTrue(opt.router_no_slow_mom)
            self.assertEqual(opt.ademamix_slow_v, name != "stable_latentmoe_pp_full")
            fast_ids = {id(p) for g in opt.ademamix.param_groups if g.get("no_slow_mom") for p in g["params"]}
            expected = {id(p) for n, p in net.named_parameters() if n.endswith((
                "router.weight", "shared_gate.weight", "suf_v4_gate.weight",
                "rad_b", "rad_t", "attnres_q", "moe_spline_theta",
            ))}
            self.assertEqual(fast_ids, expected)
        args = train.build_parser().parse_args([
            "--preset", NEW_PRESETS[-1], "--out", "unused", "--no-router-no-slow-mom",
            "--no-ademamix-slow-v", "--no-attnres", "--no-latent-norm", "--no-radial-gain",
            "--moe-act", "situglu", "--subspaces", "1", "--qb-lang-lambda", "0",
        ])
        cfg = train.training_config(args)
        self.assertFalse(any((args.router_no_slow_mom, args.ademamix_slow_v, cfg.moe_latent_norm,
                              cfg.latent_attnres_unet, cfg.moe_radial_gain, cfg.moe_qb_lang_lambda)))
        self.assertEqual((cfg.moe_act, cfg.moe_subspaces), ("situglu", 1))

    @torch.no_grad()
    def test_v2_equations(self):
        for name in V2_PRESETS:
            net = compact(name).eval()
            z = torch.randn(2, 7, 96)
            for i, layer in enumerate(net.layers[:2]):
                layer.rad_b.uniform_(-1, 1)
                layer.rad_t.uniform_(-1, 1)
                layer.rad_mu.uniform_(-1, 1)
                layer.router_bias.uniform_(-0.1, 0.1)
                if layer.moe_spline_theta is not None:
                    layer.moe_spline_theta.normal_()
                s = layer.moe_subspaces
                e, k = layer.moe_experts // s, layer.moe_topk // s
                scores = layer.router(z).sigmoid()
                projected, latents = [], []
                for bank in range(s):
                    sl = slice(bank * e, (bank + 1) * e)
                    src = z[..., bank::s] if i else z.chunk(s, -1)[bank]
                    proj = layer.latent_down_banks[bank] if s > 1 else layer.latent_down
                    up = layer.latent_up_banks[bank] if s > 1 else layer.latent_up
                    r = model.rms_norm(proj(src))
                    idx = (scores[..., sl] + layer.router_bias[sl]).topk(k).indices
                    gates = scores[..., sl].gather(-1, idx)
                    gates /= gates.sum(-1, keepdim=True)
                    ys = []
                    for expert in range(sl.start, sl.stop):
                        u = layer.expand[expert](r)
                        if layer.moe_act == "situglu":
                            a, b = u.chunk(2, -1)
                            mid = 4 * (a / 4).tanh() * a.sigmoid() * (25 * (b / 25).tanh())
                        elif layer.moe_act == "bounded_spline7":
                            t = 4 * (u / (4 * (1 + u.square().mean(-1, True) / 4).sqrt())).tanh()
                            c = 0.5 * layer.moe_spline_theta.tanh()
                            q = c[0] * t + (1 + c[1]) * t.relu().square() - c[2] * (-t).relu().square()
                            for j, knot in enumerate((0.75, 1.75, 3.0)):
                                q += c[j + 3] * (t - knot).relu().square() - c[j + 6] * (-t - knot).relu().square()
                            mid = 8 * (q / 8).tanh()
                        else:
                            mid = model.apply_spline_kan(u, layer.moe_spline_coeff)
                        ys.append(layer.reduce[expert](mid))
                    selected = torch.stack(ys, 2).gather(2, idx[..., None].expand(-1, -1, -1, r.shape[-1]))
                    y = (selected * gates[..., None]).sum(2)
                    rho = (y.square().mean(-1, True) + 1e-6).sqrt()
                    gain = 1 + 0.5 * layer.rad_b[bank].tanh() * (
                        (rho.log() - layer.rad_mu[bank]) / (2 ** layer.rad_t[bank].tanh())
                    ).tanh()
                    latents.append(y / rho * gain)
                    projected.append(up(latents[-1]))
                expected = torch.stack(projected, -1).flatten(-2) if i else torch.cat(projected, -1)
                actual, _, key = layer._route_moe(z, return_key=True)
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(key, model.rms_norm(torch.stack(latents).mean(0)), atol=5e-6, rtol=1e-5)
            if net.attnres_q is not None:
                keys = torch.randn(2, 7, 2, 32)
                values = torch.randn(2, 7, 2, 96)
                net.attnres_q.normal_(std=0.1)
                for j, factor in enumerate((495., 45.)):
                    w = (keys * net.attnres_q[j]).sum(-1).exp()
                    w[..., 1 - j] *= factor
                    expected = ((w / w.sum(-1, True))[..., None] * values).sum(-2)
                    torch.testing.assert_close(net._attnres_skip(keys, values, j, 1 - j), expected)

    def test_bmm_forward_backward(self):
        for name in V2_PRESETS:
            layer = compact(name).eval().layers[1]
            layer.router_bias[0] = -100
            x = torch.randn(2, 13, 96, requires_grad=True)
            params = [x, *layer.expand.parameters(), *layer.reduce.parameters(), layer.router.weight,
                      layer.rad_b, layer.rad_t]
            if layer.moe_spline_theta is not None:
                params.append(layer.moe_spline_theta)
            elif layer.moe_spline_coeff is not None:
                params.append(layer.moe_spline_coeff)
            if layer.moe_subspaces == 2:
                params.extend(layer.latent_down_banks.parameters())
                params.extend(layer.latent_up_banks.parameters())
            def padded(x, load, dtype):
                coeff = layer.moe_spline_theta if layer.moe_act == "bounded_spline7" else layer.moe_spline_coeff
                return model._moe_dispatch_bmm(x, load, layer.expand, layer.reduce,
                                                coeff, layer.moe_act)
            with torch.no_grad():
                layer.rad_b.fill_(0.5)
            ref = layer._route_moe(x)[0]
            with patch.object(layer, "_dispatch", side_effect=padded), patch.object(torch, "bmm", wraps=torch.bmm) as bmm:
                actual = layer._route_moe(x)[0]
                self.assertEqual(bmm.call_count, 2)
            torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
            grad = torch.randn_like(ref)
            ga = torch.autograd.grad(actual, params, grad, allow_unused=True, materialize_grads=True)
            gr = torch.autograd.grad(ref, params, grad, allow_unused=True, materialize_grads=True)
            for a, b in zip(ga, gr):
                torch.testing.assert_close(a, b, atol=5e-6, rtol=1e-4)

    @torch.no_grad()
    def test_global_quantiles_radial_and_ghosts(self):
        for name in V2_PRESETS:
            net = compact(name).train()
            layer = net.layers[0]
            banks = layer.moe_subspaces
            k, e = layer.moe_topk // banks, layer.moe_experts // banks
            z = torch.randn(1, 21, 96)
            w = torch.linspace(0.1, 3, 21)
            for chunk, weights in zip(z.split([5, 16], 1), w.split([5, 16])):
                layer._route_moe(chunk, weights)
            self.assertEqual(len(layer._qb_buf), 2)
            mean = layer._rad_sum.clone() / 21
            sig = layer.router(z).sigmoid().reshape(21, banks, e)
            margins = sig - sig.topk(k + 1).values[..., -1:]
            expected = torch.empty(banks, e)
            for i in range(banks):
                for j in range(e):
                    col = margins[:, i, j]
                    if net.config.moe_qb_lang_lambda > 0:
                        order = col.argsort(descending=True)
                        mass = 0.5 + 0.5 * w
                        threshold = mass.sum().item() * k / e
                        total = 0
                        for idx in order:
                            total += mass[idx].item()
                            if total >= threshold:
                                expected[i, j] = -col[idx]
                                break
                    else:
                        expected[i, j] = -col.sort().values[21 - round(21 * k / e) - 1]
            net.update_router_biases(0.025)
            self.assertFalse(layer._qb_buf)
            torch.testing.assert_close(layer.router_bias.view_as(expected), expected - expected.mean(-1, True))
            torch.testing.assert_close(layer.rad_mu, mean * 0.02)
            self.assertEqual(layer.rad_step.item(), 1)
            net.eval()
            layer._route_moe(z)
            net.update_router_biases()
            torch.testing.assert_close(layer.rad_mu, mean * 0.02)
            self.assertFalse(layer._qb_buf)
            net.train()
            layer._track_health = True
            layer.router.weight.zero_()
            layer.router.weight[0, 0] = -1000
            layer.router_bias[0] = 100
            layer._route_moe(torch.ones_like(z))
            self.assertEqual(layer._health_load[0].item(), 0)
            self.assertEqual(layer._health_load.sum().item(), 21 * layer.moe_topk)
            net.update_router_biases(0)
            self.assertFalse(layer._qb_buf)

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
        for case in [(0, False), (32, False), (32, True), *V2_PRESETS]:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                if isinstance(case, str):
                    net = compact(case).eval()
                    with torch.no_grad():
                        net.unet_scales.fill_(0.3)
                        if net.attnres_q is not None:
                            net.attnres_q.normal_()
                        for layer in net.layers:
                            layer.rad_mu.fill_(0.4)
                            layer.rad_step.fill_(42)
                            layer.rad_b.fill_(0.5)
                else:
                    latent, stable = case
                    net = small(latent, norm=(bool(latent) and not stable), stable=stable).eval()
                tok = train.ensure_tokenizer(Path(tmp))
                dst = Path(tmp) / "ck_100"
                train.save_hf_checkpoint(net, net.state_dict(), tok, dst)
                self.assertTrue(verificar.preparar_modelo(dst, codigo_revisado=True))
                self.assertEqual(verificar.contar_parametros(dst), sum(t.numel() for t in net.state_dict().values()))
                tokenizer = AutoTokenizer.from_pretrained(dst, local_files_only=True)
                self.assertEqual(tokenizer.eos_token_id, 1)
                reloaded = AutoModelForCausalLM.from_pretrained(dst, trust_remote_code=True, local_files_only=True)
                for key in ("moe_latent_dim", "moe_latent_norm", "moe_latent_up_norm", "moe_quantile_balance",
                            "moe_subspaces", "moe_act", "latent_attnres_unet", "moe_qb_lang_lambda"):
                    self.assertEqual(getattr(reloaded.config, key), getattr(net.config, key))
                loaded_state = reloaded.state_dict()
                for key, tensor in net.state_dict().items():
                    self.assertTrue(torch.equal(tensor, loaded_state[key]), key)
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

    @unittest.skipUnless(hasattr(F, "grouped_mm"), "no F.grouped_mm")
    def test_compiled_grouped_microbatches(self):
        net = compact("latentmoe_pp_e1e4").train()
        x = torch.randint(2, 256, (1, 16))
        weights = torch.tensor([2.0])
        graphs = []

        def capture(graph, inputs):
            graphs.append(graph)
            return graph.forward

        obj = torch.compile(net.objective, backend=capture, dynamic=False, fullgraph=True)
        with patch.object(model, "_grouped_mm_available", lambda x: True):
            for _ in range(2):
                net.zero_grad(set_to_none=True)
                for i in range(3):
                    with torch.autocast("cpu", torch.bfloat16):
                        loss, _ = obj(x, x, router_row_weights=weights)
                    net.collect_quantiles()
                    loss.backward()
                    self.assertTrue(loss.isfinite())
                    self.assertEqual(len(net.layers[0]._qb_buf), i + 1)
                    self.assertTrue((net.layers[0]._qb_buf[-1][2] == 1.5).all())
                net.update_router_biases(0.005)
                self.assertFalse(net.layers[0]._qb_buf)
        self.assertEqual(len(graphs), 1)
        self.assertEqual(net.layers[0].rad_step.item(), 2)

    def test_proxy_cuts_and_health(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            cfg = compact(NEW_PRESETS[-1]).config
            cfg.vocab_size = 16384
            data = (np.random.default_rng(42).integers(2, 16384, (8, 9), dtype=np.uint16),
                    np.arange(8) % 4, np.arange(8) // 4)
            np.savez(Path(tmp) / "val_proxy_v1.npz", tokens=data[0], lids=data[1],
                     is_wiki=data[2], row_bytes=np.full(8, 32))
            args = train.build_parser().parse_args([
                "--preset", NEW_PRESETS[-1], "--batch", "2", "--micro", "1",
                "--max-rows", "8", "--out", str(out), "--cache-dir", tmp,
                "--cuts", "100", "--val-proxy-cuts", "50,100", "--eval-proxy",
            ])
            with (patch.object(train, "SEQ_LEN", 8), patch.object(train, "open_prefix", return_value=data),
                  patch.object(train, "make_preset_config", return_value=cfg),
                  patch.object(torch.cuda, "is_available", return_value=False),
                  contextlib.redirect_stdout(io.StringIO()) as stdout):
                summary = train.run_training(args)
            results = json.loads((out / "proxy_cuts.json").read_text())
            self.assertEqual(set(results), {"50", "100"})
            for pct, rec in results.items():
                self.assertIn(f"PROXY_CUT {pct}% EMA=", stdout.getvalue())
                self.assertNotEqual(rec["ema"]["proxy_bpb_exam"], rec["raw"]["proxy_bpb_exam"])
            self.assertEqual(summary["proxy_eval"]["main"], results["100"]["ema"])
            for line in (out / "log.jsonl").read_text().splitlines():
                log = json.loads(line)
                for k in ("router_max_w", "router_cv", "router_ghost_frac"):
                    self.assertTrue(math.isfinite(log[k]))
            net = AutoModelForCausalLM.from_pretrained(out / "ck_100", trust_remote_code=True, local_files_only=True)
            self.assertEqual(net.layers[0].rad_step.item(), 4)

    def compare_grouped_mm(self, device):
        for case in (0, 32, *V2_PRESETS):
            net = compact(case) if isinstance(case, str) else small(case)
            layer = net.to(device).eval().layers[0]
            layer.router_bias[:2] = -100
            x = torch.randn(4, 64, 96, device=device, requires_grad=True)
            with patch.object(layer, "_force_exact_dispatch", True), torch.autocast(device, torch.bfloat16):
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
            if layer.moe_subspaces > 1:
                params.extend((layer.latent_down_banks[0].weight, layer.latent_up_banks[0].weight))
            elif layer.latent_down is not None:
                params.extend((layer.latent_down.weight, layer.latent_up.weight))
            if layer.moe_spline_theta is not None:
                params.append(layer.moe_spline_theta)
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
                *V2_PRESETS,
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
        batch = 80 if name.endswith("_mini") or name in NEW_PRESETS else 50
        steps = 500_000 // batch
        opt = optimizer(net, name)
        r, n, k, m, shared, d, layers, attn_dim, kv_heads, *_ = model.PRESETS[name]
        is_glu = cfg.ffn_act == "situglu"
        exp_mult = 3 if (cfg.moe_act or cfg.ffn_act) == "situglu" else 2
        banks = cfg.moe_subspaces
        self.assertTrue(all(v % 8 == 0 for v in (r, m, shared)))
        p = count_model_params(net)
        lex_inactive = sum((tbl.num_embeddings - 1) * tbl.embedding_dim for tbl in net.lex_v4_embs)
        self.assertEqual(p["inactivos_moe"], layers * (n - k) * exp_mult * (r or d) * m)
        self.assertEqual(p["activos"], p["totales"] - p["inactivos_moe"] - lex_inactive)
        if r:
            for shape in ((r, d // banks, "latent_down"), (d // banks, r, "latent_up")):
                self.assertEqual(len(opt.groups[shape]), layers * banks)
        if name in NEW_PRESETS:
            added = 2 * banks * layers
            if name.endswith("e4"):
                added += 9 * 264 * layers
            if name.endswith("e1e4"):
                added += (layers // 2) ** 2 * r
            self.assertEqual(p["totales"], 184_846_266 + added)
            self.assertEqual(p["activos"], 48_875_322 + added)
        with torch.no_grad():
            z = model.rms_norm(torch.randn(1, 256, d))
            block = net.layers[0].eval()
            if r:
                projs = block.latent_down_banks if banks > 1 else [block.latent_down]
                for proj, chunk in zip(projs, z.chunk(banks, -1)):
                    self.assertAlmostEqual(proj(chunk).std().item(), 1, delta=0.05)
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
            extra = (layers // 2) ** 2 * (r + d) if cfg.latent_attnres_unet else 0
            self.assertEqual(b["row_flops_math"], 596_067_632_000 + 6_000 * (delta + extra))
        # Independently sum NS products for Q1/Q2/K/V, projection, shared
        # MLP, latent pair and every routed expert, including empty ones.
        def ns(a, b, iterations=5):
            return iterations * (4 * a * b * min(a, b) + 2 * min(a, b) ** 3)
        kv_dim = kv_heads * 64
        shared_up = (2 * shared) if is_glu else shared
        exp_up = (exp_mult - 1) * m
        layer_cost = (
            2 * ns(attn_dim // 2, d)
            + 2 * ns(kv_dim, d)
            + ns(attn_dim, d)
            + ns(shared_up, d)
            + ns(shared, d)
            + (2 * banks * ns(r, d // banks) if r else 0)
            + n * (ns(exp_up, r or d, 3) + ns(r or d, m, 3))
        )
        count = opt.ademamix.num_params()
        if opt.router_no_slow_mom:
            v2_extra = 2 * banks * layers + (9 * 264 * layers if name.endswith("e4") else 0) + (
                (layers // 2) ** 2 * r if cfg.latent_attnres_unet else 0
            )
            excluded = layers * (d * (n + 1)) + net.suf_v4_gate.weight.numel() + v2_extra
            count -= excluded
        if name in NEW_PRESETS:
            extra = (layers // 2) ** 2 * (r + d) if cfg.latent_attnres_unet else 0
            self.assertEqual(b["row_flops_math"], 316_752_944_000 + 6_000 * extra)
        adam_cost = (17 if opt.ademamix_slow_v else 8) * count
        self.assertEqual(b["optimizer"], (layers * layer_cost + adam_cost) * steps)
        self.assertEqual(b["ema"], 3 * p["totales"] * steps)
        self.assertTrue(report["within_minigolfo_cap"])
        cap = 297_000_000_000_000_000 if name in ("latentmoe_a25", "latentmoe_a2") else MINIGOLFO_CAP
        self.assertLessEqual(max(report["flops_extended_causal"], report["flops_6nd_active"]), cap)


if __name__ == "__main__":
    unittest.main(verbosity=2)
