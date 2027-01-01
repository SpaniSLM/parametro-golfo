"""Tests unitarios en CPU para la pila H2 (AltMin, ProxQuant, ADMM, Babai/ICD y exportación HF)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GPTNeoXForCausalLM

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model import TernaryH2GPT, n_params, n_ternary_params, save_hf, verify_hf_ternary
from projections import (
    hessian_altmin_alpha,
    prepare_curvature_factors,
    project_absmean,
    project_altmin,
    project_babai_icd,
    quadratic_objective,
)
from ternary_h2 import H2Diagnostics, TernaryH2Linear, homotopy_schedule


class TestH2Projections(unittest.TestCase):
    def test_altmin_beats_absmean_mse(self):
        torch.manual_seed(0)
        w = torch.randn(128, 128) * 0.05
        t_am, a_am = project_absmean(w)
        t_opt, a_opt = project_altmin(w, n_iters=4)
        mse_am = (w - a_am * t_am.float()).pow(2).mean().item()
        mse_opt = (w - a_opt * t_opt.float()).pow(2).mean().item()
        self.assertLess(mse_opt, mse_am * 0.80)
        self.assertLessEqual(torch.unique(a_opt * t_opt.float()).numel(), 3)

    def test_hessian_altmin_alpha_matches_numerical(self):
        torch.manual_seed(1)
        m, n = 32, 24
        w = torch.randn(m, n) * 0.1
        u = torch.randn(m, n) * 0.02
        x = torch.randn(256, n)
        h_tilde = (x.T @ x) / 256.0 + torch.eye(n)
        t = torch.randint(-1, 2, (m, n), dtype=torch.int8)
        a_star = hessian_altmin_alpha(t, w, u, h_tilde)
        obj_star = quadratic_objective(t, a_star, w, u, h_tilde)
        for delta in (-1e-2, -1e-3, 1e-3, 1e-2):
            obj_pert = quadratic_objective(t, (a_star + delta).clamp(min=1e-8), w, u, h_tilde)
            self.assertLessEqual(obj_star, obj_pert + 1e-6)

    def test_babai_and_icd_beat_euclidean_on_anisotropic_hessian(self):
        torch.manual_seed(2)
        m, n = 48, 64
        # Construir Hessiano fuertemente correlacionado y anisotrópico (rango + espectro decayendo)
        q, _ = torch.linalg.qr(torch.randn(n, n))
        eigs = torch.logspace(2.0, -1.0, n)
        h_raw = q @ torch.diag(eigs) @ q.T
        h_norm = h_raw / (torch.trace(h_raw) / n)

        w = torch.randn(m, n) * 0.04
        u = torch.randn(m, n) * 0.008
        factors = prepare_curvature_factors(h_norm, mu=2.0, act_order=True)

        t_babai, a_babai, info_b = project_babai_icd(w, u, factors, block_size=16, icd_sweeps=0)
        t_icd, a_icd, info_i = project_babai_icd(w, u, factors, block_size=16, icd_sweeps=2)

        self.assertTrue(info_b["accepted"])
        self.assertTrue(info_i["accepted"])
        # Babai debe mejorar claramente el error cuadrático ponderado respecto a AltMin euclídeo
        self.assertLess(info_b["obj_final"], info_b["obj_euc"])
        # ICD sobre Babai debe ser monótono (<= Babai)
        self.assertLessEqual(info_i["obj_final"], info_b["obj_final"] + 1e-5)
        self.assertLessEqual(torch.unique(a_babai * t_babai.float()).numel(), 3)
        self.assertLessEqual(torch.unique(a_icd * t_icd.float()).numel(), 3)


class TestH2AlgorithmsAndHF(unittest.TestCase):
    def test_proxquant_contracts_toward_ternary_lattice(self):
        torch.manual_seed(3)
        layer = TernaryH2Linear(64, 64, splits=(64,), split_names=("O",), use_dual=False, use_discrete_forward=False)
        layer.init_ternary_state("altmin")
        r0 = layer.collect_diagnostics()[0]["r_primal"]
        for _ in range(15):
            layer.apply_proxquant(tau=0.15, projector="altmin")
        r1 = layer.collect_diagnostics()[0]["r_primal"]
        self.assertLess(r1, r0 * 0.15)

    def test_admm_anchor_and_dual_rescaling_continuity(self):
        torch.manual_seed(4)
        layer = TernaryH2Linear(32, 96, splits=(32, 32, 32), split_names=("Q", "K", "V"), use_dual=True, use_discrete_forward=False)
        layer.init_ternary_state("altmin")
        layer.apply_admm_anchor(gamma=0.2)
        layer.sync_euclidean(projector="altmin", use_dual_shift=True)
        layer.update_dual(beta_u=0.5, rho_ratio=1.0, u_clip_mult=10.0)
        u_before = layer.u_dual.clone()
        # Si ρ se duplica (ρ_t / ρ_{t+1} = 0.5) con W=Z, U debe dividirse exactamente entre 2
        with torch.no_grad():
            layer.weight.data.copy_(layer.quantized_weight(layer.weight.dtype))
        layer.update_dual(beta_u=0.5, rho_ratio=0.5, u_clip_mult=10.0)
        self.assertTrue(torch.allclose(layer.u_dual, u_before * 0.5, atol=1e-6))

    def test_end_to_end_cpu_modes_and_hf_exact_parity(self):
        torch.manual_seed(5)
        x = torch.randint(0, 128, (4, 24))
        y = torch.randint(0, 128, (4, 24))

        for mode, use_dual, disc in [
            ("ste", False, True),
            ("proxquant", False, False),
            ("admm", True, False),
            ("admm_curv", True, False),
        ]:
            net = TernaryH2GPT(
                vocab=128, layers=2, width=48, heads=4, mlp=192, context=24,
                split_qkv_alpha=True, use_dual=use_dual, use_discrete_forward=disc,
            )
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
            diag = H2Diagnostics(net.ternary_modules())
            for step in range(3):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
                loss.backward()
                opt.step()
                if mode == "ste":
                    net.sync_euclidean(diagnostics=diag)
                elif mode == "proxquant":
                    net.apply_proxquant(tau=0.1, diagnostics=diag)
                elif mode == "admm":
                    net.apply_admm_anchor(gamma=0.05)
                    net.sync_euclidean(use_dual_shift=True, diagnostics=diag)
                    net.update_dual(beta_u=0.5)
                elif mode == "admm_curv":
                    net.apply_admm_anchor(gamma=0.05)
                    net.sync_curvature_from_tokens(x, mu=0.8, hessian_ema=0.5, block_size=16, icd_sweeps=1, diagnostics=diag)
                    net.update_dual(beta_u=0.5)

            ds = diag.summarize_window(step=3, tokens=3 * 4 * 24, tau=0.1, rho=10.0, discrete_fwd=disc)
            self.assertGreaterEqual(ds["p_0"], 0.0)
            self.assertLessEqual(ds["p_0"], 1.0)

            net.set_discrete_forward(True)
            net.eval()
            with torch.no_grad():
                logits_local = net(x)

            with tempfile.TemporaryDirectory() as tmpdir:
                ck_dir = Path(tmpdir) / f"ck_{mode}"
                save_hf(net, ck_dir)
                verif = verify_hf_ternary(ck_dir, split_qkv_alpha=True)
                self.assertTrue(verif["ok"])
                self.assertLessEqual(verif["max_unique_per_projection"], 3)
                hf = GPTNeoXForCausalLM.from_pretrained(ck_dir)
                hf.eval()
                with torch.no_grad():
                    logits_hf = hf(x).logits
                self.assertLess((logits_local - logits_hf).abs().max().item(), 1e-4)

    def test_minigolfo_parameter_count_exact(self):
        net = TernaryH2GPT(vocab=16384, layers=12, width=768, heads=12, mlp=3072, context=1000, use_dual=False)
        self.assertEqual(n_params(net), 97_638_912)
        self.assertEqual(n_ternary_params(net), 84_934_656)

    def test_homotopy_schedule_bounds(self):
        self.assertEqual(homotopy_schedule(0.05, 0.10, 0.75, 1.0, 40.0, "quad"), 0.0)
        self.assertAlmostEqual(homotopy_schedule(0.10, 0.10, 0.75, 1.0, 40.0, "quad"), 1.0)
        self.assertAlmostEqual(homotopy_schedule(0.75, 0.10, 0.75, 1.0, 40.0, "quad"), 40.0)

    def test_normuon_plus_admm_babai_lock_cpu(self):
        from optimizers import build_optimizer as build_h1_optimizer
        from schedules import lr_multiplier, momentum_at, wd_multiplier_at

        torch.manual_seed(9)
        x = torch.randint(0, 128, (4, 24))
        y = torch.randint(0, 128, (4, 24))
        net = TernaryH2GPT(
            vocab=128, layers=2, width=48, heads=4, mlp=192, context=24,
            split_qkv_alpha=True, use_dual=True, use_discrete_forward=False, projector="altmin",
        )
        opt, cfg = build_h1_optimizer(net, "normuon_plus")
        for step in range(4):
            mult = lr_multiplier(step, 4, schedule="wsd_1sqrt", floor=0.0, decay_frac=0.35)
            opt.set_lr_multiplier(mult)
            opt.set_wd_multiplier(wd_multiplier_at(step, 4, schedule="wsd_1sqrt", decay_frac=0.35, zero_in_cooldown=True))
            opt.set_momentum_2d(momentum_at(step, 4))
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
            loss.backward()
            opt.step()
            net.apply_admm_anchor(gamma=cfg["lr_2d"] * mult * 0.45)
            net.sync_euclidean(use_dual_shift=True)
            net.update_dual(beta_u=0.15)
        net.sync_curvature_from_tokens(x, mu=0.25, hessian_ema=0.0, block_size=16, icd_sweeps=1)
        net.set_discrete_forward(True)
        with tempfile.TemporaryDirectory() as tmpdir:
            ck = Path(tmpdir) / "ck_h1h2"
            save_hf(net, ck)
            verif = verify_hf_ternary(ck, split_qkv_alpha=True)
            self.assertTrue(verif["ok"])
            self.assertLessEqual(verif["max_unique_per_projection"], 3)


if __name__ == "__main__":
    unittest.main()
