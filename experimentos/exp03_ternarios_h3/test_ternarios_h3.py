"""Pruebas unitarias para la suite experimental H3 (Modelos Ternarios 1.58-bit)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPTNeoXForCausalLM

H3_DIR = Path(__file__).resolve().parent
ROOT = H3_DIR.parent.parent
if str(H3_DIR) not in sys.path:
    sys.path.insert(0, str(H3_DIR))

from model import TernaryGPT, n_params, n_ternary_params, save_hf, verify_hf_ternary
from rins_icd import eval_ce, polish_rins_icd
from ternary import TernaryDiagnostics, TernaryLinear, hysteresis_delta, parse_fix_rounds, schmitt_quantize


class TestTernariosH3(unittest.TestCase):
    def test_schmitt_hysteresis_exact_transitions(self):
        # Probar los 3 estados previos {-1, 0, +1} con δ = 0.10 -> banda [0.40, 0.60]
        delta = 0.10
        # Desde q_prev = +1: permanece +1 si w > 0.40, baja a 0 en [-0.60, 0.40], salta a -1 si w < -0.60
        w = torch.tensor([0.45, 0.35, -0.55, -0.65])
        q_prev = torch.tensor([1, 1, 1, 1], dtype=torch.int8)
        q_new = schmitt_quantize(w, q_prev, delta)
        self.assertEqual(q_new.tolist(), [1, 0, 0, -1])

        # Desde q_prev = 0: permanece 0 en [-0.60, 0.60], sale a ±1 solo si |w| > 0.60
        w0 = torch.tensor([-0.65, -0.55, 0.0, 0.55, 0.65])
        q0 = torch.zeros(5, dtype=torch.int8)
        self.assertEqual(schmitt_quantize(w0, q0, delta).tolist(), [-1, 0, 0, 0, 1])

        # Desde q_prev = -1: simétrico a +1
        wm = torch.tensor([-0.45, -0.35, 0.55, 0.65])
        qm = torch.tensor([-1, -1, -1, -1], dtype=torch.int8)
        self.assertEqual(schmitt_quantize(wm, qm, delta).tolist(), [-1, 0, 0, 1])

        # Con δ = 0 coincide exactamente con round().clamp(-1, 1)
        rand_w = torch.randn(200)
        rand_q = torch.randint(-1, 2, (200,), dtype=torch.int8)
        self.assertTrue(
            torch.equal(
                schmitt_quantize(rand_w, rand_q, 0.0),
                torch.round(rand_w).clamp(-1.0, 1.0).to(torch.int8),
            )
        )

    def test_hysteresis_schedule_and_parse_rounds(self):
        self.assertEqual(hysteresis_delta(0.50, start=0.75, ramp=0.05, delta_max=0.10), 0.0)
        self.assertAlmostEqual(hysteresis_delta(0.775, start=0.75, ramp=0.05, delta_max=0.10), 0.05, places=6)
        self.assertAlmostEqual(hysteresis_delta(0.90, start=0.75, ramp=0.05, delta_max=0.10), 0.10, places=6)
        rounds = parse_fix_rounds("0.90:0.80,0.80:0.40")
        self.assertEqual(rounds, [(0.80, 0.40), (0.90, 0.80)])

    def test_flip_and_chattering_telemetry(self):
        layer = TernaryLinear(4, 4, bias=False, splits=(4,), split_names=("W",), beta_flip=0.5)
        with torch.no_grad():
            # Todos los pesos con magnitud ~1.0 excepto (0,0) que va a hacer ping-pong +1 -> 0 -> +1
            layer.weight.fill_(1.0)
            layer.init_ternary_state()
            diag = TernaryDiagnostics([("blocks.0.proj", layer)])

            # Paso 1: (0,0) baja a 0.0 (flip, NO chattering porque q_prev2 era +1 y q_new es 0)
            layer.weight[0, 0] = 0.0
            st1 = layer.sync_ternary(delta=0.0, record_stats=True)
            diag.record_step("blocks.0.proj", st1)
            diag.step_done()
            self.assertEqual(int(st1["W"][1].item()), 1)
            self.assertEqual(int(st1["W"][2].item()), 0)

            # Paso 2: (0,0) vuelve a 1.0 (flip Y chattering porque Q^(2)==Q^(0)==+1 != Q^(1)==0)
            layer.weight[0, 0] = 1.0
            st2 = layer.sync_ternary(delta=0.0, record_stats=True)
            diag.record_step("blocks.0.proj", st2)
            diag.step_done()
            self.assertEqual(int(st2["W"][1].item()), 1)
            self.assertEqual(int(st2["W"][2].item()), 1)

            summ = diag.summarize_window(step=2, tokens=2000, delta=0.0)
            self.assertAlmostEqual(summ["r_flip"], 1.0 / 16.0, places=5)
            self.assertAlmostEqual(summ["r_chat"], 0.5 / 16.0, places=5)
            self.assertAlmostEqual(sum(summ["d_hist_10"]), 1.0, places=4)

    def test_branch_and_fix_monotonic_freezing_and_zero_drift(self):
        torch.manual_seed(42)
        layer = TernaryLinear(16, 16, bias=True, splits=(16,), split_names=("W",))
        layer.init_ternary_state()
        opt = torch.optim.AdamW(layer.parameters(), lr=1e-2, weight_decay=0.1)

        # Un paso inicial para poblar el momento exp_avg de AdamW
        x = torch.randn(4, 16)
        loss = layer(x).pow(2).mean()
        loss.backward()
        opt.step()
        layer.sync_ternary(delta=0.0)

        # Ronda 1: fijar 40 %
        n1 = layer.apply_fixing_round(target_rho=0.40, lambda_f=10.0, optimizer=opt)
        m1 = layer.frozen_mask.clone()
        w_snap = layer.weight.detach().clone()
        q_snap = layer.q_cur.clone()
        self.assertGreater(n1, 0)
        self.assertAlmostEqual(m1.float().mean().item(), 0.40, delta=0.02)

        # Siguiente paso con gradiente y weight_decay activo: los pesos fijados NO deben moverse
        opt.zero_grad()
        layer(torch.randn(4, 16)).pow(2).mean().backward()
        layer.mask_frozen_grads()
        self.assertEqual(float(layer.weight.grad[m1].abs().max().item()), 0.0)
        opt.step()
        layer.restore_frozen_weights()
        layer.sync_ternary(delta=0.0)

        self.assertTrue(torch.equal(layer.weight.detach()[m1], w_snap[m1]))
        self.assertTrue(torch.equal(layer.q_cur[m1], q_snap[m1]))
        # Los pesos libres sí deben haber cambiado
        self.assertGreater(float((layer.weight.detach()[~m1] - w_snap[~m1]).abs().max().item()), 0.0)

        # Ronda 2: fijar 80 % debe ser estrictamente monótona (m1 ⊆ m2)
        layer.apply_fixing_round(target_rho=0.80, lambda_f=10.0, optimizer=opt)
        m2 = layer.frozen_mask.clone()
        self.assertTrue(bool((m1 & (~m2)).sum().item() == 0))
        self.assertAlmostEqual(m2.float().mean().item(), 0.80, delta=0.02)

    def test_hf_export_exact_ternarity_and_logits_equivalence(self):
        torch.manual_seed(7)
        net = TernaryGPT(vocab=128, layers=2, width=32, heads=4, mlp=64, context=32, split_qkv_alpha=True)
        net.eval()
        idx = torch.randint(0, 128, (2, 16))
        with torch.no_grad():
            logits_ref = net(idx)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "hf_ck"
            save_hf(net, out)
            verif = verify_hf_ternary(out, split_qkv_alpha=True)
            self.assertTrue(verif["ok"])
            self.assertLessEqual(verif["max_unique_per_projection"], 3)

            hf = GPTNeoXForCausalLM.from_pretrained(out)
            hf.eval()
            with torch.no_grad():
                logits_hf = hf(idx).logits
            max_diff = float((logits_ref - logits_hf).abs().max().item())
            self.assertLess(max_diff, 1e-4)

    def test_full_minigolfo_param_count_matches_baseline(self):
        # Mismo conteo exacto que baseline/model.py: 97.638.912 parámetros
        net = TernaryGPT(vocab=16384, layers=12, width=768, heads=12, mlp=3072, context=1000)
        self.assertEqual(n_params(net), 97_638_912)
        self.assertEqual(n_ternary_params(net), 84_934_656)

    def test_rins_icd_safeguard_and_hamming_cap(self):
        torch.manual_seed(123)
        net = TernaryGPT(vocab=64, layers=2, width=32, heads=4, mlp=64, context=16, split_qkv_alpha=True)
        cal_opt = np.random.RandomState(0).randint(0, 64, size=(12, 17))
        cal_val = np.random.RandomState(1).randint(0, 64, size=(8, 17))

        ce_before = eval_ce(net, cal_val, batch_size=4)
        summary = polish_rins_icd(
            net,
            cal_opt_rows=cal_opt,
            cal_val_rows=cal_val,
            free_frac=0.15,
            hamming_cap=0.25,
            sweeps=2,
            batch_size=4,
        )
        ce_after = eval_ce(net, cal_val, batch_size=4)
        self.assertLessEqual(ce_after, ce_before + 1e-6)
        self.assertAlmostEqual(summary["ce_val_final"], ce_after, places=5)
        self.assertLessEqual(summary["pct_flips_sobre_libres"], 25.5)


if __name__ == "__main__":
    unittest.main()
