"""Tests unitarios en CPU para exp04 (MoE ternario agrupado: votos, STE y Lagrangiano linealizado)."""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model import (  # noqa: E402
    DEFAULT_CFG,
    SondaConflicto,
    StackedDirectaLagrangiano,
    StackedDirectaVotos,
    actualizar_votos,
    balance,
    clamp_lagrangian_alphas,
    construir_emparejado,
    exportar_hf,
    finalizar_expertos,
    recuento,
    recuento_y_memoria,
    snapshot_trits_cpu,
    trits_stats,
)
from train import build_optimizer  # noqa: E402

MINI = dict(d=32, capas=2, cabezas=2, h=24, compartido=24, k=2, n=4, vocab=64, contexto=16)


class TestExp04(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)

    def test_recuento_grande(self):
        r = recuento(**{k: v for k, v in DEFAULT_CFG.items() if k not in ("cabezas", "contexto")})
        self.assertEqual(r["totales"], 425637504)
        self.assertEqual(r["activos"], 71743104)
        self.assertEqual(r["ternarizables"], 377487360)

    def test_emparejamiento_tres_modos(self):
        v = construir_emparejado("votos", MINI, semilla=101).eval()
        s = construir_emparejado("ste", MINI, semilla=101).eval()
        l = construir_emparejado("lagrangiano", MINI, semilla=101).eval()
        x = torch.tensor([[1, 4, 2, 0, 5, 1, 7, 3]], dtype=torch.long)
        with torch.no_grad():
            yv, ys, yl = v(x), s(x), l(x)
            torch.testing.assert_close(yv, ys, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(yv, yl, atol=1e-5, rtol=1e-4)
        self.assertFalse(list(v.blocks[0].moe.gate.parameters()))
        self.assertEqual(list(l.blocks[0].moe.gate.parameters())[0].shape, (MINI["n"], 1, 1))
        self.assertEqual(list(s.blocks[0].moe.gate.parameters())[0].ndim, 3)

    def test_log_alpha_sin_weight_decay(self):
        l = construir_emparejado("lagrangiano", MINI, semilla=101)
        opt = build_optimizer(l, "cpu")
        alpha_ids = {id(m.log_alpha) for m in l.modules() if isinstance(m, StackedDirectaLagrangiano)}
        self.assertGreater(len(alpha_ids), 0)
        for group in opt.param_groups:
            for p in group["params"]:
                if id(p) in alpha_ids:
                    self.assertEqual(group["weight_decay"], 0.0)

    def test_directa_votos_exacta_e_inactivo(self):
        w = torch.tensor([0, 0, 1, -1, 0], dtype=torch.int8)
        c = torch.zeros_like(w)
        g = torch.tensor([1.0, -1.0, -1.0, 1.0, 0.0])
        flips = 0
        for z in [g, -g, g, g, g]:
            flips += actualizar_votos(w, c, z, umbral=3, banda=0.25)
        self.assertEqual(w.tolist(), [-1, 1, 1, -1, 0])
        self.assertFalse(c.any())
        self.assertEqual(flips, 2)

        # Experto 0 activo, experto 1 inactivo (grad=0): el 1 no cambia
        m = StackedDirectaVotos(2, 4, 3)
        m.contador[1].fill_(5)
        orig1_t = m.trits[1].clone()
        orig1_c = m.contador[1].clone()
        m._grad = torch.zeros(2, 3, 4)
        m._grad[0].fill_(1.0)
        m.step(umbral=1, banda=0.25)
        self.assertTrue(torch.equal(m.trits[1], orig1_t))
        self.assertTrue(torch.equal(m.contador[1], orig1_c))

    def test_directa_lagrangiano(self):
        m = StackedDirectaLagrangiano(2, 4, 3)
        self.assertEqual(m.log_alpha.shape, (2, 1, 1))
        x = torch.ones(2, 4)
        for _ in range(10):
            if m.log_alpha.grad is not None:
                m.log_alpha.grad = None
            w = m.get_weight(torch.float32)
            y = F.linear(x, w[0])
            y.sum().backward()
            self.assertIsNotNone(m.log_alpha.grad)
            self.assertTrue(torch.isfinite(m.log_alpha.grad).all())
            m.step(lr_scale=1.0, beta=0.98, eta_dual=0.35, clip_u=3.0)
            m.clamp_alpha()
        self.assertTrue((m.trits[0] == -1).all())

        # Sin nueva señal en experto 0, dual_q[0] decae con beta < 1
        m.dual_q[0].fill_(100)
        m._grad = torch.zeros_like(m.trits, dtype=torch.bfloat16)
        m._grad[0].fill_(1e-9)
        m.step(lr_scale=0.0, beta=0.5, eta_dual=0.0)
        self.assertTrue((m.dual_q[0].abs() < 60).all())

    def test_un_paso_tres_modos_bf16(self):
        x = torch.tensor([[1, 3, 5, 7, 9, 2], [2, 4, 6, 8, 10, 1]], dtype=torch.long)
        for modo in ("votos", "ste", "lagrangiano"):
            net = construir_emparejado(modo, MINI, semilla=101).train()
            opt = build_optimizer(net, "cpu")
            init_t = snapshot_trits_cpu(net)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                y = net(x[:, :-1])
                loss = F.cross_entropy(y.float().flatten(0, 1), x[:, 1:].flatten()) + 0.005 * balance(net)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            finalizar_expertos(net, modo)
            opt.step()
            if modo == "lagrangiano":
                clamp_lagrangian_alphas(net)
            mem = recuento_y_memoria(net, MINI, opt)
            self.assertGreater(mem["estado_estatico_mib"], 0.0)
            ts = trits_stats(net, init_t)
            self.assertGreaterEqual(ts["p0"], 0.0)
            self.assertLessEqual(ts["p0"], 1.0)

    def test_exportar_hf_y_paridad(self):
        from transformers import AutoModelForCausalLM

        x1 = torch.tensor([[1, 5, 7, 9, 2, 11]], dtype=torch.long)
        x2 = torch.tensor([[1, 5, 7, 9, 2, 11], [1, 3, 4, 6, 0, 0]], dtype=torch.long)
        mask2 = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=torch.long)
        for modo in ("votos", "ste", "lagrangiano"):
            net = construir_emparejado(modo, MINI, semilla=101).eval()
            with tempfile.TemporaryDirectory() as td:
                info = exportar_hf(net, MINI, td, verificar=True)
                self.assertEqual(info["total_matrices"], MINI["capas"] * MINI["n"] * 3)
                self.assertLessEqual(info["max_unique"], 3)
                hf = AutoModelForCausalLM.from_pretrained(
                    td, trust_remote_code=True, dtype=torch.bfloat16
                ).eval()
                with torch.no_grad():
                    y_ref = net(x1).float()
                    y_hf1 = hf(x1).logits.float()
                    y_hf2 = hf(x2, attention_mask=mask2).logits.float()
                    torch.testing.assert_close(y_ref, y_hf1, atol=2e-2, rtol=2e-2)
                    torch.testing.assert_close(y_hf1[0], y_hf2[0], atol=1e-2, rtol=1e-2)
                    out_lbl = hf(x1, labels=x1)
                    self.assertTrue(torch.isfinite(out_lbl.loss))

    def test_reanudacion_resume_tres_modos(self):
        x = torch.tensor([[1, 3, 5, 7, 9, 2]], dtype=torch.long)
        for modo in ("votos", "ste", "lagrangiano"):
            net = construir_emparejado(modo, MINI, semilla=101).eval()
            for m in net.modules():
                if isinstance(m, StackedDirectaVotos):
                    m.contador.fill_(3)
                elif isinstance(m, StackedDirectaLagrangiano):
                    m.dual_q.fill_(17)
            opt = build_optimizer(net, "cpu")
            buf = io.BytesIO()
            torch.save({"model": net.state_dict(), "opt": opt.state_dict()}, buf)
            buf.seek(0)
            otro = construir_emparejado(modo, MINI, semilla=202).eval()
            ckpt = torch.load(buf, weights_only=True)
            otro.load_state_dict(ckpt["model"])
            with torch.no_grad():
                torch.testing.assert_close(net(x), otro(x), atol=0, rtol=0)
            for m in otro.modules():
                if isinstance(m, StackedDirectaVotos):
                    self.assertTrue((m.contador == 3).all())
                elif isinstance(m, StackedDirectaLagrangiano):
                    self.assertTrue((m.dual_q == 17).all())

    def test_sonda_conflicto(self):
        net = construir_emparejado("votos", MINI, semilla=101).train()
        s = SondaConflicto(net.blocks[0].moe, total_pasos=40)
        x = torch.ones(16, MINI["h"])
        x[:8, 0] = -1
        g = torch.ones(16, MINI["d"])
        g[:8] *= -1
        for paso in (1, 14, 27):
            s.paso = paso
            y = torch.zeros(20, MINI["d"], requires_grad=True)
            s.mirar(x, y, 16)
            g_pad = torch.cat([g, torch.zeros(4, MINI["d"])], dim=0)
            y.backward(g_pad)
        r = s.cerrar()
        self.assertEqual(r["estado"], "indicio")
        self.assertEqual(r["muestras_por_grupo"], 8)
        self.assertIsNone(net.blocks[0].moe.sonda_cb)


if __name__ == "__main__":
    unittest.main()
