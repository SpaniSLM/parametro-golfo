"""Pruebas unitarias para la integración de Full SOAP + WSD 1-sqrt + Cautious WD en Pícaro."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch
    from model_frontier import GolfoFrontierConfig, GolfoFrontierLM
    from optim_frontier import FrontierOptim, SoapFrontierOptim
    import train_frontier

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _tiny_picaro() -> "GolfoFrontierLM":
    cfg = GolfoFrontierConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=256,
        head_dim=16,
        num_kv_heads=2,
        pointer=16,
        pointer_null_key=True,
        pointer_suffix_feats=True,
        suffix_branch=True,
        unet_skips=True,
        dual_bigrams=True,
        dual_pair_p1=251,
        dual_pair_p2=241,
        pair_dim=16,
        lag2=True,
        canon_conv=True,
        ffn_act="xielu",
        z_loss_weight=1e-4,
        logit_calib=True,
        intra_doc_mask=True,
        value_residual=True,
        max_position_embeddings=32,
    )
    torch.manual_seed(101)
    return GolfoFrontierLM(cfg)


@unittest.skipUnless(HAS_TORCH, "Requiere PyTorch")
class TestPicaroSoap(unittest.TestCase):
    def test_partition_and_split_qkv_gqa(self):
        net = _tiny_picaro()
        opt = SoapFrontierOptim(net, batch=32, max_precond_dim=4096, split_qkv=True)
        # d=64, kv_dim=2*16=32 -> qkv (128, 64) se parte en Q(64,64), K(32,64), V(32,64)
        # por capa (2 capas): Q+proj -> 4 bloques (64,64); K+V -> 4 bloques (32,64)
        # FFN up -> 2 bloques (256,64); FFN down -> 2 bloques (64,256)
        self.assertEqual(len(opt.groups[(64, 64)]), 4)
        self.assertEqual(len(opt.groups[(32, 64)]), 4)
        self.assertEqual(len(opt.groups[(256, 64)]), 2)
        self.assertEqual(len(opt.groups[(64, 256)]), 2)
        self.assertEqual(set(opt.groups.keys()), {(64, 64), (32, 64), (256, 64), (64, 256)})

        # Ningún parámetro de AdamW debe solaparse con los de SOAP
        soap_ids = {id(p) for items in opt.groups.values() for p, _, _ in items}
        adam_ids = {id(p) for g in opt.adam.param_groups for p in g["params"]}
        self.assertFalse(soap_ids & adam_ids)
        all_req = {id(p) for p in net.parameters() if p.requires_grad}
        self.assertEqual(soap_ids | adam_ids, all_req)

    def test_step_reduces_loss_and_preserves_orthogonality(self):
        net = _tiny_picaro()
        opt = SoapFrontierOptim(
            net,
            batch=32,
            lr_soap=0.003,
            wd_soap=0.1,
            cautious_wd=True,
            precondition_frequency=2,
            max_precond_dim=4096,
            decay_shape="sqrt",
            decay_frac=0.35,
            floor=0.0,
            warmup=2,
        )
        torch.manual_seed(7)
        x = torch.randint(0, 128, (4, 16))
        y = torch.randint(0, 128, (4, 16))

        losses = []
        for i in range(6):
            net.zero_grad(set_to_none=True)
            loss, _ = net.objective(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(i, 6)
            losses.append(float(loss.item()))
            for p in net.parameters():
                self.assertTrue(torch.isfinite(p).all())

        self.assertLess(losses[-1], losses[0], f"SOAP no redujo la pérdida: {losses}")

        # Verifica ortogonalidad de Q_L y Q_R tras actualizaciones QR
        for shape, st in opt.states.items():
            for key in ("Q_L", "Q_R"):
                q = st[key]
                self.assertIsNotNone(q, f"Falta {key} en Full SOAP para {shape}")
                gram = q.mT @ q
                eye = torch.eye(q.size(-1), device=q.device).unsqueeze(0).expand_as(gram)
                err = (gram - eye).abs().max().item()
                self.assertLess(err, 1e-4, f"{key} no ortogonal en {shape}: err={err}")

    def test_wsd_1sqrt_straight_to_zero(self):
        net = _tiny_picaro()
        opt = SoapFrontierOptim(net, batch=50, warmup=10, decay_shape="sqrt", decay_frac=0.35, floor=0.0)
        self.assertAlmostEqual(opt.lr_scale(0, 100), 0.1, places=5)
        self.assertAlmostEqual(opt.lr_scale(9, 100), 1.0, places=5)
        self.assertAlmostEqual(opt.lr_scale(60, 100), 1.0, places=5)
        self.assertAlmostEqual(opt.lr_scale(99, 100), 0.0, places=5)

    def test_resume_snapshot_roundtrip(self):
        net = _tiny_picaro()
        ema = {k: v.clone() for k, v in net.state_dict().items()}
        opt = SoapFrontierOptim(net, batch=32, precondition_frequency=2, max_precond_dim=4096)
        torch.manual_seed(11)
        x = torch.randint(0, 128, (2, 16))
        y = torch.randint(0, 128, (2, 16))
        for i in range(4):
            net.zero_grad(set_to_none=True)
            loss, _ = net.objective(x, y)
            loss.backward()
            opt.step(i, 10)

        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "state.pt"
            train_frontier.save_state_snapshot(snap, 4, 1.5, net, ema, opt)
            net2 = _tiny_picaro()
            ema2 = {k: v.clone() for k, v in net2.state_dict().items()}
            opt2 = SoapFrontierOptim(net2, batch=32, precondition_frequency=2, max_precond_dim=4096)
            step, elapsed, _ = train_frontier.load_state_snapshot(snap, net2, ema2, opt2, "cpu")
            self.assertEqual(step, 4)
            self.assertAlmostEqual(elapsed, 1.5)
            self.assertEqual(opt2.step_count, 4)
            for shape in opt.states:
                torch.testing.assert_close(opt2.states[shape]["Q_L"], opt.states[shape]["Q_L"])
                torch.testing.assert_close(opt2.states[shape]["exp_avg_sq"], opt.states[shape]["exp_avg_sq"])

    def test_smoke_cli_soap(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = train_frontier.build_parser().parse_args([
                "--out", tmp,
                "--smoke",
                "--no-compile",
                "--optim", "soap",
                "--lr-soap", "0.0025",
                "--wd-soap", "0.1",
                "--soap-freq", "2",
                "--soap-max-dim", "4096",
                "--cautious-wd",
                "--decay-shape", "sqrt",
                "--decay-frac", "0.35",
                "--lr-floor", "0.0",
                "--dual-bigrams",
                "--lag2",
                "--canon-conv",
                "--ffn-act", "xielu",
                "--pointer-null-key",
                "--pointer-suffix-feats",
                "--suffix-branch",
                "--unet-skips",
                "--intra-doc-mask",
                "--value-residual",
                "--logit-calib",
                "--z-loss", "1e-4",
            ])
            summary = train_frontier.run_training(args)
            self.assertIn("soap", summary["budget"]["breakdown"])
            self.assertGreater(summary["budget"]["breakdown"]["soap"], 0)
            self.assertTrue((Path(tmp) / "resumen.json").is_file())


if __name__ == "__main__":
    unittest.main()
