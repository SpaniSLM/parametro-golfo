import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from configuration_dory2 import COMPACT_LAYER_TYPES, NONLOOP_30_LAYER_TYPES, Dory2Config
from modeling_dory2 import Dory2ForCausalLM, active_matmul_params, count_unique_params
from train_dory2 import save_hf


def _tiny_config(n_rec: int = 4, exit_prior: str = "first_only", max_loops: int = 4) -> Dory2Config:
    if n_rec == 0:
        layers = ["linear_attention", "mlp", "full_attention", "mlp"]
        return Dory2Config(
            vocab_size=128,
            hidden_size=64,
            layer_types=layers,
            n_input_layers=4,
            n_recurrent_layers=0,
            n_output_layers=0,
            n_recurrent_loops=1,
            use_loop_conditioning=False,
            loop_conditioning_max_loops=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            intermediate_size=128,
            linear_num_value_heads=4,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_key_head_dim=16,
            loop_conditioning_hidden_size=16,
            loop_adapter_rank=8,
            max_position_embeddings=64,
        )
    layers = (
        ["linear_attention", "mlp"]
        + ["linear_attention", "full_attention", "mlp", "linear_attention"][:n_rec]
        + ["linear_attention", "mlp"]
    )
    return Dory2Config(
        vocab_size=128,
        hidden_size=64,
        layer_types=layers,
        n_input_layers=2,
        n_recurrent_layers=n_rec,
        n_output_layers=2,
        n_recurrent_loops=max_loops,
        use_loop_conditioning=True,
        loop_exit_prior=exit_prior,
        loop_conditioning_max_loops=max_loops,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        linear_num_value_heads=4,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        loop_conditioning_hidden_size=16,
        loop_adapter_rank=8,
        max_position_embeddings=64,
    )


class TestDory2(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(0)

    def test_zero_init_invariance(self):
        cfg = _tiny_config(n_rec=4, exit_prior="first_only", max_loops=4)
        net = Dory2ForCausalLM(cfg).to(self.device).eval()
        x = torch.randint(0, cfg.vocab_size, (2, 24), device=self.device)
        with torch.no_grad():
            ref = net(x, num_loops=1, use_loop_conditioning=False).logits
            for k in (1, 2, 3, 4, 6):
                out = net(x, num_loops=k, use_loop_conditioning=True).logits
                diff = (ref - out).abs().max().item()
                self.assertLess(diff, 1e-4, f"Zero-init broken at k={k}: {diff}")

    def test_causality(self):
        for n_rec, k in ((4, 3), (0, 1)):
            cfg = _tiny_config(n_rec=n_rec, exit_prior="ones", max_loops=4)
            net = Dory2ForCausalLM(cfg).to(self.device).eval()
            x1 = torch.randint(0, cfg.vocab_size, (1, 20), device=self.device)
            x2 = x1.clone()
            x2[:, 10:] = (x2[:, 10:] + 1) % cfg.vocab_size
            with torch.no_grad():
                y1 = net(x1, num_loops=k, use_loop_conditioning=(n_rec > 0)).logits
                y2 = net(x2, num_loops=k, use_loop_conditioning=(n_rec > 0)).logits
            diff_prefix = (y1[:, :10] - y2[:, :10]).abs().max().item()
            self.assertLess(diff_prefix, 1e-5, f"Causality leak (n_rec={n_rec}, k={k}): {diff_prefix}")

    def test_gradient_flow(self):
        for n_rec, prior, k in ((4, "first_only", 3), (4, "ones", 4), (0, "first_only", 1)):
            cfg = _tiny_config(n_rec=n_rec, exit_prior=prior, max_loops=4)
            net = Dory2ForCausalLM(cfg).to(self.device).train()
            x = torch.randint(0, cfg.vocab_size, (2, 24), device=self.device)
            out = net(x, labels=x, num_loops=k, use_loop_conditioning=(n_rec > 0))
            out.loss.backward()
            missing = [n for n, p in net.named_parameters() if p.grad is None]
            self.assertEqual(missing, [], f"Missing grads (n_rec={n_rec}, prior={prior}): {missing}")

    def test_hf_roundtrip_and_loop_extrapolation(self):
        cfg = _tiny_config(n_rec=4, exit_prior="ones", max_loops=4)
        net = Dory2ForCausalLM(cfg).to(self.device).eval()
        x = torch.randint(0, cfg.vocab_size, (2, 24), device=self.device)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            save_hf(net, ckpt, n_loops=2, use_cond=True)
            loaded = AutoModelForCausalLM.from_pretrained(ckpt, trust_remote_code=True).to(self.device).eval()
            with torch.no_grad():
                orig = net(x, num_loops=2, use_loop_conditioning=True).logits
                reloaded = loaded(x).logits
                self.assertLess((orig - reloaded).abs().max().item(), 1e-5)
                extrap = loaded(x, num_loops=6).logits
                self.assertTrue(torch.isfinite(extrap).all())

    def test_flop_accounting_monotonic(self):
        for cfg in (
            Dory2Config(),
            Dory2Config(
                hidden_size=640,
                layer_types=COMPACT_LAYER_TYPES,
                n_input_layers=4,
                n_recurrent_layers=8,
                n_output_layers=4,
                n_recurrent_loops=8,
                loop_conditioning_max_loops=8,
            ),
            Dory2Config(
                hidden_size=640,
                layer_types=NONLOOP_30_LAYER_TYPES,
                n_input_layers=30,
                n_recurrent_layers=0,
                n_output_layers=0,
                n_recurrent_loops=1,
                use_loop_conditioning=False,
                loop_conditioning_max_loops=1,
            ),
        ):
            m = Dory2ForCausalLM(cfg)
            self.assertGreater(count_unique_params(m), 0)
            prev = 0
            for k in range(1, cfg.n_recurrent_loops + 1):
                ft = active_matmul_params(cfg, k, cfg.n_recurrent_layers > 0)
                self.assertGreater(ft["flops_exact_per_tok"], ft["flops_6nd_per_tok"])
                self.assertGreater(ft["flops_exact_per_tok"], prev)
                prev = ft["flops_exact_per_tok"]


if __name__ == "__main__":
    unittest.main()
