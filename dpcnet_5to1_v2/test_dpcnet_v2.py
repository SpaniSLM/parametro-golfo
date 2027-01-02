import math
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from configuration_dpcnet_v2 import DPCNetV2Config
from kernels_dpcnet_v2 import WYTurboFn, accelerated, axis_write, torch_wy_r2
from modeling_dpcnet_v2 import DPCNetV2ForCausalLM
from train import STAGES, exact_flops_per_token, unique_param_count


def _small_config():
    return DPCNetV2Config(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
        attn_layers=[1, 3],
        pkm_capacity=64,
        pkm_sketch_dim=32,
        max_position_embeddings=128,
        fast_tc=False,
    )


class DPCNetV2Tests(unittest.TestCase):
    def test_param_count_flops_and_init(self):
        cfg = DPCNetV2Config()
        model = DPCNetV2ForCausalLM(cfg)
        n_params = unique_param_count(model)
        self.assertEqual(n_params, 92_778_018)
        self.assertEqual(model.emb.weight.data_ptr(), model.lm_head.weight.data_ptr())
        _, fref_tok, ffull_tok = exact_flops_per_token(cfg, n_params)
        self.assertLessEqual(fref_tok * STAGES["minigolfo"]["tokens"], 2.93e17)
        self.assertLessEqual(ffull_tok * STAGES["minigolfo"]["tokens"], STAGES["minigolfo"]["flops_max"])
        self.assertLessEqual(ffull_tok * STAGES["golfo"]["tokens"], STAGES["golfo"]["flops_max"])

        mix0 = model.blocks[0].mix
        self.assertEqual(mix0.diag_rank, 24)
        self.assertTrue(torch.allclose(mix0.diag[1].bias[:24], torch.full((24,), -1.6)))
        self.assertTrue(torch.allclose(mix0.diag[1].bias[24:192], torch.full((168,), 0.25)))
        self.assertTrue(torch.allclose(mix0.diag[1].bias[192:], torch.zeros(192)))
        half = torch.linspace(math.log(98.0), math.log(2.0), 9).exp()
        lam = math.log(2.0) / half
        expected_g3 = torch.expm1(lam / (1.0 - lam)).log()
        self.assertTrue(torch.allclose(mix0.product.gate.bias[2::3], expected_g3, atol=1e-6))

    def test_causality_streaming_and_future_grad(self):
        torch.manual_seed(7)
        model = DPCNetV2ForCausalLM(_small_config()).eval()
        ids = torch.randint(0, 256, (1, 37))
        alt = ids.clone()
        alt[:, 19:] = (alt[:, 19:] + 1) % 256
        with torch.no_grad():
            y1 = model(ids).logits
            y2 = model(alt).logits
            self.assertEqual((y1[:, :19] - y2[:, :19]).abs().max().item(), 0.0)
            self.assertGreater((y1[:, 19:] - y2[:, 19:]).abs().max().item(), 0.0)
            past = None
            steps = []
            for t in range(ids.size(1)):
                out = model(ids[:, t : t + 1], past_key_values=past, use_cache=True)
                steps.append(out.logits)
                past = out.past_key_values
            y_stream = torch.cat(steps, dim=1)
            self.assertLess((y1 - y_stream).abs().max().item(), 1e-4)

        model.train()
        x_emb = model.emb(ids).detach().requires_grad_(True)
        h = x_emb
        for blk in model.blocks:
            h = blk(h)
        logits = torch.nn.functional.linear(model.norm(h), model.emb.weight)
        grad_x, = torch.autograd.grad(logits[:, :19].square().sum(), x_emb)
        self.assertEqual(grad_x[:, 19:].abs().max().item(), 0.0)

    def test_arbitrary_lengths(self):
        torch.manual_seed(11)
        model = DPCNetV2ForCausalLM(_small_config()).eval()
        with torch.no_grad():
            for length in (1, 17, 64, 100):
                ids = torch.randint(0, 256, (2, length))
                logits = model(ids).logits
                self.assertEqual(tuple(logits.shape), (2, length, 256))
                self.assertTrue(torch.isfinite(logits).all().item())

    def test_hf_save_and_bf16_reload(self):
        torch.manual_seed(13)
        model = DPCNetV2ForCausalLM(_small_config()).eval()
        ids = torch.randint(0, 256, (1, 16))
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ckpt"
            model.save_pretrained(out_dir)
            reloaded = AutoModelForCausalLM.from_pretrained(
                out_dir, trust_remote_code=True, dtype=torch.bfloat16
            ).eval()
            with torch.no_grad():
                logits = reloaded(ids).logits
            self.assertEqual(tuple(logits.shape), (1, 16, 256))
            self.assertTrue(torch.isfinite(logits.float()).all().item())

    def test_triton_kernel_parity_when_cuda_available(self):
        if not (torch.cuda.is_available() and accelerated(torch.zeros(1, device="cuda"))):
            self.skipTest("CUDA + Triton not available")
        device = torch.device("cuda")
        torch.manual_seed(42)
        z = torch.randn(2, 97, 3 * 5 * 64, device=device, requires_grad=True)
        g = torch.randn(2, 97, 3 * 3, device=device, requires_grad=True)
        s = torch.randn(2, 3, 64, 64, device=device, requires_grad=True)
        dy = torch.randn(2, 97, 3, 64, device=device)
        ds = torch.randn_like(s)
        y_t, s_t = WYTurboFn.apply(z, g, s, True, False)
        grads_t = torch.autograd.grad((y_t * dy).sum() + (s_t * ds).sum(), (z, g, s))
        y_r, s_r = torch_wy_r2(z, g, s)
        grads_r = torch.autograd.grad((y_r * dy).sum() + (s_r * ds).sum(), (z, g, s))
        for a, b in zip((y_t, s_t, *grads_t), (y_r, s_r, *grads_r)):
            self.assertLess(((a - b).norm() / b.norm()).item(), 1e-5)

        b_in = torch.randn(2, 97, 64, device=device, requires_grad=True)
        v_in = torch.randn(2, 97, 64, device=device, requires_grad=True)
        s0 = torch.randn(2, 1, 64, device=device, requires_grad=True)
        dy_b = torch.randn_like(b_in)
        yb_t = axis_write(b_in, v_in, s0, use_triton=True)
        gb_t = torch.autograd.grad((yb_t * dy_b).sum(), (b_in, v_in, s0))
        yb_r = axis_write(b_in, v_in, s0, use_triton=False)
        gb_r = torch.autograd.grad((yb_r * dy_b).sum(), (b_in, v_in, s0))
        for a, b in zip((yb_t, *gb_t), (yb_r, *gb_r)):
            self.assertLess(((a - b).norm() / b.norm()).item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
