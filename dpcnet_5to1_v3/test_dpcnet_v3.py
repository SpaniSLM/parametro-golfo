import math
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from configuration_dpcnet_v3 import DPCNetV3Config
from kernels_dpcnet_v3 import (
    WYTurboFn,
    accelerated,
    axis_write,
    torch_trigram_read,
    torch_wy_r2,
    trigram_read,
)
from modeling_dpcnet_v3 import DPCNetV3ForCausalLM
from train import STAGES, exact_flops_per_token, unique_param_count


def _small_config():
    return DPCNetV3Config(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
        attn_layers=[1, 3],
        pkm_capacity=64,
        pkm_sketch_dim=32,
        trigram_layers=[0],
        trigram_window=64,
        trigram_cap=0.5,
        max_position_embeddings=128,
        fast_tc=False,
    )


class DPCNetV3Tests(unittest.TestCase):
    def test_param_count_flops_and_init(self):
        cfg = DPCNetV3Config()
        model = DPCNetV3ForCausalLM(cfg)
        n_params = unique_param_count(model)
        self.assertEqual(n_params, 92_778_787)
        self.assertEqual(model.emb.weight.data_ptr(), model.lm_head.weight.data_ptr())
        _, fref_tok, ffull_tok = exact_flops_per_token(cfg, n_params)
        self.assertLessEqual(fref_tok * STAGES["minigolfo"]["tokens"], 2.93e17)
        self.assertLessEqual(ffull_tok * STAGES["minigolfo"]["tokens"], STAGES["minigolfo"]["flops_max"])
        self.assertLessEqual(ffull_tok * STAGES["golfo"]["tokens"], STAGES["golfo"]["flops_max"])

        mix0 = model.blocks[0].mix
        self.assertIsNotNone(mix0.trigram)
        self.assertEqual(mix0.trigram.window, 1000)
        self.assertEqual(mix0.trigram.cap, 0.5)
        self.assertEqual(mix0.trigram.gate.weight.abs().max().item(), 0.0)
        self.assertEqual(mix0.trigram.gate.bias.abs().max().item(), 0.0)
        self.assertIsNone(model.blocks[2].mix.trigram)

    def test_causality_streaming_and_future_grad(self):
        torch.manual_seed(7)
        model = DPCNetV3ForCausalLM(_small_config()).eval()
        with torch.no_grad():
            model.blocks[0].mix.trigram.gate.bias.fill_(0.8)
            model.blocks[0].mix.trigram.gate.weight.normal_(0.0, 0.1)

        pat = torch.tensor([[5, 9, 13, 21, 3, 7, 5, 9, 13, 42, 5, 9, 13, 21, 1, 2, 3, 4, 5, 9, 13, 21, 8, 9, 10, 5, 9, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]])
        alt = pat.clone()
        alt[:, 19:] = (alt[:, 19:] + 1) % 256
        with torch.no_grad():
            y1 = model(pat).logits
            y2 = model(alt).logits
            self.assertEqual((y1[:, :19] - y2[:, :19]).abs().max().item(), 0.0)
            self.assertGreater((y1[:, 19:] - y2[:, 19:]).abs().max().item(), 0.0)

            past = None
            steps = []
            for t in range(pat.size(1)):
                out = model(pat[:, t : t + 1], past_key_values=past, use_cache=True)
                steps.append(out.logits)
                past = out.past_key_values
            y_stream = torch.cat(steps, dim=1)
            self.assertLess((y1 - y_stream).abs().max().item(), 1e-4)

            past_c = None
            chunks = []
            for sl in (slice(0, 7), slice(7, 23), slice(23, 37)):
                out = model(pat[:, sl], past_key_values=past_c, use_cache=True)
                chunks.append(out.logits)
                past_c = out.past_key_values
            y_chunk = torch.cat(chunks, dim=1)
            self.assertLess((y1 - y_chunk).abs().max().item(), 1e-4)

        model.train()
        x_emb = model.emb(pat).detach().requires_grad_(True)
        h = x_emb
        for blk in model.blocks:
            h = blk(h)
        logits = torch.nn.functional.linear(model.norm(h), model.emb.weight)
        grad_x, = torch.autograd.grad(logits[:, :19].square().sum(), x_emb)
        self.assertEqual(grad_x[:, 19:].abs().max().item(), 0.0)
        self.assertGreater(grad_x[:, :19].abs().max().item(), 0.0)

    def test_ring_wraparound_exact(self):
        torch.manual_seed(17)
        cfg = _small_config()
        cfg.trigram_window = 8
        model = DPCNetV3ForCausalLM(cfg).eval()
        with torch.no_grad():
            model.blocks[0].mix.trigram.gate.bias.fill_(1.0)
            toks = torch.randint(0, 6, (1, 35))
            y_full = model(toks).logits
            past = None
            outs = []
            for t in range(toks.size(1)):
                out = model(toks[:, t : t + 1], past_key_values=past, use_cache=True)
                outs.append(out.logits)
                past = out.past_key_values
            y_stream = torch.cat(outs, dim=1)
            self.assertLess((y_full - y_stream).abs().max().item(), 1e-4)

    def test_arbitrary_lengths_and_hf_bf16_reload(self):
        torch.manual_seed(13)
        model = DPCNetV3ForCausalLM(_small_config()).eval()
        with torch.no_grad():
            for length in (1, 2, 3, 17, 64, 100):
                ids = torch.randint(0, 256, (2, length))
                logits = model(ids).logits
                self.assertEqual(tuple(logits.shape), (2, length, 256))
                self.assertTrue(torch.isfinite(logits).all().item())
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

    def test_triton_kernel_parity_768_w1000(self):
        if not (torch.cuda.is_available() and accelerated(torch.zeros(1, device="cuda"))):
            self.skipTest("CUDA + Triton not available")
        device = torch.device("cuda")
        torch.manual_seed(42)
        vocab = torch.randn(32, 768, device=device, dtype=torch.bfloat16)
        toks = torch.randint(0, 8, (2, 1000), device=device)
        x = vocab[toks].detach().requires_grad_(True)
        g = torch.randn(2, 1000, device=device, dtype=torch.float32, requires_grad=True)
        dy = torch.randn(2, 1000, 768, device=device, dtype=torch.float32)

        y_t = trigram_read(x, g, 1000, use_triton=True)
        gx_t, gg_t = torch.autograd.grad((y_t * dy).sum(), (x, g))
        y_r = torch_trigram_read(x, g, 1000)
        gx_r, gg_r = torch.autograd.grad((y_r * dy).sum(), (x, g))
        self.assertLess((y_t - y_r).abs().max().item(), 1e-5)
        self.assertLess(((gx_t.float() - gx_r.float()).norm() / gx_r.float().norm().clamp_min(1e-6)).item(), 1e-4)
        self.assertLess(((gg_t - gg_r).norm() / gg_r.norm().clamp_min(1e-6)).item(), 1e-5)

        x_col = vocab[toks].clone()
        x_col[0, 50, 10] += 1.0
        y_col_t = trigram_read(x_col, g.detach(), 1000, use_triton=True)
        y_col_r = torch_trigram_read(x_col, g.detach(), 1000)
        self.assertLess((y_col_t - y_col_r).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
