import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from .budget import BATCH, BUDGET, MILESTONES, Step, cost, muon_cost, plan
from .modeling_doryneon import (
    DoryNeonConfig,
    DoryNeonForCausalLM,
    HybridAttention,
    SparseExperts,
    geglu,
    positions,
    rotate,
)
from .train import optimizers, restore, save_model, save_state, train_batch


def tiny():
    return DoryNeonConfig(
        vocab_size=128,
        hidden_size=64,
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
        expert_dim=32,
        shared_dim=32,
        window=8,
        max_position_embeddings=64,
        n_input_layers=2,
        n_recurrent_layers=3,
        n_output_layers=2,
        layer_types=["local", "mlp", "linear_attention", "global", "moe", "local", "moe"],
    )


class HybridTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.cfg = tiny()
        self.x = torch.randint(0, self.cfg.vocab_size, (2, 32))

    def test_mask_and_partial_rope(self):
        cfg = self.cfg
        pos = positions(cfg, 32, self.x.device)
        local = HybridAttention(cfg, "local")
        glob = HybridAttention(cfg, "global")
        self.assertEqual(
            local.qkv.out_features - glob.qkv.out_features, cfg.head_dim * cfg.num_key_value_heads
        )
        h = torch.randn(2, 32, 64)
        old = local(h, pos["local"])
        h[:, :8] += 2.0
        new = local(h, pos["local"])
        torch.testing.assert_close(old[:, 15:], new[:, 15:])
        self.assertGreater((old[:, 14] - new[:, 14]).abs().max().item(), 1e-5)
        u = h.view(2, 32, 4, 16).transpose(1, 2)
        r = rotate(u, *pos["global"][:2])
        torch.testing.assert_close(r[..., 4:], u[..., 4:])
        self.assertFalse(torch.equal(r[..., :4], u[..., :4]))

    def test_sparse_equals_reference_including_gradients(self):
        m = SparseExperts(self.cfg)
        torch.nn.init.normal_(m.up, std=0.1)
        torch.nn.init.normal_(m.down, std=0.1)
        x = torch.randn(3, 5, 64, requires_grad=True)
        got, aux = m(x)
        probabilities = m.router(x).softmax(-1)
        w, idx = probabilities.topk(m.k, -1)
        dense = torch.zeros_like(probabilities).scatter(-1, idx, w / w.sum(-1, keepdim=True))
        ref = m.shared_out(geglu(m.shared_in(x)))
        for j, (up, down) in enumerate(zip(m.up, m.down)):
            ref = ref + dense[..., j : j + 1] * F.linear(geglu(F.linear(x, up)), down)
        freq = F.one_hot(idx, self.cfg.experts).float().mean((0, 1, 2))
        expected = self.cfg.experts * (freq * probabilities.mean((0, 1))).sum()
        torch.testing.assert_close(aux, expected)
        torch.testing.assert_close(got, ref)
        params = (x, *m.parameters())
        actual = torch.autograd.grad(got.square().mean() + aux, params)
        reference = torch.autograd.grad(ref.square().mean() + expected, params)
        for a, b in zip(actual, reference):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=2e-5)

    def test_empty_experts(self):
        net = DoryNeonForCausalLM(self.cfg)
        y = net(self.x[:1, :1]).logits
        self.assertTrue(torch.isfinite(y).all())

    def test_causality_and_batch_independence(self):
        net = DoryNeonForCausalLM(self.cfg).eval()
        net.seam.exit_gate.bias.data.fill_(0.5)
        net.readout.query.data.normal_(std=0.01)
        changed = self.x.clone()
        changed[0, 15:] = (changed[0, 15:] + 1) % self.cfg.vocab_size
        changed[1] = 0
        with torch.no_grad():
            a = net(self.x).logits
            b = net(changed).logits
            torch.testing.assert_close(a[0, :15], b[0, :15], rtol=1e-5, atol=2e-6)
            self.assertFalse(torch.equal(a[0, 15:], b[0, 15:]))
        left = torch.ones_like(self.x)
        left[:, :5] = 0
        with self.assertRaises(ValueError):
            net(self.x, attention_mask=left)

    def test_switch_and_gradient(self):
        net = DoryNeonForCausalLM(self.cfg)
        ref = net(self.x, num_loops=1, use_loop_conditioning=False).logits
        out = net(self.x, labels=self.x, num_loops=4)
        torch.testing.assert_close(out.logits, ref)
        out.loss.backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all(), name)
        self.assertGreater(net.layers[4].op.router.weight.grad.abs().sum().item(), 0)
        self.assertGreater(net.seam.exit_gate.weight.grad.abs().sum().item(), 0)

    def test_huggingface_both_phases(self):
        net = DoryNeonForCausalLM(self.cfg).eval()
        net.seam.exit_gate.bias.data.fill_(0.4)
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            for cond, k in [(False, 1), (True, 4)]:
                path = Path(tmp) / f"mini_phase_{k}"
                save_model(net, path, cond)
                loaded = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)
                self.assertEqual(loaded.config.n_recurrent_loops, k)
                self.assertEqual(loaded.config.use_loop_conditioning, cond)
                torch.testing.assert_close(
                    loaded(self.x).logits, net(self.x, num_loops=k, use_loop_conditioning=cond).logits
                )
        self.assertEqual(net.config.n_recurrent_loops, 4)

    def test_resume_after_switch(self):
        net = DoryNeonForCausalLM(self.cfg)
        opts = optimizers(net)

        def step(model, optim, mixed):
            info = Step(((1, 1), (1, 3 if mixed else 1)), mixed, 0, 0, None)

            def loss(h, y):
                return F.cross_entropy(model.lm_head(h).flatten(0, 1), y.flatten())

            train_batch(model, optim, self.x, info, 0.6, loss)

        step(net, opts, False)
        step(net, opts, True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pt"
            save_state(path, net, opts, "firma", 2, 1.5)
            other = DoryNeonForCausalLM(self.cfg)
            optim = optimizers(other)
            with self.assertRaises(ValueError):
                restore(path, other, optim, "otra firma")
            self.assertEqual(restore(path, other, optim, "firma"), (2, 1.5))
            step(net, opts, True)
            step(other, optim, True)
            for x, y in zip(net.parameters(), other.parameters()):
                torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_matrix_count_independent_of_inactive_experts(self):
        cfg = self.cfg
        net = DoryNeonForCausalLM(cfg)
        # Cuenta las proyecciones físicas recorridas en k=1 a partir de sus formas.
        expected = net.lm_head.weight.numel() + net.update.proj.weight.numel()
        for layer in net.layers:
            for name, param in layer.op.named_parameters():
                if isinstance(layer.op, SparseExperts) and name in ("up", "down"):
                    expected += param[: cfg.top_k_experts].numel()
                elif param.ndim > 1:
                    expected += param.numel()
        self.assertEqual(expected, cost(cfg, 1, False)["active"])
        more = tiny()
        more.experts *= 2
        n_moe = cfg.layer_types.count("moe")
        self.assertEqual(cost(more, 1, False)["active"] - expected, n_moe * cfg.hidden_size * cfg.experts)
        self.assertGreater(cost(cfg, 4, True)["active"], cost(cfg, 1, True)["active"])

    def test_budget_and_cuts(self):
        cfg = DoryNeonConfig()
        with torch.device("meta"):
            net = DoryNeonForCausalLM(cfg)
        self.assertEqual(net.num_parameters(), 118845152)
        for seed in (101, 102, 103):
            steps = plan(cfg, muon_cost(net), seed=seed)
            self.assertEqual([s.checkpoint for s in steps if s.checkpoint], list(MILESTONES))
            self.assertLessEqual(len(steps) * BATCH, 500_000)
            self.assertLessEqual(steps[-1].flops, BUDGET)
            self.assertGreater(steps[-1].flops, 0.99 * BUDGET)
            for i, step in enumerate(steps):
                self.assertEqual(sum(n for n, _ in step.chunks), BATCH)
                self.assertGreater(step.flops, step.flops_6nd)
                if step.checkpoint and step.checkpoint < 100:
                    target = BUDGET * step.checkpoint // 100
                    self.assertLess(steps[i - 1].flops, target)
                    self.assertGreaterEqual(step.flops, target)
        with self.assertRaises(ValueError):
            plan(cfg, muon_cost(net), rows=500)


if __name__ == "__main__":
    unittest.main()
