import unittest

import torch
import torch.nn.functional as F

from experiments.moe_copy.network import Decoder, copy_mask
from experiments.moe_copy.normuon_upstream import SingleDeviceNorMuon
from experiments.moe_copy.train import (ARMS, BATCH, DIMS, MAX_FLOPS, MINIGOLFO_ROWS,
                                        estimate_flops, flops_at_step, official_cuts)

TINY = dict(vocab=32, width=32, layers=2, heads=2, kv_heads=1, dense_width=96,
            expert_width=32, shared_width=32, experts=4, top_k=2, context=16, copy_dim=16)


class MoeCopyTests(unittest.TestCase):
    def test_full_budget_and_cuts_count_the_last_partial_batch(self):
        rows = MINIGOLFO_ROWS
        steps = (rows + BATCH - 1) // BATCH
        moe, copy = ARMS['D']
        config = dict(DIMS, moe=moe, copy=copy)
        with torch.device('meta'):
            model = Decoder(**config)
        audit = estimate_flops(model, config, steps, rows)
        self.assertEqual(rows - (steps - 1) * BATCH, 32)
        self.assertEqual(audit['training_matrices'], rows * audit['matrix_flops_per_row'])
        self.assertLess(audit['total_estimated'], MAX_FLOPS)
        self.assertEqual(audit['total_estimated'], flops_at_step(steps, rows, audit))
        cuts = official_cuts(steps, rows, audit)
        self.assertEqual(list(cuts.values()), ['ck_010', 'ck_025', 'ck_050', 'ck_075', 'ck_100'])
        self.assertEqual(cuts[steps], 'ck_100')
        for step, cut in cuts.items():
            target = int(cut.split('_')[1]) * audit['total_estimated']
            self.assertLess(100 * flops_at_step(step - 1, rows, audit), target)
            self.assertGreaterEqual(100 * flops_at_step(step, rows, audit), target)

    def test_upstream_batched_update_matches_independent_experts(self):
        torch.manual_seed(101)
        bank = torch.nn.Parameter(torch.randn(4, 16, 8))
        separate = [torch.nn.Parameter(w.detach().clone()) for w in bank]
        stacked_opt = SingleDeviceNorMuon([bank], lr=0.012, weight_decay=0.01)
        separate_opt = SingleDeviceNorMuon(separate, lr=0.012, weight_decay=0.01)
        for _ in range(2):
            grad = torch.randn_like(bank)
            bank.grad = grad.clone()
            for expert, value in zip(separate, grad):
                expert.grad = value.clone()
            stacked_opt.step()
            separate_opt.step()
            torch.testing.assert_close(bank, torch.stack(separate), rtol=2e-5, atol=2e-6)

    def test_paired_arms_share_trunk_initialization(self):
        a, b = Decoder(**TINY), Decoder(copy=True, **TINY)
        c, d = Decoder(moe=True, **TINY), Decoder(moe=True, copy=True, **TINY)
        for left, right in ((a, b), (a, c), (c, d)):
            params = dict(right.named_parameters())
            for name, p in left.named_parameters():
                if name in params and p.shape == params[name].shape:
                    self.assertTrue(torch.equal(p, params[name]), name)

    def test_copy_mask_does_not_cross_eos_or_look_ahead(self):
        ids = torch.tensor([[2, 2, 1, 3, 2]])
        self.assertEqual(copy_mask(ids).int().tolist(), [[[1, 0, 0, 0, 0], [1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 1, 1]]])

    def test_expert_copy_training_matches_causal_inference_nll(self):
        d = Decoder(moe=True, copy=True, **TINY)
        x = torch.tensor([[1, 3, 5, 5, 8, 1, 12, 4], [2, 2, 5, 1, 10, 15, 5, 4]])
        y = torch.tensor([[3, 5, 5, 8, 1, 12, 4, 9], [2, 5, 1, 10, 15, 5, 4, 1]])
        nll, aux, counts = d(x, y)
        scores = d.prediction_scores(x)
        torch.testing.assert_close(nll, F.cross_entropy(scores.flatten(0, 1), y.flatten()))
        torch.testing.assert_close(scores.logsumexp(-1), torch.zeros_like(y, dtype=torch.float32), atol=1e-6, rtol=0)
        torch.testing.assert_close(counts.sum(-1, dtype=counts.dtype),
                                   counts.new_full((TINY['layers'],), x.numel() * TINY['top_k']))
        (nll + 0.005 * aux).backward()
        for p in d.parameters():
            self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())
        changed = x.clone()
        changed[:, 5:] = 20
        torch.testing.assert_close(scores[:, :5], d.prediction_scores(changed)[:, :5])


if __name__ == '__main__':
    unittest.main()
