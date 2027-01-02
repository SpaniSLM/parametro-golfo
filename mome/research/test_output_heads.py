"""Offline CPU checks. Run this module with --cuda for real allocator peaks."""

import sys
import unittest
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from mome.configuration_mome import MoMEGolfoConfig
from mome.modeling_mome import CausalCopyPointerHead, MoMEGolfoForCausalLM, layout

from .output_heads import (
    AdaptiveMultiBranchHead,
    CausalROSAReader,
    _log_frequency,
    suffix_lengths,
)


def profile_head(new, device="cpu"):
    """B=16, T=1000, Ultra, FP32 parameters, BF16 autocast, training.

    Compare against the stock pointer. Exclude common inputs (including supplied
    tied logits) and optimizer state. Include module weights, activation storage,
    input gradients and parameter gradients. CPU uses fake tensors to count live
    storage bytes. CUDA measures actual allocated bytes above the same inputs.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.distributed._tools.mem_tracker import MemTracker

    cfg = MoMEGolfoConfig("mome_ultra")
    b, t, d = 16, 1000, cfg.hidden_size
    cuda = device == "cuda"
    with nullcontext() if cuda else FakeTensorMode():
        ids = torch.arange(t, device=device).expand(b, -1) % 29 + 2
        pos, valid, allow = layout(ids, None, 1, True)
        x = torch.randn(b, t, d, device=device, requires_grad=True)
        emb = torch.randn(cfg.vocab_size, d, device=device, requires_grad=True)
        logits = torch.randn(
            b,
            t,
            cfg.vocab_size,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        else:
            tracker = MemTracker()
            tracker.track_external(ids, pos, valid, allow, x, emb, logits)
            base = tracker.get_tracker_snapshot()[torch.device(device)]["Total"]

        with torch.device(device):
            head = AdaptiveMultiBranchHead(cfg) if new else CausalCopyPointerHead(cfg)
            reader = CausalROSAReader(d) if new else None
        params = sum(
            p.numel() for m in (reader, head) if m is not None for p in m.parameters()
        )
        with (
            nullcontext() if cuda else tracker,
            FlopCounterMode(display=False) as counter,
        ):
            with torch.autocast(device, dtype=torch.bfloat16):
                if new:
                    lengths = suffix_lengths(ids, allow, valid)
                    h = reader(x, ids, emb, allow, pos, valid, lengths=lengths)
                    logp = head(h, logits, ids, allow, pos, valid, ids, lengths=lengths)
                else:
                    logp = head(x, logits, ids, allow, pos, valid, ids)
                loss = -logp.mean()
            loss.backward()
        if cuda:
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - base
        else:
            peak = (
                tracker.get_tracker_snapshot("peak")[torch.device(device)]["Total"]
                - base
            )
        return {
            "params": params,
            "training_gemm_flops": counter.get_total_flops(),
            "peak_bytes": peak,
        }


@torch.no_grad()
def cuda_reader_ms():
    """Warm CUDA event timing including the scan, excluding shared layout."""
    ids = torch.randint(2, 128, (16, 1000), device="cuda")
    pos, valid, allow = layout(ids, None, 1, True)
    weight = torch.randn(16384, 640, device="cuda")
    reader = CausalROSAReader(640).cuda()
    args = (F.embedding(ids, weight), ids, weight, allow, pos, valid)
    for _ in range(10):
        reader(*args)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(100):
        reader(*args)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 100


class TestOutputHeads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old)
        torch.set_num_threads(min(old, 4))

    def setUp(self):
        torch.manual_seed(101)
        self.cfg = MoMEGolfoConfig(
            "mome_ultra", hidden_size=16, pointer_dim=4, vocab_size=37
        )
        self.emb = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_size)
        nn.init.normal_(self.emb.weight, std=0.25)
        self.reader = CausalROSAReader(self.cfg.hidden_size)
        self.head = AdaptiveMultiBranchHead(self.cfg)
        self.ids = torch.tensor(
            [[1, 2, 3, 5, 2, 3, 6, 2, 3, 5, 2, 3], [5, 5, 5, 5, 1, 3, 4, 3, 4, 3, 4, 3]]
        )

    def activate(self):
        # Exercise all gates in isolation tests, including the zero-init reader.
        with torch.no_grad():
            for module in (self.reader, self.head):
                for param in module.parameters():
                    param.normal_(std=0.25)

    def run_heads(self, ids, mask=None, targets=None, shared=True):
        pos, valid, allow = layout(ids, mask, 1, True)
        lengths = suffix_lengths(ids, allow, valid) if shared else None
        h = self.reader(
            self.emb(ids), ids, self.emb.weight, allow, pos, valid, lengths=lengths
        )
        logits = F.linear(h, self.emb.weight)
        return h, self.head(h, logits, ids, allow, pos, valid, targets, lengths=lengths)

    def test_exact_diagonal_scan_and_frequency_against_loops(self):
        ids = torch.randint(1, 6, (3, 33))
        ids[0, :20] = 3
        mask = torch.ones_like(ids)
        mask[1, :3] = 0
        mask[2, -3:] = 0
        pos, valid, allow = layout(ids, mask, 1, True)
        expected = torch.zeros_like(allow, dtype=torch.int64)
        counts = torch.zeros_like(expected)
        for b, row in enumerate(ids.tolist()):
            for t, token in enumerate(row):
                if not valid[b, t]:
                    continue
                start = t - pos[b, t].item()
                for s in range(start, t + 1):
                    counts[b, t, s] = row[start : t + 1].count(row[s])
                    n = 0
                    while s < t and s - n >= start and row[s - n] == row[t - n]:
                        n += 1
                    expected[b, t, s] = n
        for cap in (1, 2, 3, 6, 8, 17, 255):
            actual = suffix_lengths(ids, allow, valid, cap)
            self.assertTrue(torch.equal(actual, expected.clamp_max(cap)), cap)
        repeated = torch.full((1, 257), 3)
        _, ok, causal = layout(repeated, None, 1, True)
        self.assertEqual(
            suffix_lengths(repeated, causal, ok, 255)[0, -1, -2].item(), 255
        )
        visible = allow & valid.unsqueeze(-1)
        torch.testing.assert_close(
            _log_frequency(ids, allow, valid)[visible], counts.float().log1p()[visible]
        )

    @torch.no_grad()
    def test_reader_initial_identity_longest_and_recent_tie(self):
        ids = torch.tensor([[1, 2, 3, 4, 2, 3, 5, 7, 3, 6, 2, 3]])
        pos, valid, allow = layout(ids, None, 1, True)
        x = self.emb(ids)
        args = (x, ids, self.emb.weight, allow, pos, valid)
        self.assertTrue(torch.equal(self.reader(*args), x))
        self.reader.length_gate[2].fill_(0.75)
        self.reader.recency_gate.fill_(0.1)
        out = self.reader(*args)
        # Match (2,3) at ends 2 and 5 beats the more recent (3) at end 8.
        gain = torch.tanh(0.75 + 0.1 * torch.tensor(7.0).log())
        torch.testing.assert_close(out[0, -1], x[0, -1] + gain * self.emb.weight[5])
        self.assertTrue(torch.equal(out[0, :4], x[0, :4]))

    @torch.no_grad()
    def test_each_copy_branch(self):
        ids = torch.tensor([[1, 2, 3, 2, 4, 2]])
        self.head.qk.weight.zero_()
        self.head.freq_slope.zero_()
        self.head.dist_slope.fill_(-100)
        self.head.suffix_slope.fill_(-100)
        for branch, sources in (
            (1, [1, 2, 3, 2, 4, 2]),
            (2, [2, 3, 2, 4, 2]),
            (3, [3, 4]),
        ):
            self.head.gate.bias.zero_()
            self.head.gate.bias[branch] = 60
            _, logp = self.run_heads(ids)
            expected = torch.bincount(torch.tensor(sources), minlength=37) / len(
                sources
            )
            torch.testing.assert_close(logp[0, -1].exp(), expected, atol=1e-6, rtol=0)
        # Isolate all six suffix orders with distinct continuations.
        row = [1]
        for n in range(1, 7):
            row += list(range(8 - n, 8)) + [20 + n]
        row += list(range(2, 8))
        for n in range(1, 7):
            self.head.order_scores.bias.zero_()
            self.head.order_scores.bias[n - 1] = 60
            _, logp = self.run_heads(torch.tensor([row]))
            self.assertGreater(logp[0, -1, 20 + n].exp().item(), 0.99999)

    @torch.no_grad()
    def test_exact_future_invariance(self):
        self.activate()
        ref = self.run_heads(self.ids)
        for stop in range(1, self.ids.size(1)):
            altered = self.ids.clone()
            altered[:, stop:] = torch.randint(1, 12, altered[:, stop:].shape)
            altered[:, stop] = 1
            for before, after in zip(ref, self.run_heads(altered)):
                self.assertTrue(torch.equal(before[:, :stop], after[:, :stop]), stop)

    @torch.no_grad()
    def test_document_reset_and_both_padding_sides(self):
        self.activate()
        ids = self.ids[1:]
        changed = ids.clone()
        changed[:, :4] = torch.tensor([3, 4, 3, 4])
        ref = self.run_heads(ids)
        for before, after, alone in zip(
            ref, self.run_heads(changed), self.run_heads(ids[:, 4:])
        ):
            self.assertTrue(torch.equal(before[:, 4:], after[:, 4:]))
            torch.testing.assert_close(before[:, 4:], alone, atol=1e-6, rtol=0)
        for pad in ((3, 0), (0, 3), (2, 4)):
            padded = F.pad(ids, pad, value=1)
            mask = F.pad(torch.ones_like(ids), pad)
            for before, after in zip(ref, self.run_heads(padded, mask)):
                self.assertTrue(after.isfinite().all())
                torch.testing.assert_close(
                    before[0], after[0, mask[0].bool()], atol=1e-6, rtol=0
                )

    def test_normalization_loss_and_gradient_parity(self):
        self.activate()
        params = [
            p for mod in (self.reader, self.head, self.emb) for p in mod.parameters()
        ]
        cases = [
            self.ids,
            torch.arange(2, 16)[None],
            torch.tensor([[1]]),
            torch.tensor([[7]]),
            torch.ones(2, 7, dtype=torch.long),
            torch.full((1, 10), 3),
            self.ids,
        ]
        for i, ids in enumerate(cases):
            with self.subTest(case=i):
                mask = torch.zeros_like(ids) if i == len(cases) - 1 else None
                targets = ids.roll(-1, 1)
                _, full = self.run_heads(ids, mask)
                self.assertTrue(full.isfinite().all())
                torch.testing.assert_close(
                    full.exp().sum(-1), torch.ones_like(ids).float(), atol=1e-5, rtol=0
                )
                picked = full.gather(-1, targets.unsqueeze(-1))
                _, fast = self.run_heads(ids, mask, targets, shared=False)
                torch.testing.assert_close(fast, picked, atol=1e-5, rtol=0)
                for a, b in zip(
                    torch.autograd.grad(-picked.mean(), params),
                    torch.autograd.grad(-fast.mean(), params),
                ):
                    self.assertTrue(a.isfinite().all() and b.isfinite().all())
                    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    def test_bfloat16_tiled_target_path_at_context_limit(self):
        ids = torch.randint(1, 37, (2, 1000))
        ids[0].fill_(2)
        targets = ids.roll(-1, 1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with torch.no_grad():
                _, full = self.run_heads(ids)
            _, fast = self.run_heads(ids, targets=targets)
        torch.testing.assert_close(
            full.exp().sum(-1), torch.ones_like(ids).float(), atol=1e-5, rtol=0
        )
        torch.testing.assert_close(
            fast, full.gather(-1, targets.unsqueeze(-1)), atol=1e-5, rtol=0
        )
        (-fast.mean()).backward()
        for mod in (self.reader, self.head, self.emb):
            for name, param in mod.named_parameters():
                self.assertTrue(param.grad.isfinite().all(), name)

    def test_existing_model_pointer_api(self):
        cfg = MoMEGolfoConfig(
            "mome_super",
            hidden_size=16,
            num_attention_heads=2,
            num_hidden_layers=2,
            intermediate_size=24,
            vocab_size=37,
            pointer_dim=4,
        )
        model = MoMEGolfoForCausalLM(cfg).eval()
        model.pointer = self.head
        full = model(self.ids, labels=self.ids)
        fast = model(self.ids[:, :-1], targets=self.ids[:, 1:])
        torch.testing.assert_close(fast, full.loss, atol=1e-5, rtol=0)
        fast.backward()
        self.assertTrue(model.emb.weight.grad.isfinite().all())

    def test_compile_smoke(self):
        self.activate()
        compiled = torch.compile(self.run_heads, backend="eager")
        _, actual = compiled(self.ids, targets=self.ids)
        _, expected = self.run_heads(self.ids, targets=self.ids)
        torch.testing.assert_close(actual, expected)
        (-actual.mean()).backward()
        self.assertTrue(self.head.freq_slope.grad.isfinite().all())

    def test_ultra_training_budget(self):
        current, proposed = profile_head(False), profile_head(True)
        print(
            f"\nUltra B=16 T=1000 (logical peak bytes, CPU fake tensors)\n{current=}\n{proposed=}"
        )
        # Full pointer score matrices count, including the masked upper triangle.
        for result, heads, extra in ((current, 4, 4 + 3 + 4), (proposed, 6, 6 + 4 + 6)):
            width = heads * 32
            expected = 6 * 16 * 1000 * (640 * (2 * width + extra) + 1000 * width)
            self.assertEqual(result["training_gemm_flops"], expected)
        self.assertEqual(proposed["params"], 262427)
        self.assertEqual(
            proposed["training_gemm_flops"] - current["training_gemm_flops"],
            14315520000,
        )
        self.assertLess(proposed["peak_bytes"], current["peak_bytes"])


if __name__ == "__main__":
    if "--cuda" in sys.argv:
        print("ROSA ms per B=16 T=1000 forward", cuda_reader_ms())
        for new in (False, True):
            profile_head(new, "cuda")  # warm up
            print("proposed" if new else "current", profile_head(new, "cuda"))
    else:
        unittest.main()
