"""Independent checks for the compressed archive, event timing and mixture."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lectura import archive_matches, archive_weight, recall_older, past_window


def signature(prefix, token):
    x = prefix[::-1]
    core = sum(int(t) * 20011**(7-i) for i, t in enumerate(x[:8])) % (2**48)
    packed = 0
    start = 8
    for part, end in enumerate((10, 12, 16, 22, 32)):
        if len(x) < end or min(x[start:end]) < 2:
            break
        v = sum(int(x[j])*257**(end-1-j) for j in range(start, end)) % (2**31)
        packed += (1 + v % 63) * 64**part
        start = end
    return (core << 14) + token, packed


def lexicon(entries):
    k, t = zip(*sorted(entries))
    return dict(older_keys=torch.tensor(k), older_tags=torch.tensor(t, dtype=torch.int32))


class LongTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(717)
        torch.set_num_threads(2)
        cls.seq = list(range(2, 34))
        cls.lex = lexicon([signature(cls.seq, token) for token in [36, 36, 37]])
        cls.x = torch.tensor([[1] + cls.seq + [36, 0, 40] + cls.seq[-10:] + [37]])
        cls.lp = torch.randn(1, cls.x.shape[1], 64).log_softmax(-1)

    def test_extensions_do_not_cross_boundary(self):
        for stop in (0, 1):
            for n in range(1, 33):
                x = torch.tensor([self.seq[:-n] + [stop] + self.seq[-n:]])
                length, ids, mask = archive_matches(x, *self.lex.values())
                self.assertEqual(length[0, -1].item(),
                                 max(k for k in (0, 8, 10, 12, 16, 22, 32) if k <= n))
                self.assertEqual(ids[0, -1][mask[0, -1]].tolist(), [36, 36, 37] if n >= 8 else [])

    def test_longest_and_subsample(self):
        x = torch.tensor([self.seq])
        short = signature(self.seq[-8:], 48)
        lex = lexicon([short] + [signature(self.seq, 9)])
        length, ids, mask = archive_matches(x, *lex.values())
        self.assertEqual((length[0, -1].item(), ids[mask].tolist()), (32, [9]))
        many = lexicon([signature(self.seq, i) for i in range(10, 411)])
        _, ids, mask = archive_matches(x, *many.values())
        self.assertEqual(ids[mask].tolist(), [10 + 401*i//128 for i in range(128)])

    def test_windows_only_contain_observed_events(self):
        x = torch.tensor([[1, 5, 6, 1, 9, 0, 7, 8, 9], [7, 9, 3, 5, 1, 4, 3, 5, 1]])
        values = torch.arange(x.numel()).view_as(x).double()
        width = 4 - torch.arange(x.size(1)) % 4
        got = past_window(x, values, width)
        for j, row in enumerate(x.tolist()):
            start = 0
            for i, v in enumerate(row):
                if v <= 1:
                    start = i
                self.assertEqual(got[j, i].item(), values[j, max(start, i-width[i]):i].sum().item())

    def test_sequential_probability_reference(self):
        x = torch.tensor([[1] + [4]*75 + [1] + [4]*39])
        lex = lexicon([signature([4]*32, v) for v in (4, 4, 5, 6)])
        lp = torch.randn(1, x.size(1), 32).log_softmax(-1)
        n = 292928
        lengths, proposed, mask = archive_matches(x, *lex.values())
        weights = archive_weight(x, lp, lengths, proposed, mask, n)
        actual = recall_older(x, lp, lex, n).exp()
        evidence, surprises = [], []
        for i, t in enumerate(x[0].tolist()):
            if t <= 1:
                evidence, surprises = [], []
            k = max(j for j in (0, 8, 10, 12, 16, 22, 32) if j <= len(surprises))
            self.assertEqual(lengths[0, i].item(), k)
            hist = min(6., max(-3., sum(evidence[-32:])))
            odds = min(12., max(-14., sum(surprises[-k:]) + math.log(4 / (n*1000))))
            logit = .30*odds + .30*min(k-4, 20) - 3.3 + .5*hist
            w = min(.93, 1/(1+math.exp(-logit))) if k else 0.
            self.assertAlmostEqual(weights[0, i].item(), w, places=10)
            pred = lp[0, i].exp()*(1-w)
            pred[4:7] += w*torch.tensor([.50, .25, .25])
            torch.testing.assert_close(actual[0, i], pred, rtol=2.e-6, atol=1.e-7)
            if i+1 < x.size(1):
                obs = x[0, i+1].item()
                nll = -lp[0, i, obs].item()
                surprises.append(nll)
                ev = math.log(.90+.05*math.exp(nll)) if k and obs == 4 else 0.
                evidence.append(min(4., max(-.11, ev)))

    def test_future_suffix_and_batch_invariance(self):
        q = recall_older(self.x, self.lp, self.lex, 500000)
        self.assertTrue(torch.isfinite(q).all())
        self.assertLess(q.logsumexp(-1).abs().max().item(), 1.e-6)
        for t in (1, 8, 31, 33, 34, 36, 46):
            x = self.x.repeat(2, 1)
            p = self.lp.repeat(2, 1, 1)
            x[1, t:] = 5
            p[1, t:] = torch.randn_like(p[1, t:]).log_softmax(-1)
            out = recall_older(x, p, self.lex, 500000)
            torch.testing.assert_close(q[0, :t], out[1, :t], rtol=0., atol=0.)
            torch.testing.assert_close(q[0], out[0], rtol=0., atol=0.)
            prefix = recall_older(x[:1, :t], p[:1, :t], self.lex, 500000)
            torch.testing.assert_close(q[:, :t], prefix)

    def test_fallback_is_identical(self):
        empty = {k: v[:0] for k, v in self.lex.items()}
        for lex, x in [(empty, self.x), (self.lex, self.x*0+2)]:
            out = recall_older(x, self.lp, lex, 500000)
            self.assertTrue(torch.equal(self.lp, out))

    @unittest.skipUnless(os.environ.get("LARGA_BUILDER"), "compile larga.cpp and set LARGA_BUILDER")
    def test_cpu_builder(self):
        # Distinct trigrams within a row. The only possible votes are the
        # first (n-128) observations, before the ring retained by marea.cpp.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = np.zeros((134, 1001), dtype="<u2")
            rows[:, :32] = self.seq
            rows[:, 32] = 100+np.arange(len(rows))
            rows[1, 32] = 1
            rows[2, 32] = 0
            rows[3, 20] = 1
            rows[4, 28] = 1
            rows.tofile(root/"tokens")
            for n in (128, 129, 134):
                out = root/str(n)
                subprocess.run([os.environ["LARGA_BUILDER"], str(root/"tokens"), str(n), str(out)],
                               check=True, stdout=subprocess.PIPE)
                expected = []
                index = {}
                for row in rows[:n].tolist():
                    for j in range(2, 33):
                        tri = tuple(row[j-2:j+1])
                        if min(tri) > 1:
                            index.setdefault(tri, []).append((row[:j+1], row[j+1]))
                for group in index.values():
                    for prefix, token in group[:-128]:
                        if len(prefix) >= 8 and min(prefix[-8:]) > 1 and token > 1:
                            expected.append(signature(prefix, token))
                keys = np.fromfile(out/"extra.i64", dtype="<i8").tolist()
                tags = np.fromfile(out/"tags.i32", dtype="<i4").tolist()
                self.assertEqual(len(keys), len(tags))
                self.assertEqual(list(zip(keys, tags)), sorted(expected))
                stats = json.loads((out/"archive.json").read_text())
                self.assertEqual(stats["extra"], len(keys))
                self.assertEqual(stats["primary"], sum(min(128, len(g)) for g in index.values()))
                self.assertEqual(stats["dropped"], sum(max(0, len(g)-128) for g in index.values()))


if __name__ == "__main__":
    unittest.main()
