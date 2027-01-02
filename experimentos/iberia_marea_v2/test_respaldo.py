"""Backoff search checks on exact examples and independently packed histories."""
import json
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

from lectura import short_matches, recall_older
from test_larga import signature, lexicon


def independent(events):
    groups = {}
    for prefix, y in events:
        s = prefix[::-1]
        if len(s) < 5 or min(s[:5]) <= 1 or y < 2:
            continue
        key = s[0]*2**28+s[1]*2**14+s[2]
        sixth = s[5] if len(s) >= 6 and s[5] > 1 else 0
        tag = 1+s[6] % 127 if len(s) >= 7 and sixth and s[6] > 1 else 0
        packed = s[3]*2**49+s[4]*2**35+sixth*2**21+tag*2**14+y
        groups.setdefault(key, []).append(packed)
    records, ends = [], []
    for key in sorted(groups):
        records.extend(sorted(groups[key]))
        ends.append(len(records))
    return dict(short_keys=torch.tensor(sorted(groups), dtype=torch.long),
                short_ends=torch.tensor(ends, dtype=torch.int32),
                short_records=torch.tensor(records, dtype=torch.long))


class BackoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7171)
        torch.set_num_threads(2)
        cls.prefix = [2, 3, 4, 5, 6, 7, 8, 9]
        cls.lex = independent([(cls.prefix[-5:], 25), (cls.prefix[-6:], 26),
                               (cls.prefix, 27), (cls.prefix, 27), ([5, 6, 7, 8, 11], 29)])

    def test_longest_available(self):
        for stop in (0, 1):
            for n in range(1, 9):
                x = torch.tensor([self.prefix[:-n]+[stop]+self.prefix[-n:]])
                depth, votes, mask = short_matches(x, self.lex, x > 1)
                expected = 0 if n < 5 else min(7, n)
                self.assertEqual(depth[0, -1].item(), expected)
                labels = {0: [], 5: [25, 26, 27, 27], 6: [26, 27, 27], 7: [27, 27]}
                self.assertEqual(votes[0, -1][mask[0, -1]].tolist(), labels[expected])
                depth, _, mask = short_matches(x, self.lex, x < 0)
                self.assertFalse(mask.any() or depth.any())

    def test_absence_and_tag_collision(self):
        # The seventh token is represented modulo 127. The sixth is exact.
        x = torch.tensor([[130, 4, 5, 6, 7, 8, 9], [3, 131, 5, 6, 7, 8, 9],
                          [3, 4, 132, 6, 7, 8, 9], [3, 4, 5, 6, 7, 8, 10]])
        depth, _, _ = short_matches(x, self.lex, x > 1)
        self.assertEqual(depth[:, -1].tolist(), [7, 5, 0, 0])
        depth, _, mask = short_matches(x, independent([]), x > 1)
        self.assertFalse(mask.any() or depth.any())

    def test_even_sample_from_large_group(self):
        x = torch.tensor([self.prefix, self.prefix])
        lex = independent([(self.prefix, v) for v in range(2, 567)])
        _, votes, mask = short_matches(x, lex, x > 1)
        self.assertEqual(votes[0, -1][mask[0, -1]].tolist(), [2+565*i//128 for i in range(128)])

    def test_backoff_cannot_override_long_matches(self):
        x = torch.tensor([self.prefix])
        lp = torch.randn(1, len(self.prefix), 64).log_softmax(-1)
        archive = lexicon([signature(self.prefix, 22)])
        combined = recall_older(x, lp, {**archive, **self.lex}, 500000)
        original = recall_older(x, lp, archive, 500000)
        self.assertTrue(torch.equal(combined[:, -1], original[:, -1]))
        self.assertLess(combined.logsumexp(-1).abs().max().item(), 1.e-6)
        self.assertTrue(torch.isfinite(combined).all())

    def test_probabilities_are_causal(self):
        x = torch.tensor([([1]+self.prefix+[27])*6])
        lp = torch.randn(*x.shape, 64).log_softmax(-1)
        for extra in ([], [signature(self.prefix, 29)]):
            archive = lexicon(extra) if extra else dict(older_keys=torch.empty(0, dtype=torch.long),
                                                        older_tags=torch.empty(0, dtype=torch.int32))
            merged = {**archive, **self.lex}
            q = recall_older(x, lp, merged, 500000)
            for i in (1, 5, 8, 9, 20, 33, 47, 59):
                xnew, pnew = x.clone(), lp.clone()
                xnew[:, i:] = 53
                pnew[:, i:] = pnew[:, i:].flip(-1)
                qnew = recall_older(xnew, pnew, merged, 500000)
                self.assertTrue(torch.equal(q[:, :i], qnew[:, :i]))
                torch.testing.assert_close(q[:, :i], recall_older(x[:, :i], lp[:, :i], merged, 500000))

    @unittest.skipUnless(os.environ.get("RESPALDO_BUILDER"), "compile respaldo.cpp and set RESPALDO_BUILDER")
    def test_ordered_builder(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = np.zeros((320, 1001), dtype="<u2")
            for i in range(len(rows)):
                rows[i, :8] = self.prefix
                rows[i, 8] = 100+i
                if i % 7 == 0:
                    rows[i, i % 5] = i % 2
                if i % 19 == 0:
                    rows[i, 8] = 1
            rows.tofile(root/"tokens")
            for n in (128, 129, 154, 320):
                folder = root/str(n)
                subprocess.run([os.environ["RESPALDO_BUILDER"], str(root/"tokens"), str(n), str(folder)],
                               check=True, stdout=subprocess.PIPE)
                index = {}
                for row in rows[:n].tolist():
                    for j in range(2, 9):
                        tri = tuple(row[j-2:j+1])
                        if min(tri) > 1:
                            index.setdefault(tri, []).append((row[:j+1], row[j+1]))
                dropped = [e for group in index.values() for e in group[:-128]]
                ref = independent(dropped)
                for k, dtype in (("keys", "i64"), ("ends", "i32"), ("records", "i64")):
                    values = np.fromfile(folder/(k+"."+dtype), dtype="<i8" if dtype=="i64" else "<i4")
                    np.testing.assert_array_equal(values, ref["short_"+k].numpy())
                stats = json.loads((folder/"backoff.json").read_text())
                self.assertEqual(stats["dropped"], len(dropped))
                self.assertEqual(stats["records"], len(ref["short_records"]))


if __name__ == "__main__":
    unittest.main()
