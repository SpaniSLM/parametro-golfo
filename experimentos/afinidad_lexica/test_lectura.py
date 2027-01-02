"""Small, offline checks. The appended module is loaded with a dummy parent."""
import math
import runpy
import unittest

import numpy as np
import torch

from construir import HERE, RECIPE, RULE, modify
from indices import domain_counts, pack, triple_keys
from tema_orden import BUDGET, V, G, pack as topic_pack

F = runpy.run_path(str(HERE / "lectura.py"), init_globals={"GolfoUltraForCausalLM": object})


class Tests(unittest.TestCase):
    def setUp(self):
        self.rows = np.array([[1, 2, 9, 3, 5, 1, 7], [8, 2, 9, 3, 1, 9, 2]], dtype="<u2")

    def test_pairs(self):
        bits, total = pack(self.rows, 16)
        m = F["pair_observed"](torch.arange(16), torch.from_numpy(bits))
        expected = [(2, 9), (9, 3), (3, 5), (8, 2), (2, 9), (9, 3), (9, 2)]
        self.assertEqual(len(expected), total)
        self.assertEqual(set(map(tuple, m.nonzero().tolist())), set(expected))
        with self.assertRaises(ValueError):
            pack(self.rows, 8)

    def test_triples(self):
        keys = torch.from_numpy(triple_keys(self.rows))
        present = F["witnessed_triples"](torch.tensor([1, 2, 9, 3, 1, 9, 2]), keys, 16)
        self.assertEqual(present.nonzero().tolist(), [[2, 3], [3, 5]])
        self.assertEqual(len(keys), 3)
        self.assertEqual(len(triple_keys(np.zeros((2, 16), dtype="<u2"))), 0)

    def test_hist(self):
        args = (self.rows, np.array([3, 0]), np.array([1, 0]))
        h = domain_counts(*args, 1)
        self.assertEqual(h[7, 9], 1)
        self.assertEqual(int(h.sum()), 6)
        self.assertEqual(int(domain_counts(*args, 2)[0, 9]), 2)
        with self.assertRaises(ValueError):
            domain_counts(*args, 3)

    def test_exposure(self):
        x = torch.tensor([1, 6, 2, 6, 7, 1, 6, 4])
        local = F["pair_previous"](x, 8)
        self.assertEqual(local.nonzero().tolist(), [[3, 2]])

    def test_triangle(self):
        v = 12
        occ = np.zeros((1, v), dtype="u4")
        occ[0, 3:5] = 100
        edges = np.zeros((v, v), dtype="u4")
        edges[3, 4] = 100
        triangle = topic_pack(occ, np.array([1000]), edges)
        a = F["topic_rows"](torch.arange(v), torch.from_numpy(triangle), v)
        self.assertTrue(torch.equal(a, a.T))
        self.assertEqual(a.nonzero().tolist(), [[3, 4], [4, 3]])
        self.assertLess(V * V * 192 + V * G * 64, BUDGET)

    def test_routes(self):
        paths = F["affinity_paths"](RECIPE["routes"])
        self.assertEqual([k[0] for k, _ in paths], [6, 10, 14, 19, 26])
        self.assertEqual([k[1] for k, _ in paths], [1.125] * 3 + [1.25] * 2)
        self.assertEqual(sum(m for _, m in paths), 1.)
        with self.assertRaises(ValueError):
            modify("unrecognized base")

    def test_fields(self):
        torch.manual_seed(200)
        x = torch.tensor([1, 2, 4, 7, 3, 6, 4, 1, 3, 4, 2, 5])
        h = torch.randn(len(x), 5)
        for k in F["past_similarity"](x, h):
            self.assertFalse(bool(k.triu().any()))
            self.assertFalse(bool(k[7:, :7].any()))
        q = torch.randn(len(x), 16).log_softmax(-1)
        a = torch.randint(0, 121, (16*17//2,), dtype=torch.uint8)
        full = F["topic_field"](x, q, a, 12, 2)
        self.assertFalse(bool(full[7:12].any()))
        self.assertTrue(torch.allclose(full[:6], F["topic_field"](x[:6], q[:6], a, 12, 2)))

    def test_output(self):
        x = torch.tensor([1, 2, 9, 3, 5])
        q = torch.full((len(x), 16), -math.log(16))
        table = dict(flags=torch.from_numpy(pack(self.rows, 16)[0]),
                     hist=torch.ones(8, 16), keys=torch.from_numpy(triple_keys(self.rows)),
                     topics=torch.zeros(136, dtype=torch.uint8))
        fields = F["lexical_evidence"](x, q, [None], table, "ptv")
        final = F["with_lexical"](x, q, fields, table, RULE)
        self.assertLess(float(final.logsumexp(-1).abs().max()), 1.e-6)
        self.assertGreater(final[2, 3], final[2, 7])
        self.assertLess(final[0, 0], final[0, 2])


if __name__ == "__main__":
    unittest.main()
