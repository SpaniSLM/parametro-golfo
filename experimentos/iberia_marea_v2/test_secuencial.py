"""Tests for the acceptance criterion, budget accounting and ordered continuation."""
import unittest
import numpy as np

from coste_foco import validate_budget, ROWS, PER_ROW, BATCH
from excluir import interval
from secuencial import paired, rate


class TestChronology(unittest.TestCase):
    def setUp(self):
        self.summary = dict(filas_repetidas=201440, distinct_rows=500000, tokens=701440000,
                cortes={"ck_010":70144,"ck_025":175360,"ck_050":350720,"ck_075":526080,"ck_100":701440},
                flops=297575000011792560, budget_run=dict(parametros=dict(activos=65186397,totales=714246877),
                                                        flops_reported=297575000011792560))
        self.groups = np.arange(ROWS) % 8
        self.bytes = np.full(ROWS, 4096)
        self.nll = np.full((ROWS, 2), 4096.*np.log(2.))

    def test_budget(self):
        val = validate_budget(self.summary, 37440, 237320112768)
        self.assertEqual(val["operational"], self.summary["flops"]+ROWS*PER_ROW+3*714246877)
        self.assertEqual(val["flops_6nd_active"], 6*(65186397+37440)*(701440000+ROWS*1000))
        self.assertLess(val["flops"], 300*10**15)
        with self.assertRaises(ValueError):
            validate_budget(self.summary, 37440, PER_ROW-1)
        self.summary["flops"] = self.summary["budget_run"]["flops_reported"] = 299*10**15
        with self.assertRaises(ValueError):
            validate_budget(self.summary, 37440, 230*10**9)

    def test_interval(self):
        self.assertEqual(interval(self.summary), (201440, 201440+ROWS))
        self.summary["filas_repetidas"] -= 1
        with self.assertRaises(ValueError):
            interval(self.summary)
        self.assertAlmostEqual(rate(48), .0016)
        self.assertAlmostEqual(rate(ROWS//BATCH), .0002)

    def test_threshold(self):
        def stats():
            return paired(self.nll, self.bytes, self.groups, draws=100)
        self.assertFalse(stats()["apto"])
        self.nll[:ROWS//2, 1] -= 200
        self.assertFalse(stats()["apto"])
        self.nll[ROWS//2:, 1] -= 2
        self.assertTrue(stats()["apto"])
        self.assertAlmostEqual(stats()["delta_mbpb"], -2000./(4096.*np.log(2.)), places=9)
        self.nll[(self.groups <= 3), 1] += 3
        self.assertFalse(stats()["apto"])
        self.groups[:] = 1
        with self.assertRaises(ValueError):
            stats()


if __name__ == "__main__":
    unittest.main()
