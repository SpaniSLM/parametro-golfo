"""Pruebas locales. No descargan pesos, corpus ni documentos de evaluación."""

import unittest

import baciyelmo_v2 as v2
import numpy as np


class BaciyelmoV2(unittest.TestCase):
    def test_exportacion_y_causalidad(self):
        v2.test_hf("cpu")

    def test_prefijos_por_corte(self):
        self.assertEqual(
            list(v2.CAPS.values()), [76480, 191232, 382464, 500000, 500000]
        )
        for cut, n in v2.CAPS.items():
            cfg = v2.configuration(cut, {"records": 3, "edges": 2})
            self.assertEqual(cfg["train_rows"], v2.CUTS[cut][3][1])
            self.assertEqual(cfg["prefix_sha256"], v2.PREFIX_SHA[n])
            self.assertEqual(cfg["max_position_embeddings"], 1000)
            self.assertEqual(cfg["br_recipe"], v2.RECIPE)
            self.assertEqual(cfg["source_sha256"], v2.CUTS[cut][1])
        self.assertEqual(v2.PREFIX_SHA[500000], v2.FIRST_SHA)

    def test_cota_y_reinicio(self):
        # El coste de la mezcla se compara con el predictor léxico de partida.
        ids = np.array([[1, 2, 3, 4, 5, 1, 6, 7, 8, 9]])
        p = np.array([0.7, 0.1, 0.4, 0.06, 0.2, 0.6, 0.3, 0.2, 0.1])
        q = np.array([1e-8, 0.3, 0.1, 0.8, 0.2, 0.03, 0.004, 0.005, 0.001])
        evidence = np.stack([p, q], axis=-1)[None]
        weights = v2.bayes(ids, evidence, [0.5, 0.5])
        np.testing.assert_allclose(weights[0, [0, 5]], 0.5)
        for start in (0, 5):
            ix = slice(start, start + 4)
            seq = (weights[0, ix] * evidence[0, ix]).sum(-1)
            expected = 0.5 * p[ix].prod() + 0.5 * q[ix].prod()
            self.assertAlmostEqual(seq.prod(), expected)
            self.assertLessEqual(np.log2(p[ix] / seq).sum(), 1 + 1e-10)
        with self.assertRaises(ValueError):
            v2.bayes(ids, evidence[:, :-1], [0.5, 0.5])

    def test_sin_anticipar_continuacion(self):
        ids = np.array([[3, 4, 5, 6, 7]])
        depth = np.full_like(ids, 4)
        counts = np.ones_like(ids)
        base = np.full((1, 4), 0.01)
        hits = np.zeros_like(base)
        a = v2.tracker(ids, depth, counts, base, hits, 0.94)
        hits[0, 2] = 1.0
        b = v2.tracker(ids, depth, counts, base, hits, 0.94)
        np.testing.assert_array_equal(a[:, :3], b[:, :3])
        self.assertGreater(b[0, 3], a[0, 3])

    def test_rechaza_informes_parciales_o_mal_ponderados(self):
        rows = [
            {
                "corte": f"ck_{int(k):03d}",
                "es": 1,
                "ca": 2,
                "gl": 1,
                "eu": 1,
                "ponderado": 1.2,
            }
            for k in v2.CAPS
        ]
        summary = {
            "cortes": rows,
            "pesos": {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2},
        }
        v2.verify_results(summary)
        with self.assertRaises(ValueError):
            v2.verify_results(dict(summary, cortes=rows[:-1]))
        rows[-1]["ponderado"] = 1.25
        with self.assertRaises(ValueError):
            v2.verify_results(summary)


if __name__ == "__main__":
    unittest.main()
