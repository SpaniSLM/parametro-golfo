"""Pruebas sin descarga de pesos ni examen."""

import unittest

import numpy as np
import torch

import baciyelmo as b


class Baciyelmo(unittest.TestCase):
    def test_hugging_face(self):
        b.test_hf("cpu")

    def test_fusion(self):
        b.test_fusion()

    def test_cortes(self):
        for cut in b.CUTS:
            cfg = b.configuration(cut)
            self.assertEqual(cfg["max_position_embeddings"], 1000)
            average = [0.8, 0.2] if cut == "100" else None
            self.assertEqual(cfg["final_weight_average"], average)
            net = b.architecture(cfg)
            self.assertEqual(sum(p.numel() for p in net.parameters()), 714229534)
            self.assertEqual(len(net.ng_ck3), cfg["ngram_sizes"]["3"][0])
            self.assertEqual(len(net.ng_pa7), cfg["ngram_sizes"]["7"][1])

    def test_evidencia_y_cota(self):
        # El coste secuencial debe coincidir con el marginal de las secuencias
        # completas. Se incluyen posiciones ignoradas y una fila sin conteos.
        rng = np.random.default_rng(39)
        p, q, c = rng.uniform(0.001, 0.999, size=(3, 5, 1000))
        c[0] = 1.0
        keep = rng.random(p.shape) > 0.2
        add = (1 - c) * q
        ref, pred = b.memory_curve(np.log(p), c, add, keep)
        r = np.array(b.ODDS)[:, None, None]
        probs = (c * p + r * add) / (c + r * (1 - c))
        evidence = np.log(b.PRIOR)[:, None] + (np.log(probs) * keep).sum(2)
        np.testing.assert_allclose(
            (pred * keep).sum(1), np.logaddexp.reduce(evidence), atol=1e-10
        )
        np.testing.assert_allclose(pred[0], np.log(p[0]), atol=1e-12)
        self.assertLessEqual(((ref - pred) * keep).sum(1).max(), np.log(2) + 1e-10)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
