"""Comprobaciones del informe sin descargar pesos ni entrenar."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import compare
from .compare import BASE, CUTS, MANIFEST, PESOS, paired, read, samples, score, table


class ScoreTests(unittest.TestCase):
    def test_baseline_and_rounding(self):
        for cut in CUTS:
            result = score(BASE / f"{cut}.json")
            self.assertEqual(list(result), [*PESOS, "ponderado"])
        self.assertAlmostEqual(result["ponderado"], 1.1687629656431335)
        different = {**result, "ponderado": 1.1039365435446986}
        self.assertIn("−0,0648 (−5,55 %)", table({"GPT-98M": result, "prueba": different}))

    def test_reject_partial_or_ambiguous(self):
        base = read(BASE / "ck_010.json")
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            out = directory / "results_a.json"
            base["config"]["limit"] = 2
            out.write_text(json.dumps(base))
            with self.assertRaisesRegex(ValueError, "parcial"):
                score(directory)
            (directory / "results_b.json").write_text(json.dumps(base))
            with self.assertRaisesRegex(ValueError, "exactamente un archivo"):
                score(directory)

    def test_sample_integrity(self):
        # Usamos una probabilidad sintética constante para comprobar la reducción.
        docs = [json.loads(row) for row in (MANIFEST.parent / "bpb_es.jsonl").read_text().splitlines()]
        records = [
            {"doc_id": i, "doc": d, "bits_per_byte": [-math.log(2) * d["bytes"], d["bytes"]]}
            for i, d in enumerate(docs)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "samples_spanislm_bpb_es_test.jsonl"

            def write():
                path.write_text("\n".join(map(json.dumps, reversed(records))))

            write()
            bits, sizes, _ = samples(folder, "es", 1.0)
            np.testing.assert_allclose(bits, sizes)
            with self.assertRaisesRegex(ValueError, "agregado"):
                samples(folder, "es", 1.01)
            records[0]["doc"]["text"] += " "
            write()
            with self.assertRaisesRegex(ValueError, "divergente"):
                samples(folder, "es", 1.0)
            records[0] = records[1]
            write()
            with self.assertRaisesRegex(ValueError, "Índice"):
                samples(folder, "es", 1.0)

    def test_bootstrap_paired_delta(self):
        # Diferencia constante por byte. Un remuestreo no emparejado ensancharía el intervalo.
        sizes = np.arange(1, 21)
        points = np.linspace(0.5, 1.5, 20)
        avg = np.average(points, weights=sizes)

        def sample_stub(folder, lang, expected):
            return (
                (points + (0.25 if folder == "b" else 0)) * sizes,
                sizes,
                np.array(["primero", "segundo"] * 10),
            )

        def score_stub(folder):
            return dict.fromkeys([*PESOS, "ponderado"], avg + (0.25 if folder == "b" else 0))

        with patch.object(compare, "samples", sample_stub), patch.object(compare, "score", score_stub):
            result = paired("a", "b", repeats=100)
            reverse = paired("b", "a", repeats=100)
            same = paired("a", "a", repeats=100)
        self.assertAlmostEqual(result["delta"], -0.25)
        np.testing.assert_allclose(result["ic95"], [-0.25, -0.25])
        for lang in PESOS:
            for record, label in ((result, "mejor"), (reverse, "peor"), (same, "igual")):
                self.assertEqual(record["lenguas"][lang]["documentos_" + label], len(sizes))
        for v in result["delta_por_dominio"].values():
            self.assertAlmostEqual(v, -0.25)
