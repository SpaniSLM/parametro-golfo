#!/usr/bin/env python3
"""Check all Hub loaders offline with a tiny real safetensors payload.

Run next to prepare_hub.py with --kit KIT. Add --hub DIR to check generated files.
No training rows, model imports, GPU, downloads, or checkpoint weights are needed.
"""
import argparse
import ast
import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np
from safetensors.numpy import save

from verify_release import PINS, PHRASES, check_model, check_package, sha


ROWS = {"ck_010": 76_480, "ck_025": 191_232, "ck_050": 382_464,
        "ck_075": 500_000, "ck_100": 500_000}


class Tensor:
    """Only the CPU tensor methods needed by _index_digest."""

    def __init__(self, value):
        self.array = value
        self.shape = value.shape

    def numpy(self):
        return self.array

    def numel(self):
        return self.array.size

    def element_size(self):
        return self.array.itemsize


def fixture(n):
    return {
        "corpus": np.arange(n, dtype=np.int16),
        "invalid_bpe": np.eye(2, dtype=np.bool_),
        "position": np.array([29, 10, 5, 4], dtype=np.int32),
        "offset": np.array([0, 2, 2, 4], dtype=np.int32),
    }


def digest_from(source):
    # Execute only the locally generated streaming digest. The model stays unloaded.
    node, = [node for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name == "_index_digest"]
    namespace = {}
    exec(compile(ast.Module([node], type_ignores=[]), "<digest>", "exec"), namespace)
    return namespace["_index_digest"]


class HubTests(unittest.TestCase):
    kit = hub = None

    @classmethod
    def setUpClass(cls):
        if cls.kit is None:
            raise unittest.SkipTest("Run test_hub.py --kit KIT")
        import prepare_hub
        check_package(cls.kit)
        cls.generated = {}
        for cut in PINS:
            hashes = check_model(cls.kit, cut)
            code = prepare_hub.loader(cls.kit, cut, hashes)
            cls.generated[cut] = code, hashes

    def test_digest_matches_safetensors(self):
        for cut, (code, _) in self.generated.items():
            with self.subTest(cut=cut):
                digest = digest_from(code)
                for n in (12, 1001, 2002):
                    arrays = fixture(n)
                    expected = hashlib.sha256(save(arrays)).hexdigest()
                    values = {k: Tensor(v) for k, v in arrays.items()}
                    self.assertEqual(digest(values), expected)
                    arrays["corpus"][-1] ^= 1
                    self.assertNotEqual(digest(values), expected)

    def test_export_matches_kit(self):
        for cut, (code, hashes) in self.generated.items():
            with self.subTest(cut=cut):
                constants = {node.targets[0].id: ast.literal_eval(node.value)
                             for node in ast.parse(code).body
                             if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                             and node.targets[0].id in ("_INDEX_ROWS", "_INDEX_DIGEST")}
                self.assertEqual(constants["_INDEX_ROWS"], ROWS[cut])
                self.assertEqual(constants["_INDEX_DIGEST"], hashes[PHRASES])
                # The probability computation, gate and retrieval must stay unchanged.
                original = (self.kit / "assets" / cut / "modeling_w7ngj.py").read_text(encoding="utf-8")
                marker = "        lp, x_final, mix = w7_dist_full(self, input_ids)"
                self.assertEqual(code.count(marker), 1)
                self.assertIn(original[original.index(marker):].rstrip(), code)
                if self.hub:
                    folder = self.hub / cut
                    self.assertEqual((folder / "modeling_w7ngj.py").read_bytes(), code.encode())
                    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
                        self.assertEqual(sha(folder / name), hashes[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True, type=Path)
    parser.add_argument("--hub", type=Path, help="Generated parent containing ck_NNN directories")
    args = parser.parse_args()
    HubTests.kit, HubTests.hub = args.kit, args.hub
    unittest.main(argv=[sys.argv[0]], verbosity=2)
