"""Fast CPU unit tests (0 CU) for patch_golfo_ultra and modeling_paola_afinidad_offline."""
from __future__ import annotations

import importlib.util
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "ref_371"))

# Load modeling_paola_afinidad_offline inside a lightweight synthetic package
# so relative imports work without requiring the full GolfoUltra checkpoint.
_pkg = types.ModuleType("_paola_pkg")
_pkg.__path__ = [str(HERE)]
sys.modules["_paola_pkg"] = _pkg

_cfg_mod = types.ModuleType("_paola_pkg.configuration_golfo_ultra")
_cfg_mod.GolfoUltraConfig = object
sys.modules["_paola_pkg.configuration_golfo_ultra"] = _cfg_mod

_gu_mod = types.ModuleType("_paola_pkg.modeling_golfo_ultra")
_gu_mod.GolfoUltraForCausalLM = object
_gu_mod.lookup_ng = lambda *a, **kw: None
_gu_mod.lookup_phrase = lambda *a, **kw: None
_gu_mod.penalize = lambda *a, **kw: None
_gu_mod.phrase_pack = lambda *a, **kw: None
sys.modules["_paola_pkg.modeling_golfo_ultra"] = _gu_mod

_spec = importlib.util.spec_from_file_location(
    "_paola_pkg.modeling_paola_afinidad_offline",
    str(HERE / "modeling_paola_afinidad_offline.py"),
)
m_off = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = m_off
_spec.loader.exec_module(m_off)

from patch_golfo_ultra import patch_modeling_golfo_ultra  # noqa: E402
from indices import pack, triple_keys  # noqa: E402


class LocalUnitTests(unittest.TestCase):
    def test_patch_golfo_ultra_clean(self):
        raw = (HERE / "ref_364" / "modeling_golfo_ultra.py").read_bytes()
        patched = patch_modeling_golfo_ultra(raw, verify_sha=True).decode("utf-8")
        self.assertNotIn("hf_hub_download", patched)
        self.assertNotIn("restore_prefix", patched)
        self.assertNotIn("register_for_auto_class", patched)
        self.assertIn("if isinstance(route, tuple):", patched)
        self.assertIn("expose: bool = False", patched)

    def test_lexical_and_double_penalty_guard(self):
        rows = np.array([[1, 2, 9, 3, 5, 1, 7], [8, 2, 9, 3, 1, 9, 2]], dtype="<u2")
        x = torch.tensor([1, 2, 9, 3, 5])
        q = torch.full((len(x), 16), -math.log(16.0))
        table = {
            "flags": torch.from_numpy(pack(rows, 16)[0]),
            "hist": torch.ones(8, 16),
            "keys": torch.from_numpy(triple_keys(rows)),
            "topics": torch.zeros(16 * 17 // 2, dtype=torch.uint8),
        }
        fields = m_off.lexical_evidence(x, q, [None], table, "ptv")

        # 1. With pen_especiales = ln(256)
        out_pen = m_off.with_lexical(x, q, fields, table, "tema-ptv", math.log(256.0))
        self.assertLess(float(out_pen.logsumexp(-1).abs().max()), 1e-6)
        # 2. With pen_especiales = 0.0 (insurance variant)
        out_nopen = m_off.with_lexical(x, q, fields, table, "tema-ptv", 0.0)
        self.assertLess(float(out_nopen.logsumexp(-1).abs().max()), 1e-6)
        # Verify special token penalty is applied ONCE (~ln 256 diff on id=0/1 vs normal)
        diff_eos = float((out_nopen[0, 0] - out_pen[0, 0]).item())
        self.assertGreater(diff_eos, 4.5)
        self.assertLess(diff_eos, 6.0)
        # Verify triple bonus still active even without ln(256)
        self.assertGreater(float(out_nopen[2, 3]), float(out_nopen[2, 7]))

    def test_causality_past_similarity_and_topic(self):
        torch.manual_seed(123)
        x = torch.tensor([1, 2, 4, 7, 3, 6, 4, 1, 3, 4, 2, 5])
        h = torch.randn(len(x), 8)
        for k in m_off.past_similarity(x, h):
            self.assertFalse(bool(k.triu().any()))
            self.assertFalse(bool(k[7:, :7].any()))
        q = torch.randn(len(x), 16).log_softmax(-1)
        a = torch.randint(0, 121, (16 * 17 // 2,), dtype=torch.uint8)
        full = m_off.topic_field(x, q, a, 12, 2)
        self.assertFalse(bool(full[7:12].any()))
        self.assertTrue(torch.allclose(full[:6], m_off.topic_field(x[:6], q[:6], a, 12, 2)))

    def test_sharded_loader_and_subfolder(self):
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ck = root / "ck_100"
            ck.mkdir()
            save_file({"a": torch.arange(4)}, str(ck / "final__model-00001-of-00002.safetensors"))
            save_file({"b": torch.arange(6)}, str(ck / "final__model-00002-of-00002.safetensors"))
            import json

            (ck / "final__model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "a": "model-00001-of-00002.safetensors",
                            "b": "model-00002-of-00002.safetensors",
                        }
                    }
                )
            )
            resolved_direct = m_off._resolve_model_dir(str(ck), {})
            resolved_sub = m_off._resolve_model_dir(str(root), {"subfolder": "ck_100"})
            self.assertEqual(resolved_direct, ck)
            self.assertEqual(resolved_sub, ck)
            loaded = m_off._load_sharded_dict(resolved_sub, "final__")
            self.assertTrue(torch.equal(loaded["a"], torch.arange(4)))
            self.assertTrue(torch.equal(loaded["b"], torch.arange(6)))


if __name__ == "__main__":
    unittest.main()
