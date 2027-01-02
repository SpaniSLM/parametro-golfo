"""CPU-only tests. Set GATE_KIT to check the release source too."""
import ast
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

import fit_gate as fit
import gate
import verify_release as audit

HERE = Path(__file__).resolve().parent


def sample_result():
    return {
        "config": {"batch_size": 2, "model_dtype": "torch.float32",
                   "model_args": {"prefix_token_id": 1}},
        "max_length": 1000, "lm_eval_version": "0.4.13", "transformers_version": "4.57.6",
        "versions": {f"spanislm_bpb_{k}": "1.2" for k in audit.COUNTS},
        "n-samples": {f"spanislm_bpb_{k}": {"original": n, "effective": n}
                      for k, n in audit.COUNTS.items()},
        "results": {f"spanislm_bpb_{k}": {"bits_per_byte,none": 1. if k == "es" else 2.}
                    for k in audit.COUNTS},
    }


class AuditTests(unittest.TestCase):
    def test_scoring(self):
        self.assertAlmostEqual(audit.score(sample_result())[1], 1.6)
        self.assertEqual(audit.ESTIMATE, 299_739_396_202_752_000)

    def test_rejects_wrong_prefix_or_partial_results(self):
        for prefix in (0, 2, True, "1"):
            result = sample_result()
            result["config"]["model_args"]["prefix_token_id"] = prefix
            with self.assertRaises(ValueError):
                audit.score(result)
        for key, value in [("samples", [4, 5]), ("limit", 2)]:
            result = sample_result()
            result["config"][key] = value
            with self.assertRaises(ValueError):
                audit.score(result)
        result = sample_result()
        result["n-samples"]["spanislm_bpb_eu"]["effective"] -= 1
        with self.assertRaises(ValueError):
            audit.score(result)

    def test_detects_altered_files(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            kit = Path(tmp)
            (kit / "checks.json").write_text('{"a":"bad"}', encoding="utf-8")
            (kit / "a").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                audit.check_package(kit)
            with self.assertRaises(ValueError):
                fit.pinned_file(fit.SOURCE, kit / "a", True)

    def test_order_and_weights(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            path = Path(tmp) / "rows.parquet"
            n = audit.ROWS + 2
            values = pa.array([[i] * 1001 for i in range(n)], type=pa.list_(pa.int16()))
            pq.write_table(pa.table({"tokens": values, "lang": ["es", "gl", "ca", "eu"]
                                     + ["es"] * (n - 4)}), path)
            x, weights = fit.training_data(path, 1, device="cpu")
            self.assertTrue(torch.equal(x[:, 0], torch.arange(1, audit.ROWS + 1)))
            torch.testing.assert_close(weights[:4], torch.tensor([2., 2., 2., 4/7]))

    def test_calibration_updates_gate_only(self):
        class FakeBase(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.arange(8).float() / 4)

            def forward(self, input_ids):
                logits = self.bias.log_softmax(0).expand(*input_ids.shape, 8)
                return SimpleNamespace(logits=logits)

        model = FakeBase()
        index = {"position": torch.tensor([3]), "corpus": torch.zeros(5, dtype=torch.int16),
                 "offset": torch.tensor([0, 1])}
        x = torch.zeros(2, 8, dtype=torch.long)
        current, avg, opt = fit.initialize("cpu")
        before = fit.state(current)
        history = fit.update(model, index, current, avg, opt, x, fit.row_weights(["es", "ca"], "cpu"))
        self.assertIsNone(model.bias.grad)
        self.assertGreater(history[2], 0.)
        self.assertAlmostEqual(history[0], history[1], places=5)
        self.assertGreater(fit.difference(fit.state(avg), before), 0.)
        torch.testing.assert_close(avg.net[-1].weight, current.net[-1].weight * .02)
        self.assertTrue(all(not p.requires_grad for p in avg.parameters()))
        fit.update(model, index, current, avg, opt, x, fit.row_weights(["es", "gl"], "cpu"))
        self.assertTrue(all(int(state["step"]) == 2 for state in opt.state.values()))

    @unittest.skipUnless(os.environ.get("GATE_KIT"), "Set GATE_KIT to the extracted kit")
    def test_source_matches_scored_export(self):
        kit = Path(os.environ["GATE_KIT"])
        audit.check_model(kit, "ck_050")

        def definitions(path):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            return {node.name: ast.dump(node) for node in tree.body
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef))}

        local = definitions(Path(gate.__file__))
        released = definitions(kit / "assets" / "ck_050" / "modeling_w7ngj.py")
        self.assertEqual(set(local), {"hash4", "lookup", "_change", "feature_pack", "Gate"})
        for name in local:
            self.assertEqual(local[name], released[name])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
