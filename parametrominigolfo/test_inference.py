import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM

from .compare import read
from .inference import check_source, evaluate_fp32, prepare_pair, summarize
from .modeling_doryneon import DoryNeonForCausalLM
from .test_minigolfo import tiny
from .train import digest, save_model


class InferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.src = self.folder / "src"
        net = DoryNeonForCausalLM(tiny())
        with torch.no_grad():
            net.seam.exit_gate.bias.fill_(0.1)
        save_model(net, self.src, True)

    @torch.inference_mode()
    def test_only_depth_changes(self):
        cfg = read(self.src / "config.json")
        prepare_pair(self.src, self.folder)
        inputs = torch.randint(0, cfg["vocab_size"], (2, 19))
        outputs = {}
        for k in (1, 4):
            folder = self.folder / f"k{k}" / "ck_100"
            self.assertEqual(read(folder / "config.json"), {**cfg, "n_recurrent_loops": k})
            self.assertEqual(digest(folder / "model.safetensors"), digest(self.src / "model.safetensors"))
            net = AutoModelForCausalLM.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
            outputs[k] = net(inputs).logits
        torch.testing.assert_close(net(inputs, num_loops=1).logits, outputs[1], rtol=0, atol=0)
        self.assertFalse(torch.equal(outputs[1], outputs[4]))
        self.assertEqual(read(self.src / "config.json"), cfg)

    def test_reject_modified_code(self):
        (self.src / "modeling_doryneon.py").write_text("# modificado")
        with self.assertRaisesRegex(ValueError, "código"):
            check_source(self.src)

    def test_separate_evaluations(self):
        dest = self.folder / "precision"
        with patch("parametrominigolfo.inference.subprocess.run") as run:
            evaluate_fp32(self.src, dest, batch_size=2, device="cpu")
            self.assertEqual(run.call_count, 2)
            for call, name in zip(run.call_args_list, ("eval_k1", "eval_bpb"), strict=True):
                cmd = call.args[0]
                self.assertIn("dtype=float32,trust_remote_code=True", cmd)
                self.assertIn("--log-samples", cmd)
                self.assertIn(str((dest / name).resolve()), cmd)
                self.assertNotIn("--limit", cmd)
            (dest / "eval_bpb").mkdir()
            with self.assertRaises(FileExistsError):
                evaluate_fp32(self.src, dest)
            self.assertEqual(run.call_count, 2)

    def test_timing_summary(self):
        result = summarize({4: [2, 5, 6, 9]}, tokens=16000)["4"]
        self.assertEqual(result["ms_mediana"], 5.5)
        self.assertEqual(result["tokens_por_s"], round(16_000_000 / 5.5))
        for bad in ([], [0], [1, -3], [float("inf")], [float("nan")]):
            with self.assertRaises(ValueError):
                summarize({1: bad}, tokens=16000)
