"""Pruebas del recuento independiente, incluidos fallos deliberados de presupuesto."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import torch

from . import controls
from .audit_flops import LIMIT, optimizer_flops, recount, trace
from .budget import cost, muon_cost
from .modeling_doryneon import DoryNeonConfig, DoryNeonForCausalLM
from .routing import measure
from .test_minigolfo import tiny
from .train import digest, save_model
from .verify import verify_config


class AuditTests(unittest.TestCase):
    def test_detect_changed_routing_or_depth_without_resized_tensors(self):
        cfg = DoryNeonConfig()
        cfg.architectures = ["DoryNeonForCausalLM"]
        cfg.auto_map = {
            "AutoConfig": "modeling_doryneon.DoryNeonConfig",
            "AutoModelForCausalLM": "modeling_doryneon.DoryNeonForCausalLM",
        }
        config = {**cfg.to_diff_dict(), "dtype": "float32"}
        verify_config(config, 4, True)
        for field, value in (("top_k_experts", 3), ("n_recurrent_loops", 1), ("window", 512)):
            with self.assertRaisesRegex(ValueError, field):
                verify_config({**config, field: value}, 4, True)

    def test_traced_ops_in_all_modes(self):
        cfg = tiny()
        net = DoryNeonForCausalLM(cfg)
        self.assertEqual(optimizer_flops(cfg), muon_cost(net))
        for loops, mixed in [(1, False), (1, True), (2, True), (3, True), (4, True)]:
            observed = trace(net, loops, mixed)
            expected = cost(cfg, loops, mixed)
            self.assertEqual(observed.pop("por_microlote", 0), expected["per_microbatch"])
            self.assertEqual(observed["gdp"], expected["gdp"])
            self.assertEqual(observed["atencion_global"] + observed["atencion_local"], expected["attention"])
            self.assertEqual(observed.total(), expected["per_token"])

    def test_reject_overspend_and_inconsistent_log(self):
        info = {
            "presupuesto": LIMIT,
            "contexto": 1000,
            "lote": 128,
            "semilla": 101,
            "muon_flops_paso": 0,
            "pasos": 1,
            "switch": 0.6,
            "microbatch": 32,
        }
        with self.assertRaisesRegex(ValueError, "límites"):
            recount(info, {(1, False): {"lineales": LIMIT // 128000 + 1}}, 0, [])
        with self.assertRaisesRegex(ValueError, "traza"):
            recount(info, {(1, False): {"lineales": 100}}, 0, [{"paso": 1, "flops": 99}])

    def test_route_counts_with_recurrence(self):
        net = DoryNeonForCausalLM(tiny()).eval()
        rows = torch.arange(5 * 16).view(5, 16)
        info = measure(net, rows)
        self.assertEqual(len(info["visitas"]), 5)
        # El prior first_only y las puertas sin entrenar anulan los incrementos posteriores.
        self.assertEqual(info["cambio_relativo_l2_por_vuelta"][1:], [0.0, 0.0, 0.0])
        for weight in info["attnres_peso_medio_entrada_nucleo_salida"]:
            self.assertAlmostEqual(weight, 1 / 3, places=6)
        for i, record in enumerate(info["visitas"]):
            self.assertEqual(sum(record["asignaciones"]), rows.numel() * 2)
            self.assertLessEqual(record["expertos_efectivos_por_entropia"], 8.00001)
            if 1 <= i < 4:
                self.assertTrue(0 <= record["fraccion_repetida"] <= 1)
            else:
                self.assertIsNone(record["fraccion_repetida"])

    def test_controls_preserve_weights_and_ignore_zip_code(self):
        net = DoryNeonForCausalLM(tiny())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, archive = root / "ck_100", root / "ck_100.zip"
            save_model(net, src, True)
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("config.json", "{}")
                z.writestr("model.safetensors", "test")
                z.writestr("modeling_dory2.py", "ignored")
            with self.assertRaisesRegex(ValueError, "release"):
                controls.prepare(src, archive, root / "controls")
            with patch.object(controls, "DORY_ZIP", digest(archive)):
                one, dory = controls.prepare(src, archive, root / "controls")
            config = json.loads((src / "config.json").read_text())
            self.assertEqual(config["n_recurrent_loops"], 4)
            config["n_recurrent_loops"] = 1
            self.assertEqual(json.loads((one / "ck_100/config.json").read_text()), config)
            self.assertEqual(digest(one / "ck_100/model.safetensors"), digest(src / "model.safetensors"))
            self.assertEqual(digest(dory / "ck_100/modeling_dory2.py"), digest(src / "modeling_dory2.py"))
