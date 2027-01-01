import io
import json
import os
import tempfile
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "leaderboard"))
import comun
import generar
import pesos
import piloto
import requisitos
import revisar_pr


class Requisitos(unittest.TestCase):
    def setUp(self):
        self.d = dict(comun.comprobar(ROOT / "leaderboard/referencia/baseline"), base="baseline",
                      codigo="https://github.com/org/modelo/commit/" + "a" * 40,
                      referencia=False, pr=10, clave="pr-10")
        self.config = dict(model_type="gpt_neox", max_position_embeddings=1000, vocab_size=16384,
                           eos_token_id=1, bos_token_id=0)
        self.archivos = {}
        for corte in comun.CORTES:
            for nombre in ("config.json", "model.safetensors", "tokenizer.json"):
                ruta = f"{corte}/{nombre}"
                self.archivos[ruta] = dict(rfilename=ruta, size=20, blobId=pesos.TOKENIZADOR if nombre == "tokenizer.json" else nombre)

    def consultar(self, url):
        if "/api/models/" in url:
            return dict(sha=self.d["pesos"]["revision"], siblings=list(self.archivos.values()))
        if url.endswith("/config.json"):
            return self.config
        return {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}

    def test_cinco_cortes_y_config_compartida(self):
        with patch("pesos.consultar", side_effect=self.consultar) as consulta:
            pesos.validar_pesos(self.d["pesos"])
            self.assertEqual(consulta.call_count, 2)

    def test_sin_subcarpetas_ni_tokenizador_distinto(self):
        self.archivos["ck_010/config.json"]["rfilename"] = "seed-101/ck_010/config.json"
        self.archivos["ck_025/tokenizer.json"]["blobId"] = "otro"
        del self.archivos["ck_075/model.safetensors"]
        with patch("pesos.consultar", side_effect=self.consultar), self.assertRaisesRegex(ValueError, "ck_010.*ck_025.*ck_075"):
            pesos.validar_pesos(self.d["pesos"])

    def test_fragmentos_y_codigo_local(self):
        for nombre in ("model.safetensors.index.json", "model-00001-of-00002.safetensors", "modelo.py"):
            self.archivos[nombre] = dict(rfilename="ck_100/" + nombre, size=10, blobId=nombre)
        del self.archivos["ck_100/model.safetensors"]
        with patch("pesos.consultar", side_effect=self.consultar):
            with self.assertRaisesRegex(ValueError, "fragmentos"):
                pesos.validar_pesos(self.d["pesos"])
            self.archivos["parte2"] = dict(rfilename="ck_100/model-00002-of-00002.safetensors", size=10)
            pesos.validar_pesos(self.d["pesos"])
            self.config["auto_map"] = {"AutoModelForCausalLM": "org/otro--modelo.Modelo"}
            with self.assertRaisesRegex(ValueError, "módulo Python"):
                pesos.validar_pesos(self.d["pesos"])

    def test_errores_temporales_no_recalculan_puestos(self):
        with patch("pesos.urlopen", side_effect=HTTPError("", 429, "", {}, None)), patch("pesos.time.sleep"):
            with self.assertRaises(RuntimeError):
                pesos.consultar("https://huggingface.co/prueba")

    def test_commit_real_y_ventana(self):
        with patch("requisitos.urlopen", return_value=io.BytesIO(b"a" * 40)):
            requisitos.validar_codigo(self.d["codigo"])
        with self.assertRaisesRegex(ValueError, "40 caracteres"):
            requisitos.validar_codigo(self.d["codigo"][:-4])
        self.config["max_position_embeddings"] = 2048
        with patch("pesos.consultar", side_effect=self.consultar), self.assertRaisesRegex(ValueError, "ventana"):
            pesos.validar_pesos(self.d["pesos"])

    def test_exclusion_en_ambas_tablas_y_ficha(self):
        envios = {"pr-10": self.d}
        with patch("requisitos.validar_codigo"), patch("requisitos.validar_pesos", side_effect=ValueError("falta ck_010")):
            requisitos.revisar_envios(envios, {})
        self.assertEqual(generar.clasificacion(envios), [])
        self.assertEqual(piloto.candidaturas(envios), [])
        self.assertIn("| — |", generar.tabla([self.d], envios, set()))
        envios["baseline"] = dict(self.d, referencia=True, clave="baseline", pr=None)
        ficha = generar.comentarios(envios, {10: dict(state="OPEN", isDraft=False)}, set())[10]
        self.assertIn("Sin puesto", ficha)
        self.assertIn("ck", ficha)

    def test_ficha_no_sustituye_una_pr_de_envio(self):
        carpeta = "leaderboard/envios/2026-S53/baseline"
        pr = dict(number=10, body="", solo_altas=False, rutas=[carpeta + "/envio.json"])
        with patch("revisar_pr.formal", return_value=self.d):
            self.assertIn("solo su carpeta", revisar_pr.revisar(pr))
        for cambio in (dict(hiperparametros={"RELLENAR": "texto"}), dict(autores=["Ada", "@ada"]),
                       dict(tokens=501000000), dict(parametros=dict(activos=0, totales=1))):
            with self.assertRaises(ValueError):
                requisitos.validar({**self.d, **cambio}, self.d["semana"])

    def test_cache_solo_reutiliza_revisiones_correctas_y_no_omite_reglas_locales(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, MINIGOLFO_CACHE=tmp), \
                patch("requisitos.validar_codigo"), patch("requisitos.validar_pesos") as validar:
            semana = self.d["semana"]
            requisitos.validar(self.d, semana)
            requisitos.validar(self.d, semana)
            validar.assert_called_once()
            with self.assertRaises(ValueError):
                requisitos.validar(self.d, "2024-S02")
            self.d["pesos"]["revision"] = "b" * 40
            validar.side_effect = ValueError("no existe")
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "no existe"):
                    requisitos.validar(self.d, semana)
            self.assertEqual(validar.call_count, 3)
