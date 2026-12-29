#!/usr/bin/env python3
"""Pruebas de los scripts de diagnóstico con datos sintéticos sobre el examen real.

Genera ejecuciones de lm-eval ficticias (results_*.json + samples_*.jsonl con el
formato de lm-eval 0.4.13) usando los metadatos reales de los 600 documentos del
examen v1.2 y loglikelihoods sintéticas con propiedades conocidas, y comprueba:
  1. la réplica del ventaneo de lm-eval (casos conocidos ejecutados contra el
     código real de lm-eval 0.4.13),
  2. la reconstrucción de bytes por token,
  3. diagnostico_bpb.py: BPB por lengua/fuente, cruce con results, validación
     (rechaza --limit, prefix_token_id ausente, recuentos incorrectos),
  4. bootstrap_pareado.py: detecta una mejora conocida en un estrato con IC que
     excluye el 0, y da ICs de una sola ejecución,
  5. detección de cambio de ganador al excluir los top-K textos más largos,
  6. opciones de bpb_por_posicion.py (--dtype, --trust-remote-code, directorio de
     --salida) y las tablas de comparar_posicion.py.

Uso:  python -m unittest discover -s tests -v  (desde la raíz del repo).
      También vale: python tests/test_diagnosticos.py [--repo RUTA]
Solo biblioteca estándar + `tokenizers`. No necesita torch ni GPU.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parents[1] / "evals/bpb_heldout/tools"
sys.path.insert(0, str(TOOLS))
from contexto_core import (LANGS, LN2, PESOS, resumen_ventanas, tabla_bytes_token, ventanas_doc)


def cargar_docs_reales(repo):
    docs = []
    for lang in LANGS:
        p = repo / "evals" / "bpb_heldout" / "data" / f"bpb_{lang}.jsonl"
        for linea in p.read_text(encoding="utf-8").splitlines():
            if linea.strip():
                docs.append(json.loads(linea))
    return docs


def escribir_run(directorio, docs, ll_por_doc, prefix="pretrained=/fake,prefix_token_id=1",
                 limit=None, n_samples_override=None, version_tarea=1.2,
                 nombre="results_2026-12-28T00-00-00.json"):
    """Escribe una ejecución sintética con formato lm-eval 0.4.13.

    ll_por_doc: dict id -> loglikelihood en nats.
    """
    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)
    por_lang = {l: [d for d in docs if d["lang"] == l] for l in LANGS}
    results, n_samples = {}, {}
    for lang in LANGS:
        task = f"spanislm_bpb_{lang}"
        ds = por_lang[lang]
        bits = sum(-ll_por_doc[d["id"]] / LN2 for d in ds)
        bytes_ = sum(len(d["text"].encode("utf-8")) for d in ds)
        bpb = bits / bytes_
        results[task] = {"bits_per_byte,none": bpb, "byte_perplexity,none": math.exp(bits / bytes_ * LN2),
                         "word_perplexity,none": 1.0, "alias": task}
        n = n_samples_override.get(lang, len(ds)) if n_samples_override else len(ds)
        n_samples[task] = {"original": n, "effective": n}
        with open(directorio / f"samples_{task}_2026-12-28T00-00-00.jsonl", "w", encoding="utf-8") as f:
            for i, d in enumerate(ds):
                ll = ll_por_doc[d["id"]]
                nbytes = len(d["text"].encode("utf-8"))
                nwords = len(d["text"].split())
                muestra = {
                    "doc_id": i, "doc": d, "target": d["text"],
                    "arguments": {"gen_args_0": {"arg_0": d["text"]}},
                    "resps": [[ll]], "filtered_resps": [[ll]], "filter": "none",
                    "metrics": ["word_perplexity", "byte_perplexity", "bits_per_byte"],
                    "doc_hash": "x", "prompt_hash": "x", "target_hash": "x",
                    "word_perplexity": [ll, nwords], "byte_perplexity": [ll, nbytes],
                    "bits_per_byte": [ll, nbytes],
                }
                f.write(json.dumps(muestra, ensure_ascii=False) + "\n")
    results_doc = {
        "config": {"model_args": prefix, "limit": limit, "samples": None,
                   "tasks": [f"spanislm_bpb_{l}" for l in LANGS]},
        "results": results, "n-samples": n_samples,
        "versions": {f"spanislm_bpb_{l}": version_tarea for l in LANGS},
    }
    (directorio / nombre).write_text(json.dumps(results_doc), encoding="utf-8")
    return results_doc


def ll_sinteticas(docs, bpb_por_lang, ruido=0.0, semilla=7, mejora_estrato=None):
    """loglikelihood sintética por doc: bits = bpb_lang * bytes * (1+ruido)."""
    rng = random.Random(semilla)
    out = {}
    for d in docs:
        bpb = bpb_por_lang[d["lang"]]
        factor = 1.0 + (rng.uniform(-ruido, ruido) if ruido else 0.0)
        if mejora_estrato:
            lang, ss, mejora = mejora_estrato
            if d["lang"] == lang and d.get("source_set") == ss:
                factor *= (1.0 - mejora)
        nbytes = len(d["text"].encode("utf-8"))
        out[d["id"]] = -LN2 * bpb * nbytes * factor
    return out


def ejecutar(script, *args):
    return subprocess.run([sys.executable, str(TOOLS / script), *args],
                          capture_output=True, encoding="utf-8",
                          env={**os.environ, "PYTHONUTF8": "1"})


class TestVentaneo(unittest.TestCase):
    """Casos esperados obtenidos ejecutando el código real de lm-eval 0.4.13."""

    def test_casos_conocidos(self):
        esperados = {
            1: [(1, 1)],
            500: [(1, 500)],
            1000: [(1, 1000)],
            1001: [(1, 1000), (1000, 1)],
            1500: [(1, 1000), (501, 500)],
            2000: [(1, 1000), (1, 1000)],
            2500: [(1, 1000), (1, 1000), (501, 500)],
            3000: [(1, 1000), (1, 1000), (1, 1000)],
        }
        for n, esp in esperados.items():
            nw, ws = resumen_ventanas(n)
            self.assertEqual(nw, len(esp), f"N={n}")
            self.assertEqual(ws, esp, f"N={n}")

    def test_rangos_consecutivos_y_disjuntos(self):
        rng = random.Random(3)
        for n in [rng.randrange(1, 5000) for _ in range(50)]:
            ids = list(range(10000, 10000 + n))  # ids que no colisionan con el prefix (1)
            ws = ventanas_doc(ids)
            cubierto = []
            for w in ws:
                self.assertEqual(w["cont"], ids[w["ini"]:w["fin"]])
                # contexto y continuación disjuntos
                self.assertEqual(set(w["ctx"]) & set(w["cont"]), set())
                cubierto.extend(range(w["ini"], w["fin"]))
            self.assertEqual(cubierto, list(range(n)))


class TestBytesPorToken(unittest.TestCase):
    def test_suma_bytes_en_docs_reales(self):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(REPO / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"))
        bl = tabla_bytes_token(tok)
        docs = cargar_docs_reales(REPO)
        # una muestra determinista: el más largo de cada lengua + 5 aleatorios
        rng = random.Random(11)
        muestra = []
        for l in LANGS:
            ds = [d for d in docs if d["lang"] == l]
            muestra.append(max(ds, key=lambda d: len(d["text"])))
        muestra += rng.sample(docs, 5)
        for d in muestra:
            enc = tok.encode(d["text"])
            self.assertEqual(sum(bl[t] for t in enc.ids), len(d["text"].encode("utf-8")), d["id"])


class TestPosicionContraLmEval(unittest.TestCase):
    """Compara el cómputo por token de bpb_por_posicion.py con el slicing exacto de
    lm-eval 0.4.13 (_select_cont_toks: logits[inplen-contlen:inplen]) sobre un modelo
    aleatorio pequeño. Se salta si no hay torch/transformers."""

    def setUp(self):
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            self.skipTest("torch/transformers no disponibles")

    def test_nll_por_token_coincide_con_lm_eval(self):
        import torch
        from tokenizers import Tokenizer
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

        from contexto_core import ventanas_doc

        torch.manual_seed(0)
        cfg = GPTNeoXConfig(vocab_size=16384, hidden_size=64, num_hidden_layers=2,
                            num_attention_heads=4, intermediate_size=128,
                            max_position_embeddings=1000, rotary_pct=1.0)
        model = GPTNeoXForCausalLM(cfg).eval()
        L = 1000
        tok = Tokenizer.from_file(str(REPO / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"))
        docs = cargar_docs_reales(REPO)
        # un doc corto, uno de ~1500 tokens y el más largo de gl
        por_lang = {l: [d for d in docs if d["lang"] == l] for l in LANGS}
        elegidos = [min(por_lang["es"], key=lambda d: len(d["text"])),
                    min(por_lang["ca"], key=lambda d: abs(len(tok.encode(d["text"]).ids) - 1500)),
                    max(por_lang["gl"], key=lambda d: len(d["text"]))]
        for d in elegidos:
            ids = tok.encode(d["text"]).ids
            ws = ventanas_doc(ids, max_seq_len=L, prefix_token=1)
            with torch.no_grad():
                for w in ws:
                    full = w["ctx"] + w["cont"]
                    inp = full[-(L + 1):][:-1]
                    start = max(0, len(full) - (L + 1))
                    x = torch.tensor([inp], dtype=torch.long)
                    logits = torch.log_softmax(model(x).logits.float(), dim=-1)[0]
                    inplen = len(inp)
                    k = len(w["cont"])
                    c = len(w["ctx"])
                    # (a) mi mapeo: pos = c + j - 1 - start
                    for j, tid in enumerate(w["cont"]):
                        pos = c + j - 1 - start
                        nll_mio = -float(logits[pos, tid])
                        # (b) slicing de lm-eval: logits[inplen-k : inplen] gathered en cont
                        nll_lmeval = -float(logits[inplen - k + j, tid])
                        self.assertAlmostEqual(nll_mio, nll_lmeval, places=5,
                                               msg=f"doc {d['id']} ventana j={j}")


class TestDiagnosticoYBootstrap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = REPO
        cls.docs = cargar_docs_reales(REPO)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        # ejecución A: BPB conocida por lengua, con ruido por documento
        cls.bpb_a = {"es": 1.05, "ca": 1.17, "gl": 1.23, "eu": 1.34}
        cls.ll_a = ll_sinteticas(cls.docs, cls.bpb_a, ruido=0.15, semilla=7)
        cls.run_a = cls.base / "runA"
        escribir_run(cls.run_a, cls.docs, cls.ll_a)
        # ejecución B: mejora del 8 % en bits solo en gl/persus_v1
        cls.ll_b = ll_sinteticas(cls.docs, cls.bpb_a, ruido=0.15, semilla=7,
                                 mejora_estrato=("gl", "persus_v1", 0.08))
        cls.run_b = cls.base / "runB"
        escribir_run(cls.run_b, cls.docs, cls.ll_b)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_diagnostico_basico(self):
        out = self.base / "diag.json"
        r = ejecutar("diagnostico_bpb.py", "--run", str(self.run_a), "--repo", str(self.repo),
                     "--json", str(out), "--docs-salida", str(self.base / "docs.csv"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = json.loads(out.read_text())
        self.assertEqual(res["validacion"]["errores"], [])
        # BPB por lengua cercana a la sintética (el ruido por doc promedia)
        for l in LANGS:
            self.assertAlmostEqual(res["bpb_por_lengua"][l]["bpb"], self.bpb_a[l], delta=0.03)
            self.assertAlmostEqual(res["cruce_results"][l], 0.0, delta=1e-9)
        # 8 valores lengua x source_set
        self.assertEqual(len(res["bpb_lengua_source"]), 8)
        self.assertIn("gl/persus_v1", res["bpb_lengua_source"])
        # ponderado coherente con los pesos
        esp = sum(PESOS[l] * res["bpb_por_lengua"][l]["bpb"] for l in LANGS)
        self.assertAlmostEqual(res["ponderado"], esp, delta=1e-9)
        # sensibilidad presente
        self.assertIn("sensibilidad", res)
        # CSV por documento con 600 filas
        lineas = (self.base / "docs.csv").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lineas), 601)

    def test_validacion_rechaza_limit(self):
        run = self.base / "runLimit"
        escribir_run(run, self.docs, self.ll_a, limit=2)
        r = ejecutar("diagnostico_bpb.py", "--run", str(run), "--repo", str(self.repo))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("limit", r.stdout)

    def test_validacion_rechaza_sin_prefix(self):
        run = self.base / "runSinPrefix"
        escribir_run(run, self.docs, self.ll_a, prefix="pretrained=/fake")
        r = ejecutar("diagnostico_bpb.py", "--run", str(run), "--repo", str(self.repo))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("prefix_token_id", r.stdout)

    def test_validacion_rechaza_recuento_incorrecto(self):
        run = self.base / "runMalCount"
        escribir_run(run, self.docs, self.ll_a, n_samples_override={"es": 100})
        r = ejecutar("diagnostico_bpb.py", "--run", str(run), "--repo", str(self.repo))
        self.assertNotEqual(r.returncode, 0)

    def test_validacion_rechaza_version_incorrecta(self):
        # como bpb_ponderado.py: la versión de tarea debe coincidir con el manifiesto
        run = self.base / "runVersion11"
        escribir_run(run, self.docs, self.ll_a, version_tarea=1.1)
        r = ejecutar("diagnostico_bpb.py", "--run", str(run), "--repo", str(self.repo))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("versión", r.stdout)
        r = ejecutar("bootstrap_pareado.py", "--run-a", str(run), "--repo", str(self.repo))
        self.assertNotEqual(r.returncode, 0)

    def test_bootstrap_detecta_mejora_en_estrato(self):
        out = self.base / "boot.json"
        r = ejecutar("bootstrap_pareado.py", "--run-a", str(self.run_a), "--run-b", str(self.run_b),
                     "--repo", str(self.repo), "--replicates", "2000", "--json", str(out))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = json.loads(out.read_text())
        # en gl/persus_v1 B es mejor: delta = A - B > 0 y el IC95 excluye el 0
        inf = res["por_estrato"]["gl/persus_v1"]
        self.assertGreater(inf["punto"], 0)
        self.assertGreater(inf["ic95"][0], 0)
        self.assertGreater(inf["p_delta_positivo"], 0.95)
        # en los demás estratos no hay mejora sistemática: el IC cubre el 0
        for nom, inf2 in res["por_estrato"].items():
            if nom != "gl/persus_v1":
                self.assertLessEqual(inf2["ic95"][0], 0.0 + 1e-9, nom)
                self.assertGreaterEqual(inf2["ic95"][1], 0.0 - 1e-9, nom)
        # delta de lengua gl positiva
        self.assertGreater(res["por_lengua"]["gl"]["punto"], 0)

    def test_bootstrap_una_sola_ejecucion(self):
        out = self.base / "boot1.json"
        r = ejecutar("bootstrap_pareado.py", "--run-a", str(self.run_a), "--repo", str(self.repo),
                     "--replicates", "1000", "--json", str(out))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = json.loads(out.read_text())
        for l in LANGS:
            inf = res["por_lengua"][l]
            self.assertLessEqual(inf["ic95"][0], inf["punto"])
            self.assertGreaterEqual(inf["ic95"][1], inf["punto"])
        self.assertIn("ponderado", res)

    def test_cambio_de_ganador_al_excluir_top5(self):
        # A: BPB 1.0 en todo. B: 0.3 en los top-5 por bytes de cada lengua, 1.05 en el resto.
        # B gana el ponderado completo; al excluir los top-5 gana A.
        docs = self.docs
        top5 = set()
        for l in LANGS:
            ds = sorted([d for d in docs if d["lang"] == l],
                        key=lambda d: -len(d["text"].encode("utf-8")))[:5]
            top5.update(d["id"] for d in ds)
        ll_a = {d["id"]: -LN2 * 1.0 * len(d["text"].encode("utf-8")) for d in docs}
        ll_b = {}
        for d in docs:
            bpb = 0.3 if d["id"] in top5 else 1.05
            ll_b[d["id"]] = -LN2 * bpb * len(d["text"].encode("utf-8"))
        run_a2, run_b2 = self.base / "runA2", self.base / "runB2"
        escribir_run(run_a2, docs, ll_a)
        escribir_run(run_b2, docs, ll_b)
        out = self.base / "diag2.json"
        r = ejecutar("diagnostico_bpb.py", "--run", str(run_a2), "--comparar", str(run_b2),
                     "--repo", str(self.repo), "--json", str(out))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = json.loads(out.read_text())
        comp = res["comparacion"]["ponderado"]
        self.assertEqual(comp["gana"], "B")          # B gana con todo el examen
        self.assertEqual(comp["gana_sin_top"], "A")  # A gana sin los top-5
        self.assertTrue(comp["cambia_ganador"])


class TestOpcionesBpbPorPosicion(unittest.TestCase):
    """--dtype, --trust-remote-code y creación del directorio de --salida."""

    def test_ayuda_lista_las_opciones(self):
        # parse_args va antes de importar torch: --help funciona sin torch
        r = ejecutar("bpb_por_posicion.py", "--help")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("--dtype", r.stdout)
        self.assertIn("--trust-remote-code", r.stdout)

    def test_dtype_invalido_se_rechaza(self):
        r = ejecutar("bpb_por_posicion.py", "--modelo", "x", "--repo", str(REPO), "--dtype", "int8")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--dtype", r.stderr)

    def test_extremo_a_extremo_con_modelo_pequeno(self):
        try:
            import torch
            from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        except ImportError:
            self.skipTest("torch/transformers no disponibles")
        torch.manual_seed(0)
        cfg = GPTNeoXConfig(vocab_size=16384, hidden_size=32, num_hidden_layers=1,
                            num_attention_heads=2, intermediate_size=64,
                            max_position_embeddings=1000, rotary_pct=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            modelo = Path(tmp) / "modelo"
            GPTNeoXForCausalLM(cfg).to(torch.bfloat16).save_pretrained(modelo)
            salida = Path(tmp) / "no" / "existe" / "pos.json"
            r = ejecutar("bpb_por_posicion.py", "--modelo", str(modelo), "--repo", str(REPO),
                         "--device", "cpu", "--dtype", "float32", "--trust-remote-code",
                         "--limite-docs", "1", "--batch-size", "8", "--salida", str(salida))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertNotIn("AVISO", r.stdout)
            res = json.loads(salida.read_text(encoding="utf-8"))
            self.assertEqual(res["docs_procesados"], len(LANGS))
            self.assertEqual(res["max_seq_len"], 1000)
            for l in LANGS:
                self.assertGreater(res["por_lengua"][l]["bpb"], 0)


def json_posicion(bpb_lengua, factor_pos=None):
    """JSON mínimo con la forma de la salida de bpb_por_posicion.py.

    bpb_lengua: {lengua: bpb}. factor_pos: {grupo: factor} multiplica el BPB por decil."""
    factor_pos = factor_pos or {}
    bytes_lengua = {"es": 4000, "ca": 2000, "gl": 1000, "eu": 3000}

    def celda(bpb, nbytes):
        return {"bits": bpb * nbytes, "bytes": nbytes, "n_tokens": nbytes // 4, "bpb": bpb}

    res = {"por_lengua": {}, "por_posicion_ventana": {}, "por_longitud_doc": {}}
    bits = nbytes = 0
    for l, b in bpb_lengua.items():
        n = bytes_lengua[l]
        res["por_lengua"][l] = celda(b, n)
        bits, nbytes = bits + b * n, nbytes + n
        for g in ("pos0-99", "pos900-999"):
            res["por_posicion_ventana"][f"{l}/{g}"] = celda(b * factor_pos.get(g, 1.0), n // 2)
        res["por_longitud_doc"][f"{l}/<=1000"] = celda(b, n)
    res["total"] = {"bits": bits, "bytes": nbytes, "n_tokens": nbytes // 4, "bpb": bits / nbytes}
    return res


class TestCompararPosicion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import comparar_posicion
        cls.cp = comparar_posicion
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.bpb_a = {"es": 1.0, "ca": 1.2, "gl": 1.3, "eu": 1.4}
        cls.bpb_b = {l: b - 0.05 for l, b in cls.bpb_a.items()}
        cls.a, cls.b = base / "a.json", base / "b.json"
        cls.a.write_text(json.dumps(json_posicion(cls.bpb_a)), encoding="utf-8")
        cls.b.write_text(json.dumps(json_posicion(cls.bpb_b, {"pos900-999": 1.1})), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def fila(self, md, etiqueta):
        filas = [x for x in md.splitlines() if x.startswith(f"| {etiqueta} |")]
        self.assertTrue(filas, etiqueta)
        return [c.strip() for c in filas[0].strip("|").split("|")][1:]

    def test_ponderado_y_deltas(self):
        md = self.cp.tablas(self.cp.cargar([f"Base={self.a}", f"Nuevo (W=0)={self.b}"]))
        pond_a = sum(PESOS[l] * self.bpb_a[l] for l in LANGS)
        celdas = self.fila(md, "**ponderado**")
        self.assertEqual(celdas[0], f"**{pond_a:.4f}**".replace(".", ","))
        self.assertEqual(celdas[2], "**-0,0500**")  # Δ = modelo − referencia
        self.assertIn("Nuevo (W=0)", md)            # el nombre puede contener "="
        for l in LANGS:
            self.assertEqual(self.fila(md, l)[2], "-0,0500")

    def test_vistas_por_posicion(self):
        md = self.cp.tablas(self.cp.cargar([f"Base={self.a}", f"Nuevo={self.b}"]))
        filas = [x for x in md.splitlines() if x.startswith("| pos900-999 |")]
        self.assertEqual(len(filas), 3)  # agregado, ponderado y por lengua
        # ponderado del decil: 0,4·0,95·1,1 + 0,2·(1,15 + 1,25 + 1,35)·1,1
        esp = sum(PESOS[l] * self.bpb_b[l] * 1.1 for l in LANGS)
        celdas = [c.strip() for c in filas[1].strip("|").split("|")]
        self.assertEqual(celdas[2], f"{esp:.4f}".replace(".", ","))
        # los deciles salen ordenados por posición
        self.assertLess(md.index("| pos0-99 |"), md.index("| pos900-999 |"))

    def test_argumentos_invalidos(self):
        with self.assertRaises(SystemExit):
            self.cp.cargar([f"Base={self.a}"])          # hace falta al menos dos modelos
        with self.assertRaises(SystemExit):
            self.cp.cargar([str(self.a), str(self.b)])  # falta NOMBRE=


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(REPO))
    args, restantes = ap.parse_known_args()
    REPO = Path(args.repo)
    unittest.main(argv=[sys.argv[0]] + restantes, verbosity=2)
