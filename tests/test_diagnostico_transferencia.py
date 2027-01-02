#!/usr/bin/env python3
"""Pruebas unitarias de diagnostico_transferencia.py y panel_transferencia.py.

Cubre:
  1. Clasificador de repetición 2/3/4-grama (bordes, solapes, multiventana,
     sin lookahead y equivalencia contra implementación de fuerza bruta).
  2. Auditoría GGUF/llama.cpp sobre archivos .safetensors reales sintéticos:
     d=768 denso (0 % fallback), d=512 MoE (0 % fallback, router excluido) y
     d=640 Qwen3 (porcentaje exacto de fallback Q4_0), más shards y auto_map.
  3. Rechazo de seguridad ante auto_map sin --codigo-revisado (unidad y CLI)
     y rechazo de referencias externas '--'.
  4. Bootstrap pareado estratificado (--comparar-json): determinismo, aritmética
     exacta de deltas, señal plantada en una celda 2×2 y FLORES.
  5. Integridad del manifiesto de 11 checkpoints y renderizado del resumen del panel.

Ejecución:
  python3 -m unittest discover -s tests -p "test_diagnostico_transferencia.py" -v
  o con pytest: pytest tests/test_diagnostico_transferencia.py -v
"""
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
TOOLS_DIR = RAIZ / "evals" / "bpb_heldout" / "tools"
SCRIPTS_DIR = RAIZ / "scripts"
sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from diagnostico_transferencia import (  # noqa: E402
    BPW_EMB_Q4_K,
    BPW_FALLBACK_Q4_0,
    BPW_FP32,
    BPW_TQ2_0,
    LANGS,
    PESOS,
    audit_gguf_deployability,
    clasificar_repeticiones_ventana,
    comparar_jsons,
    construir_resumen_examen,
    verificar_seguridad_modelo,
)
from panel_transferencia import (  # noqa: E402
    PANEL,
    construir_comando_eval,
    construir_resumen_y_bootstraps,
    generar_resumen_markdown,
    resolver_dir_checkpoint,
    seleccionar_modelos,
)


def _escribir_safetensors_sintetico(ruta, shapes_dict, dtype="BF16"):
    """Escribe un archivo .safetensors válido usando solo biblioteca estándar."""
    elem_bytes = 2 if dtype in ("BF16", "F16") else 4
    header = {}
    offset = 0
    for nombre, shape in shapes_dict.items():
        n_bytes = math.prod(shape) * elem_bytes
        header[nombre] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + n_bytes],
        }
        offset += n_bytes
    header_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Rellenar con espacios a múltiplo de 8 como exige la especificación safetensors
    pad = (8 - (len(header_json) % 8)) % 8
    header_json += b" " * pad
    with open(ruta, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_json)))
        fh.write(header_json)
        # No necesitamos gigabytes en disco para probar lectura de cabeceras;
        # escribir el cuerpo solo para archivos pequeños (< 16 MiB) o usar seek/truncate.
        if offset > 0:
            fh.seek(offset - 1, 1)
            fh.write(b"\x00")


def _clasificar_fuerza_bruta(inp, cont, start, c, ns=(2, 3, 4)):
    """Referencia O(L²) ingenua para contrastar clasificar_repeticiones_ventana."""
    out = {n: [] for n in ns}
    for j, tid in enumerate(cont):
        pos = c + j - 1 - start
        ctx_ids = inp[:pos + 1]
        for n in ns:
            if pos < n - 1:
                out[n].append(False)
                continue
            target = tuple(ctx_ids[pos - n + 2:pos + 1]) + (tid,)
            encontrado = False
            for i in range(0, len(ctx_ids) - n + 1):
                if tuple(ctx_ids[i:i + n]) == target:
                    encontrado = True
                    break
            out[n].append(encontrado)
    return out


def _generar_docs_sinteticos(
    bpb_bol_rep, bpb_bol_nov, bpb_wiki_rep, bpb_wiki_nov,
    n_por_estrato=25, seed=101, ruido=0.0,
):
    rng = random.Random(seed)
    docs = []
    for l in LANGS:
        for ss, br, bn in (
            ("boletines_v0", bpb_bol_rep[l], bpb_bol_nov[l]),
            ("persus_v1", bpb_wiki_rep[l], bpb_wiki_nov[l]),
        ):
            for i in range(n_por_estrato):
                by_r = rng.randint(100, 300)
                by_n = rng.randint(200, 500)
                f_r = 1.0 + (rng.uniform(-ruido, ruido) if ruido else 0.0)
                f_n = 1.0 + (rng.uniform(-ruido, ruido) if ruido else 0.0)
                bi_r = br * by_r * f_r
                bi_n = bn * by_n * f_n
                docs.append({
                    "lang": l,
                    "id": f"{l}_{ss}_{i:03d}",
                    "source_set": ss,
                    "bytes": by_r + by_n,
                    "bits": bi_r + bi_n,
                    "n_tokens": (by_r + by_n) // 3,
                    "bits_repeat_2gram": bi_r,
                    "bytes_repeat_2gram": by_r,
                    "n_tokens_repeat_2gram": by_r // 3,
                    "bits_novel_2gram": bi_n,
                    "bytes_novel_2gram": by_n,
                    "n_tokens_novel_2gram": by_n // 3,
                    "bits_repeat_3gram": bi_r,
                    "bytes_repeat_3gram": by_r,
                    "n_tokens_repeat_3gram": by_r // 3,
                    "bits_novel_3gram": bi_n,
                    "bytes_novel_3gram": by_n,
                    "n_tokens_novel_3gram": by_n // 3,
                    "bits_repeat_4gram": bi_r,
                    "bytes_repeat_4gram": by_r,
                    "n_tokens_repeat_4gram": by_r // 3,
                    "bits_novel_4gram": bi_n,
                    "bytes_novel_4gram": by_n,
                    "n_tokens_novel_4gram": by_n // 3,
                })
    return docs


def _generar_flores_sintetico(bpb_por_lang, n_sent=40, seed=202, ruido=0.0):
    rng = random.Random(seed)
    sents = []
    for l in LANGS:
        for i in range(n_sent):
            by = rng.randint(60, 180)
            fac = 1.0 + (rng.uniform(-ruido, ruido) if ruido else 0.0)
            sents.append({
                "lang": l,
                "id": f"fl_{l}_{i:04d}",
                "bytes": by,
                "bits": bpb_por_lang[l] * by * fac,
                "n_tokens": by // 3,
            })
    return sents


class TestClasificadorRepeticion(unittest.TestCase):
    def test_bordes_2_3_4_grama(self):
        # full = [1, 10, 20, 30, 10, 20, 30, 40]
        # inp  = [1, 10, 20, 30, 10, 20, 30]
        # cont = [10, 20, 30, 10, 20, 30, 40]
        inp = [1, 10, 20, 30, 10, 20, 30]
        cont = [10, 20, 30, 10, 20, 30, 40]
        res = clasificar_repeticiones_ventana(inp, cont, start=0, c=1, ns=(2, 3, 4))
        # j=0 (pos=0, tid=10): ctx=[1]: nunca repeat
        # j=1 (pos=1, tid=20): ctx=[1,10]: 2g (10,20) nuevo
        # j=2 (pos=2, tid=30): ctx=[1,10,20]: 2g (20,30), 3g (10,20,30) nuevos
        # j=3 (pos=3, tid=10): ctx=[1,10,20,30]: 2g (30,10), 3g (20,30,10), 4g (10,20,30,10) nuevos
        # j=4 (pos=4, tid=20): ctx=[1,10,20,30,10]: 2g (10,20) REPEAT! 3g (30,10,20) nuevo
        # j=5 (pos=5, tid=30): ctx=[1,10,20,30,10,20]: 2g (20,30) REPEAT! 3g (10,20,30) REPEAT! 4g (30,10,20,30) nuevo
        # j=6 (pos=6, tid=40): ctx=[1,10,20,30,10,20,30]: todos nuevos
        self.assertEqual(res[2], [False, False, False, False, True, True, False])
        self.assertEqual(res[3], [False, False, False, False, False, True, False])
        self.assertEqual(res[4], [False, False, False, False, False, False, False])

    def test_solapamiento_y_4grama(self):
        # Secuencia con repetición solapada [7, 7, 7] y 4-grama repetido
        inp = [1, 7, 7, 7, 7]
        cont = [7, 7, 7, 7, 7]
        res = clasificar_repeticiones_ventana(inp, cont, start=0, c=1, ns=(2, 3, 4))
        # j=0 pos=0: [1]: F,F,F
        # j=1 pos=1: [1,7]: (7,7) no en {(1,7)}: F,F,F
        # j=2 pos=2: [1,7,7]: 2g (7,7) en {(1,7),(7,7)}: T; 3g (7,7,7) no en {(1,7,7)}: F; 4g: F
        # j=3 pos=3: [1,7,7,7]: 2g T; 3g (7,7,7) en {(1,7,7),(7,7,7)}: T; 4g (7,7,7,7) no en {(1,7,7,7)}: F
        # j=4 pos=4: [1,7,7,7,7]: 2g T; 3g T; 4g (7,7,7,7) en {(1,7,7,7),(7,7,7,7)}: T
        self.assertEqual(res[2], [False, False, True, True, True])
        self.assertEqual(res[3], [False, False, False, True, True])
        self.assertEqual(res[4], [False, False, False, False, True])

    def test_multiventana_sin_fuga_de_ventana_anterior(self):
        # Escenario multiventana con c=5, start=0: full = [5,6,7,8,5] + [6,7]
        inp = [5, 6, 7, 8, 5, 6]
        cont = [6, 7]
        r = clasificar_repeticiones_ventana(inp, cont, start=0, c=5, ns=(2, 3, 4))
        # j=0 (pos=4, tid=6): ctx=[5,6,7,8,5]: 2g (5,6) REPEAT; 3g (8,5,6) nuevo
        # j=1 (pos=5, tid=7): ctx=[5,6,7,8,5,6]: 2g (6,7) REPEAT; 3g (5,6,7) REPEAT; 4g (8,5,6,7) nuevo
        self.assertEqual(r[2], [True, True])
        self.assertEqual(r[3], [False, True])
        self.assertEqual(r[4], [False, False])

        # Escenario con truncamiento (start=1): el token antes de start NO forma parte de inp,
        # por lo que la primera aparición solo es visible si cabe dentro de la ventana activa.
        # full = [10, 20, 30, 99, 10, 20, 30] truncado a inp = [20, 30, 99, 10, 20] (start=1, c=6), cont = [30]
        inp_t = [20, 30, 99, 10, 20]
        cont_t = [30]
        rt = clasificar_repeticiones_ventana(inp_t, cont_t, start=1, c=6, ns=(2, 3, 4))
        # ctx=[20, 30, 99, 10, 20], tid=30: 2g (20,30) REPEAT; 3g (10,20,30) NO (el primer 10 quedó fuera)
        self.assertEqual(rt[2], [True])
        self.assertEqual(rt[3], [False])
        self.assertEqual(rt[4], [False])

    def test_cero_lookahead(self):
        rng = random.Random(42)
        inp = [1] + [rng.randrange(0, 4) for _ in range(30)]
        cont_a = inp[1:] + [0]
        cont_b = cont_a[:15] + [999] * 16
        ra = clasificar_repeticiones_ventana(inp, cont_a, start=0, c=1, ns=(2, 3, 4))
        rb = clasificar_repeticiones_ventana(inp, cont_b, start=0, c=1, ns=(2, 3, 4))
        for n in (2, 3, 4):
            self.assertEqual(ra[n][:15], rb[n][:15])

    def test_equivalencia_fuerza_bruta_aleatoria(self):
        rng = random.Random(123)
        for _ in range(50):
            L = rng.randint(5, 80)
            c = rng.randint(1, L)
            full = [rng.randrange(0, 5) for _ in range(L + 1)]
            inp = full[:-1]
            cont = full[c:]
            fast = clasificar_repeticiones_ventana(inp, cont, start=0, c=c, ns=(2, 3, 4))
            ref = _clasificar_fuerza_bruta(inp, cont, start=0, c=c, ns=(2, 3, 4))
            self.assertEqual(fast, ref)


class TestAuditoriaGGUF(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_denso_768_cero_fallback(self):
        d = self.base / "neox768"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({
            "architectures": ["GPTNeoXForCausalLM"],
            "model_type": "gpt_neox",
            "hidden_size": 768,
        }), encoding="utf-8")
        shapes = {
            "gpt_neox.embed_in.weight": (16384, 768),
            "gpt_neox.layers.0.input_layernorm.weight": (768,),
            "gpt_neox.layers.0.attention.query_key_value.weight": (2304, 768),
            "gpt_neox.layers.0.attention.dense.weight": (768, 768),
            "gpt_neox.layers.0.mlp.dense_h_to_4h.weight": (3072, 768),
            "gpt_neox.layers.0.mlp.dense_4h_to_h.weight": (768, 3072),
            "embed_out.weight": (16384, 768),
        }
        _escribir_safetensors_sintetico(d / "model.safetensors", shapes)
        audit = audit_gguf_deployability(d)
        self.assertTrue(audit["native_hf"])
        self.assertFalse(audit["has_auto_map"])
        self.assertTrue(audit["llama_cpp_registered"])
        self.assertEqual(audit["tq2_0_fallback_q4_0_params"], 0)
        self.assertEqual(audit["tq2_0_fallback_pct"], 0.0)
        self.assertEqual(audit["n_offending_tensors"], 0)
        emb = 16384 * 768 * 2
        lin = (2304 + 768 + 3072) * 768 + 768 * 3072
        fp32 = 768
        exp_bytes = (emb * BPW_EMB_Q4_K + lin * BPW_TQ2_0 + fp32 * BPW_FP32) / 8.0
        self.assertAlmostEqual(audit["gguf_est_bytes"], exp_bytes, places=6)

    def test_moe_512_router_excluido_cero_fallback(self):
        d = self.base / "glm4_512"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({
            "architectures": ["Glm4MoeForCausalLM"],
            "model_type": "glm4_moe",
            "hidden_size": 512,
        }), encoding="utf-8")
        shapes = {
            "model.embed_tokens.weight": (16384, 512),
            "model.layers.0.input_layernorm.weight": (512,),
            "model.layers.0.self_attn.q_proj.weight": (512, 512),
            "model.layers.0.mlp.gate.weight": (32, 512),  # router: excluido: FP32
            "model.layers.0.mlp.gate.e_score_correction_bias": (32,),
            "model.layers.0.mlp.experts.0.gate_proj.weight": (256, 512),
            "model.layers.0.mlp.experts.0.up_proj.weight": (256, 512),
            "model.layers.0.mlp.experts.0.down_proj.weight": (512, 256),
            "model.layers.0.mlp.shared_experts.down_proj.weight": (512, 256),
            "model.norm.weight": (512,),
        }
        _escribir_safetensors_sintetico(d / "model.safetensors", shapes)
        audit = audit_gguf_deployability(d)
        self.assertTrue(audit["native_hf"])
        self.assertTrue(audit["llama_cpp_registered"])
        self.assertEqual(audit["router_params"], 32 * 512)
        self.assertEqual(audit["tq2_0_fallback_q4_0_params"], 0)
        self.assertEqual(audit["tq2_0_fallback_pct"], 0.0)
        exp_lin = 512 * 512 + 256 * 512 * 2 + 512 * 256 * 2
        self.assertEqual(audit["tq2_0_eligible_params"], exp_lin)

    def test_qwen3_640_detecta_fallback_exacto(self):
        d = self.base / "qwen640"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": 640,
        }), encoding="utf-8")
        shapes = {
            "model.embed_tokens.weight": (16384, 640),
            "model.layers.0.input_layernorm.weight": (640,),
            "model.layers.0.self_attn.q_proj.weight": (640, 640),     # ne0=640: fallback
            "model.layers.0.self_attn.k_proj.weight": (320, 640),     # ne0=640: fallback
            "model.layers.0.self_attn.v_proj.weight": (320, 640),     # ne0=640: fallback
            "model.layers.0.self_attn.o_proj.weight": (640, 640),     # ne0=640: fallback
            "model.layers.0.mlp.gate_proj.weight": (1536, 640),       # ne0=640: fallback
            "model.layers.0.mlp.up_proj.weight": (1536, 640),         # ne0=640: fallback
            "model.layers.0.mlp.down_proj.weight": (640, 1536),       # ne0=1536: TQ2_0 OK!
            "model.layers.0.self_attn.q_norm.weight": (64,),          # norm: FP32
        }
        # Dividido en dos shards para probar también lectura multishard
        part1 = dict(list(shapes.items())[:5])
        part2 = dict(list(shapes.items())[5:])
        _escribir_safetensors_sintetico(d / "model-00001-of-00002.safetensors", part1)
        _escribir_safetensors_sintetico(d / "model-00002-of-00002.safetensors", part2)
        audit = audit_gguf_deployability(d)
        self.assertTrue(audit["native_hf"])
        self.assertTrue(audit["llama_cpp_registered"])
        elegible = 640 * 1536
        fallback = (640 + 320 + 320 + 640 + 1536 + 1536) * 640
        esperado_pct = 100.0 * fallback / (elegible + fallback)
        self.assertEqual(audit["tq2_0_eligible_params"], elegible)
        self.assertEqual(audit["tq2_0_fallback_q4_0_params"], fallback)
        self.assertAlmostEqual(audit["tq2_0_fallback_pct"], esperado_pct, places=9)
        self.assertEqual(audit["n_offending_tensors"], 6)
        # Verificar tamaño analítico con mezcla TQ2_0 + fallback Q4_0
        emb = 16384 * 640
        fp32 = 640 + 64
        exp_bytes = (
            emb * BPW_EMB_Q4_K
            + elegible * BPW_TQ2_0
            + fallback * BPW_FALLBACK_Q4_0
            + fp32 * BPW_FP32
        ) / 8.0
        self.assertAlmostEqual(audit["gguf_est_bytes"], exp_bytes, places=6)

    def test_auto_map_no_nativo(self):
        d = self.base / "custom"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({
            "architectures": ["LorcaForCausalLM"],
            "model_type": "lorca",
            "auto_map": {"AutoModelForCausalLM": "modeling_lorca.LorcaForCausalLM"},
        }), encoding="utf-8")
        _escribir_safetensors_sintetico(d / "model.safetensors", {"proj.weight": (512, 512)})
        audit = audit_gguf_deployability(d)
        self.assertFalse(audit["native_hf"])
        self.assertTrue(audit["has_auto_map"])
        self.assertFalse(audit["llama_cpp_registered"])

    def test_sin_conversor_no_da_cifras_gguf(self):
        d = self.base / "sin_conversor"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({
            "architectures": ["Gen27ForCausalLM"],
            "auto_map": {"AutoModelForCausalLM": "modeling.Gen27ForCausalLM"},
        }), encoding="utf-8")
        _escribir_safetensors_sintetico(d / "model.safetensors", {
            "tok.weight": (16384, 640),
            "head.weight": (16384, 640),  # salida sin atar
        })
        audit = audit_gguf_deployability(d)
        for clave in ("tq2_0_fallback_pct", "tq2_0_fallback_q4_0_params",
                      "gguf_est_mb", "gguf_est_bpw", "offending_tensors"):
            self.assertIsNone(audit[clave], clave)
        self.assertEqual(audit["total_params"], 2 * 16384 * 640)
        md = generar_resumen_markdown({"lorca": {"gguf_audit": audit}}, {})
        self.assertIn("n/a (sin conversor GGUF) | 40.00 | n/a (sin conversor GGUF)", md)


class TestSeguridadAutoMap(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_rechaza_auto_map_sin_codigo_revisado(self):
        d = self.base / "custom_mod"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({
            "architectures": ["CustomForCausalLM"],
            "auto_map": {"AutoModelForCausalLM": "modeling_custom.CustomForCausalLM"},
        }), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            verificar_seguridad_modelo(d, codigo_revisado=False)
        self.assertIn("--codigo-revisado", str(ctx.exception))
        # Con permiso explícito sí se autoriza
        self.assertTrue(verificar_seguridad_modelo(d, codigo_revisado=True))

    def test_rechaza_referencia_externa_sin_revision(self):
        d = self.base / "extern_mod"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({
            "architectures": ["CustomForCausalLM"],
            "auto_map": {"AutoModelForCausalLM": "otro/repo--modeling.CustomForCausalLM"},
        }), encoding="utf-8")
        with self.assertRaises(ValueError):
            verificar_seguridad_modelo(d, codigo_revisado=True)

    def test_cli_aborta_auto_map_sin_flag(self):
        d = self.base / "cli_custom"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({
            "architectures": ["CustomForCausalLM"],
            "auto_map": {"AutoModelForCausalLM": "modeling_custom.CustomForCausalLM"},
        }), encoding="utf-8")
        _escribir_safetensors_sintetico(d / "model.safetensors", {"w.weight": (256, 256)})
        r = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "diagnostico_transferencia.py"),
             "--modelo", str(d), "--repo", str(RAIZ)],
            capture_output=True, encoding="utf-8",
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("auto_map", r.stderr + r.stdout)


class TestBootstrapPareadoYResumen(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        uniforme = {l: 1.0 for l in LANGS}
        docs_a = _generar_docs_sinteticos(uniforme, uniforme, uniforme, uniforme, ruido=0.05, seed=1)
        # B mejora un 10 % exclusivamente en persus_v1/novel_3gram
        wiki_nov_b = {l: 0.90 for l in LANGS}
        docs_b = _generar_docs_sinteticos(uniforme, uniforme, uniforme, wiki_nov_b, ruido=0.05, seed=1)
        fl_a = _generar_flores_sintetico({"es": 1.1, "ca": 1.2, "gl": 1.3, "eu": 1.4}, ruido=0.04, seed=2)
        fl_b = _generar_flores_sintetico({"es": 1.05, "ca": 1.15, "gl": 1.25, "eu": 1.35}, ruido=0.04, seed=2)
        self.data_a = {
            "modelo": "baseline",
            "examen": {**construir_resumen_examen(docs_a), "documentos": docs_a},
            "flores": {"sentencias": fl_a, "bpb_ponderado": 1.22},
            "gguf_audit": {
                "architectures": ["GPTNeoXForCausalLM"], "native_hf": True,
                "llama_cpp_registered": True, "total_params": 97_600_000,
                "tq2_0_fallback_pct": 0.0, "bf16_mb": 186.16, "gguf_est_mb": 30.0,
                "gguf_est_bpw": 2.58,
            },
        }
        self.data_b = {
            "modelo": "glm4-moe-32e",
            "examen": {**construir_resumen_examen(docs_b), "documentos": docs_b},
            "flores": {"sentencias": fl_b, "bpb_ponderado": 1.17},
            "gguf_audit": {
                "architectures": ["Glm4MoeForCausalLM"], "native_hf": True,
                "llama_cpp_registered": True, "total_params": 327_900_000,
                "tq2_0_fallback_pct": 0.0, "bf16_mb": 625.42, "gguf_est_mb": 90.0,
                "gguf_est_bpw": 2.30,
            },
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_conservacion_bits_y_bytes_2x2(self):
        ex = self.data_a["examen"]
        m3 = ex["matriz_2x2"]
        rep_b = m3["repeat_3gram"]["micro"]["bits"]
        nov_b = m3["novel_3gram"]["micro"]["bits"]
        tot_b = sum(ex["por_lengua"][l]["bits"] for l in LANGS)
        self.assertAlmostEqual(rep_b + nov_b, tot_b, places=6)
        rep_by = m3["repeat_3gram"]["micro"]["bytes"]
        nov_by = m3["novel_3gram"]["micro"]["bytes"]
        tot_by = sum(ex["por_lengua"][l]["bytes"] for l in LANGS)
        self.assertEqual(rep_by + nov_by, tot_by)

    def test_determinismo_y_senal_plantada(self):
        c1 = comparar_jsons(self.data_a, self.data_b, replicates=1000, seed=20261228)
        c2 = comparar_jsons(self.data_a, self.data_b, replicates=1000, seed=20261228)
        self.assertEqual(c1, c2)
        # wiki/novel_3gram: mejora de ~0.10: delta A - B > 0 con IC95 excluyendo 0
        wn = c1["metricas"]["wiki/novel_3gram"]
        self.assertAlmostEqual(wn["punto"], 0.10, delta=0.01)
        self.assertGreater(wn["ic95"][0], 0.0)
        self.assertEqual(wn["frac_replicas_delta_positivo"], 1.0)
        # boletines/repeat_3gram: idéntico en A y B: delta == 0 exacto
        br = c1["metricas"]["boletines/repeat_3gram"]
        self.assertAlmostEqual(br["punto"], 0.0, places=12)
        self.assertAlmostEqual(br["ic95"][0], 0.0, places=12)
        self.assertAlmostEqual(br["ic95"][1], 0.0, places=12)
        # FLORES: delta ~ +0.05 exacto
        fl = c1["metricas"]["flores_ponderado"]
        self.assertAlmostEqual(fl["punto"], 0.05, delta=0.01)
        self.assertGreater(fl["ic95"][0], 0.0)
        # Exactitud matemática de delta == bpb_a - bpb_b en todas las métricas
        for k, inf in c1["metricas"].items():
            self.assertAlmostEqual(inf["punto"], inf["bpb_a"] - inf["bpb_b"], places=12, msg=k)

    def test_cli_comparar_json(self):
        pa = self.base / "a.json"
        pb = self.base / "b.json"
        out = self.base / "boot.json"
        pa.write_text(json.dumps(self.data_a), encoding="utf-8")
        pb.write_text(json.dumps(self.data_b), encoding="utf-8")
        r = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "diagnostico_transferencia.py"),
             "--comparar-json", str(pa), str(pb), "--replicates", "500", "--salida", str(out)],
            capture_output=True, encoding="utf-8",
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = json.loads(out.read_text(encoding="utf-8"))
        self.assertIn("flores_ponderado", res["metricas"])
        self.assertIn("wiki/novel_3gram", res["metricas"])

    def test_manifest_y_resumen_panel(self):
        self.assertEqual(len(PANEL), 11)
        nombres = [m["nombre"] for m in PANEL]
        self.assertEqual(len(set(nombres)), 11)
        for m in PANEL:
            self.assertEqual(len(m["revision"]), 40, m["nombre"])
            int(m["revision"], 16)  # hexadecimal válido
        self.assertEqual(len(seleccionar_modelos(include_custom=False)), 4)
        self.assertEqual(len(seleccionar_modelos(include_custom=True)), 11)

        # resolver_dir_checkpoint en ck_100/
        snap = self.base / "snap" / "ck_100"
        snap.mkdir(parents=True)
        (snap / "config.json").write_text("{}", encoding="utf-8")
        _escribir_safetensors_sintetico(snap / "model.safetensors", {"w": (16, 16)})
        self.assertEqual(resolver_dir_checkpoint(snap.parent), snap)

        # construir_comando_eval para custom con Docker --network=none
        class _Args:
            repo = str(RAIZ)
            dtype = "fp32"
            batch_size = 16
            device = None
            limite_docs = None
            flores_dir = None
            eval_flores = False
            docker_image = "eval:test"
            codigo_revisado = False

        custom_entry = [m for m in PANEL if m["tipo"] == "custom"][0]
        cmd_docker = construir_comando_eval(custom_entry, snap, self.base / "c.json", _Args())
        self.assertIn("docker", cmd_docker[0])
        self.assertIn("--network=none", cmd_docker)
        self.assertNotIn("--codigo-revisado", cmd_docker)
        revisado = _Args()
        revisado.codigo_revisado = True
        self.assertIn("--codigo-revisado",
                      construir_comando_eval(custom_entry, snap, self.base / "c.json", revisado))

        native_entry = PANEL[0]
        cmd_native = construir_comando_eval(native_entry, snap, self.base / "n.json", _Args())
        self.assertNotIn("--codigo-revisado", cmd_native)

        # resumen_panel.md y bootstraps
        out_dir = self.base / "resumen"
        md, boots = construir_resumen_y_bootstraps(
            {"baseline": self.data_a, "glm4-moe-32e": self.data_b},
            out_dir, replicates=300, seed=20261228,
        )
        self.assertIn("baseline", boots)
        self.assertIn("glm4-moe-32e", boots)
        self.assertTrue((out_dir / "bootstrap_vs_baseline.json").is_file())
        self.assertTrue((out_dir / "bootstrap_vs_glm4-moe-32e.json").is_file())
        self.assertTrue((out_dir / "resumen_panel.md").is_file())
        self.assertIn("Descomposición 2×2", md)
        self.assertIn("Auditoría GGUF", md)

    def test_cli_panel_exige_codigo_revisado_y_flores_local(self):
        base = [sys.executable, str(SCRIPTS_DIR / "panel_transferencia.py"), "--repo", str(RAIZ),
                "--out-dir", str(self.base / "panel"), "--include-custom"]
        r = subprocess.run(base, capture_output=True, encoding="utf-8")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("--codigo-revisado", r.stderr)
        r = subprocess.run(base + ["--codigo-revisado", "--docker-image", "x", "--eval-flores"],
                           capture_output=True, encoding="utf-8")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("--flores-dir", r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
