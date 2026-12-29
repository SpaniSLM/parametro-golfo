import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "leaderboard"))
import comun  # noqa: E402
import generar  # noqa: E402
import historico  # noqa: E402
import verificar  # noqa: E402

BASE = ROOT / "leaderboard" / "referencia" / "baseline"


class LeaderboardTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.envio = self.tmp / "prueba"
        shutil.copytree(BASE, self.envio)
        self.cambiar(nombre="prueba")

    def cambiar(self, **campos):
        ruta = self.envio / "envio.json"
        d = json.loads(ruta.read_text(encoding="utf-8"))
        d.update(campos)
        ruta.write_text(json.dumps(d), encoding="utf-8")

    def falla(self, texto):
        with self.assertRaisesRegex(ValueError, texto):
            comun.comprobar(self.envio)

    def test_baseline_publicado(self):
        self.assertAlmostEqual(comun.comprobar(BASE)["ponderado"], 1.1688, places=4)

    def test_campo_sin_rellenar(self):
        self.cambiar(aporta="RELLENAR en una frase")
        self.falla("aporta")

    def test_autor_sin_usuario_de_github(self):
        self.cambiar(autores=["Ada", "Nombre con espacios"])
        self.falla("usuario de GitHub")

    def test_presupuesto(self):
        self.cambiar(flops=4 * 10**17)
        self.falla("presupuesto")

    def test_flops_por_debajo_de_6nd(self):
        self.cambiar(flops=10**17)
        self.falla("menores que")

    def test_evaluacion_parcial(self):
        ruta = self.envio / "bpb" / "ck_100.json"
        d = json.loads(ruta.read_text(encoding="utf-8"))
        d["config"]["limit"] = 2
        ruta.write_text(json.dumps(d), encoding="utf-8")
        self.falla("parcial")

    def test_falta_un_checkpoint(self):
        (self.envio / "bpb" / "ck_050.json").unlink()
        self.falla("ck_050")

    def test_la_tabla_ordena_y_escapa(self):
        base = {**comun.comprobar(BASE), "clave": "baseline", "referencia": True}
        otro = {**base, "clave": "2027-S01/otro", "nombre": "otro", "referencia": False, "semana": "2027-S01",
                "base": "baseline", "ponderado": base["ponderado"] - 0.01, "aporta": "a | b\n<img> @alguien"}
        texto = generar.generar({"baseline": base, "2027-S01/otro": otro}, set())
        filas = [l for l in texto.split("## Todos los envíos")[1].splitlines() if l.startswith("| 1 ") or l.startswith("| 2 ")]
        self.assertIn("otro", filas[0])
        self.assertIn("-0,0100", filas[0])
        self.assertIn(r"a \| b \<img\>", filas[0])
        self.assertNotIn(" @alguien", filas[0])

    def test_entradas_publicadas_validas(self):
        envios, fallos = generar.cargar()
        self.assertEqual(fallos, [])
        self.assertIn("baseline", envios)

    def test_verificar_detecta_cifras_cambiadas(self):
        declarado = {"es": 1.0, "ca": 1.1, "gl": 1.2, "eu": 1.3}
        self.assertEqual(verificar.diferencias(declarado, {**declarado, "es": 1.0004}), [])
        self.assertEqual(len(verificar.diferencias(declarado, {**declarado, "eu": 1.32})), 1)

    def test_verificar_pone_el_tokenizador_oficial_y_rechaza_codigo(self):
        modelo = self.tmp / "ck_100"
        modelo.mkdir()
        (modelo / "config.json").write_text("{}", encoding="utf-8")
        (modelo / "tokenizer.json").write_text("otro", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "safetensors"):
            verificar.preparar_modelo(modelo)
        (modelo / "model.safetensors").write_bytes(b"")
        verificar.preparar_modelo(modelo)
        self.assertEqual((modelo / "tokenizer.json").read_bytes(), verificar.TOKENIZADOR.read_bytes())
        (modelo / "config.json").write_text('{"auto_map": {"AutoConfig": "m.C"}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "código propio"):
            verificar.preparar_modelo(modelo)
        self.assertTrue(verificar.preparar_modelo(modelo, codigo_revisado=True))
        (modelo / "config.json").write_text('{"auto_map": {"AutoConfig": "otro/repo--m.C"}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "otro repositorio"):
            verificar.preparar_modelo(modelo, codigo_revisado=True)

    def test_preparar_quita_las_rutas(self):
        evals = self.tmp / "eval"
        for corte in comun.CORTES:
            d = json.loads((BASE / "bpb" / f"{corte}.json").read_text(encoding="utf-8"))
            d["config"]["model_args"] = {"pretrained": "/home/alguien/modelo", "prefix_token_id": 1}
            d["pretty_env_info"] = "datos del entorno"
            (evals / corte).mkdir(parents=True)
            (evals / corte / "results_1.json").write_text(json.dumps(d), encoding="utf-8")
        salida = self.tmp / "nuevo"
        subprocess.run([sys.executable, str(ROOT / "leaderboard" / "preparar_envio.py"), "--nombre", "nuevo",
                        "--run", str(self.tmp), "--eval", str(evals), "--salida", str(salida)],
                       check=True, capture_output=True)
        todo = "".join(p.read_text(encoding="utf-8") for p in salida.rglob("*.json"))
        self.assertNotIn("/home/alguien", todo)
        self.assertNotIn("datos del entorno", todo)

    def test_preparar_conserva_el_computo_explicito(self):
        evaluaciones = self.tmp / "eval"
        for corte in comun.CORTES:
            carpeta = evaluaciones / corte
            carpeta.mkdir(parents=True)
            shutil.copyfile(BASE / "bpb" / f"{corte}.json", carpeta / "results_1.json")
        resumen = {
            "parametros": 100,
            "parametros_activos": 90,
            "flops_6nd": 1000,
            "flops": 1500,
            "como_se_cuentan_los_flops": "6ND más atención y optimizador",
            "hiperparametros": {"optimizador": "muon"},
        }
        (self.tmp / "resumen.json").write_text(json.dumps(resumen), encoding="utf-8")
        salida = self.tmp / "nuevo"
        subprocess.run(
            [sys.executable, str(ROOT / "leaderboard" / "preparar_envio.py"), "--nombre", "nuevo",
             "--run", str(self.tmp), "--eval", str(evaluaciones), "--salida", str(salida)],
            check=True, capture_output=True,
        )
        envio = json.loads((salida / "envio.json").read_text(encoding="utf-8"))
        self.assertEqual(envio["flops"], resumen["flops"])
        self.assertEqual(envio["como_se_cuentan_los_flops"], resumen["como_se_cuentan_los_flops"])
        self.assertEqual(envio["parametros"], {"activos": 90, "totales": 100})
        self.assertEqual(envio["hiperparametros"], resumen["hiperparametros"])


if __name__ == "__main__":
    unittest.main()


class HistoricoTest(unittest.TestCase):
    def setUp(self):
        self.base = {**comun.comprobar(BASE), "clave": "baseline", "referencia": True}
        self.envios = {"baseline": self.base}

    def agregar(self, clave, autores, bpb, pr):
        self.envios[clave] = {
            **self.base, "clave": clave, "nombre": clave.split("/")[-1], "base": "baseline",
            "referencia": False, "autores": autores, "ponderado": bpb, "pr": pr,
        }

    def test_mejor_historica_coautores_empate_y_referencia(self):
        self.agregar("2026-S53/primero", ["Ada", "Lin", "@ada"], 1.12, 41)
        self.agregar("2027-S01/segundo", ["ADA", "Kai"], 1.10, 42)
        self.agregar("2027-S02/tercero", ["lin"], 1.14, 43)
        filas = generar.clasificacion(self.envios)
        self.assertEqual([(n, a, d["pr"]) for n, a, d in filas], [(1, "ADA", 42), (1, "Kai", 42), (3, "Lin", 41)])
        texto = generar.generar(self.envios, set())
        self.assertNotIn("## Semana", texto)
        self.assertIn("/pull/42", texto)
        mensaje = generar.discord(self.envios)
        self.assertEqual(mensaje["allowed_mentions"], {"parse": []})
        self.assertNotIn("/pull/43", mensaje["embeds"][0]["description"])

    def test_discord_acota_el_mensaje_y_enlaza_el_historico(self):
        for i in range(25):
            self.agregar(f"2027-S01/{'a'*38}{i}", ["b"*37 + str(i)], 1 + i/100, 100+i)
        embed = generar.discord(self.envios)["embeds"][0]
        self.assertLessEqual(len(embed["description"]), 4096)
        self.assertEqual(embed["description"].count("/pull/"), 20)
        self.assertIn("LEADERBOARD.md", embed["url"])

    def test_sin_pr_fusionada_no_puntua(self):
        self.agregar("2027-S01/primero", ["Ada"], 1.1, 41)
        with patch("historico.procedencia", return_value=None):
            self.assertEqual(list(generar.aceptados(self.envios)), ["baseline"])

    def test_solo_merge_del_commit_correcto_en_main(self):
        pr = {"number": 41, "base": {"ref": "main", "repo": {"full_name": historico.REPO}},
              "merged_at": "2026-12-29", "merge_commit_sha": "abc"}
        for cambio in ({"merged_at": None}, {"base": dict(pr["base"], ref="otra")}, {"merge_commit_sha": "def"}, {}):
            historico.pr_fusionada.cache_clear()
            with patch("historico.subprocess.check_output", return_value=json.dumps([{**pr, **cambio}])):
                self.assertEqual(historico.pr_fusionada("abc"), None if cambio else 41)
        historico.pr_fusionada.cache_clear()

    def test_anteriores_se_recalculan_con_el_examen_oficial(self):
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "resumen_minigolfo.json"
            ruta.write_text(json.dumps({"revision": comun.REVISION_DATOS, "flops": 2.93e17, "params": 100000000}))
            for nombre, bpb in [("hnet", 1.0698), ("cauce", 1.0765)]:
                d = historico.anterior(nombre, ruta)
                self.assertAlmostEqual(d["ponderado"], bpb, places=4)
                self.envios[nombre] = d
        self.assertEqual(generar.clasificacion(self.envios)[0][2]["pr"], 36)
        self.assertEqual(len(generar.clasificacion(self.envios)), 1)
