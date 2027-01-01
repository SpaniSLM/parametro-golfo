"""Pruebas unitarias del runner de experimentos; sin gh, red ni GPU."""
from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import experiment_runner as er  # noqa: E402

RUN_A = "a" * 32
RUN_B = "b" * 32
INICIO = datetime(2026, 12, 29, 10, 0, 0, tzinfo=timezone.utc)
BASE = {"variante": "hnet-causal", "etapa": "minigolfo", "semilla": 42}


def bloque_yaml(contenido: str, valla: str = "```") -> str:
    return f"Descripción del experimento.\n\n{valla}yaml\n{contenido}\n{valla}\n\nMás texto.\n"


def body_desde(datos: dict) -> str:
    return bloque_yaml(json.dumps(datos, ensure_ascii=False))


def issue(body: str | None = None, number: int = 7, title: str = "Prueba de runner", **extra):
    datos = {"number": number, "title": title, "body": body if body is not None else body_desde(BASE)}
    datos.update(extra)
    return datos


def respuesta(stdout: str = "", returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["gh"], returncode, stdout, stderr)


def marca_reclamo(run_id: str) -> str:
    return f"<!-- experiment-runner:claim:{run_id} -->"


class ParseoYValidacion(unittest.TestCase):
    def test_parametros_minimos(self):
        params = er.validar_parametros(body_desde(BASE))
        self.assertEqual(params, {
            "variante": "hnet-causal", "etapa": "minigolfo", "semilla": 42,
            "pasos": None, "microbatch": None, "salida": None,
        })

    def test_parametros_completos(self):
        datos = {**BASE, "pasos": 40, "microbatch": 8, "salida": "resultados/mi-run/sub"}
        params = er.validar_parametros(body_desde(datos))
        self.assertEqual(params, {
            "variante": "hnet-causal", "etapa": "minigolfo", "semilla": 42,
            "pasos": 40, "microbatch": 8, "salida": "resultados/mi-run/sub",
        })

    def test_acepta_valla_tilde_y_sangria_comun(self):
        body = (
            "Notas\n\n  ~~~yml\n  variante: prueba-1\n  etapa: golfo\n  semilla: 7\n  pasos: null\n  ~~~\n"
        )
        params = er.validar_parametros(body)
        self.assertEqual(params["variante"], "prueba-1")
        self.assertEqual(params["etapa"], "golfo")
        self.assertEqual(params["semilla"], 7)
        self.assertIsNone(params["pasos"])

    def test_ignora_bloques_previos_que_no_son_yaml(self):
        body = "```bash\necho hola\n```\n\n" + body_desde(BASE)
        self.assertEqual(er.validar_parametros(body)["variante"], "hnet-causal")

    def test_rechaza_body_sin_bloque_yaml(self):
        for body in ("", "Solo texto", "```bash\nls\n```", "```yaml variante: x\n```"):
            with self.subTest(body=body), self.assertRaises(er.ParametrosInvalidos):
                er.validar_parametros(body)

    def test_rechaza_yaml_invalido(self):
        with self.assertRaisesRegex(er.ParametrosInvalidos, "YAML inválido"):
            er.validar_parametros(bloque_yaml("variante: [sin cerrar"))

    def test_rechaza_yaml_que_no_es_mapa(self):
        for contenido in ("- uno\n- dos", "", "   ", "solo una cadena"):
            with self.subTest(contenido=contenido), self.assertRaisesRegex(er.ParametrosInvalidos, "mapa"):
                er.validar_parametros(bloque_yaml(contenido))

    def test_rechaza_claves_desconocidas(self):
        for clave in ("comando", "no_compile", "semilla_extra", "variante "):
            with self.subTest(clave=clave), self.assertRaisesRegex(er.ParametrosInvalidos, "no permitidas"):
                er.validar_parametros(body_desde({**BASE, clave: "x"}))

    def test_rechaza_claves_obligatorias_ausentes(self):
        for clave in ("variante", "etapa", "semilla"):
            datos = dict(BASE)
            del datos[clave]
            with self.subTest(clave=clave), self.assertRaisesRegex(er.ParametrosInvalidos, clave):
                er.validar_parametros(body_desde(datos))

    def test_variante_invalida(self):
        for valor in ("", "-empieza-por-guion", ".punto", "con espacio", "ñandu", "a/b", "a;rm", "a\nb", 123, True, None):
            with self.subTest(valor=valor), self.assertRaisesRegex(er.ParametrosInvalidos, "variante"):
                er.validar_parametros(body_desde({**BASE, "variante": valor}))

    def test_variante_valida_admite_punto_guion_bajo(self):
        params = er.validar_parametros(body_desde({**BASE, "variante": "Golfo_v2.1-beta"}))
        self.assertEqual(params["variante"], "Golfo_v2.1-beta")

    def test_etapa_invalida(self):
        for valor in ("GOLFO", "mini", "minigolfo ", "", 1, None):
            with self.subTest(valor=valor), self.assertRaisesRegex(er.ParametrosInvalidos, "etapa"):
                er.validar_parametros(body_desde({**BASE, "etapa": valor}))
        self.assertEqual(er.validar_parametros(body_desde({**BASE, "etapa": "golfo"}))["etapa"], "golfo")

    def test_semilla_valida_en_limites(self):
        for valor in (0, 2**32 - 1):
            self.assertEqual(er.validar_parametros(body_desde({**BASE, "semilla": valor}))["semilla"], valor)

    def test_semilla_invalida(self):
        for valor in (-1, 2**32, True, False, 42.0, "42", None):
            with self.subTest(valor=valor), self.assertRaisesRegex(er.ParametrosInvalidos, "semilla"):
                er.validar_parametros(body_desde({**BASE, "semilla": valor}))

    def test_pasos_y_microbatch_validos_en_limites(self):
        params = er.validar_parametros(body_desde({
            **BASE, "pasos": er.MAX_PASOS, "microbatch": er.MAX_MICROBATCH,
        }))
        self.assertEqual(params["pasos"], er.MAX_PASOS)
        self.assertEqual(params["microbatch"], er.MAX_MICROBATCH)
        params = er.validar_parametros(body_desde({**BASE, "pasos": 1, "microbatch": 1}))
        self.assertEqual((params["pasos"], params["microbatch"]), (1, 1))

    def test_pasos_y_microbatch_invalidos(self):
        maximos = {"pasos": er.MAX_PASOS, "microbatch": er.MAX_MICROBATCH}
        for nombre, maximo in maximos.items():
            for valor in (0, -1, maximo + 1, True, 1.5, "40", [1]):
                with self.subTest(nombre=nombre, valor=valor), \
                        self.assertRaisesRegex(er.ParametrosInvalidos, nombre):
                    er.validar_parametros(body_desde({**BASE, nombre: valor}))

    def test_pasos_y_microbatch_null_o_ausentes(self):
        params = er.validar_parametros(bloque_yaml(
            "variante: hnet-causal\netapa: minigolfo\nsemilla: 42\npasos: null\nmicrobatch: ~\n"
        ))
        self.assertIsNone(params["pasos"])
        self.assertIsNone(params["microbatch"])

    def test_salida_valida_se_normaliza(self):
        casos = {
            "resultados/mi-run": "resultados/mi-run",
            "resultados/mi-run/sub": "resultados/mi-run/sub",
            "resultados//mi-run/": "resultados/mi-run",
            "resultados/./mi-run": "resultados/mi-run",
        }
        for entrada, esperada in casos.items():
            with self.subTest(entrada=entrada):
                self.assertEqual(er.normalizar_salida(entrada), esperada)

    def test_salida_invalida(self):
        casos = (
            "", "   ", "/tmp/fuera", "resultados", "resultados/", "resultados/../fuera",
            "resultados/a/../../b", "otro/x", "resultados\\x", " resultados/x",
            "resultados/x ", "resultados/x\ny", "resultados/x\x00", "resultados/..",
        )
        for valor in casos:
            with self.subTest(valor=valor), self.assertRaises(er.ParametrosInvalidos):
                er.normalizar_salida(valor)
        for valor in (123, True, None, ["resultados/x"]):
            with self.subTest(valor=valor), self.assertRaises(er.ParametrosInvalidos):
                er.normalizar_salida(valor)

    def test_validar_parametros_rechaza_salida_fuera(self):
        with self.assertRaisesRegex(er.ParametrosInvalidos, "salida|resultados"):
            er.validar_parametros(body_desde({**BASE, "salida": "resultados/../fuera"}))

    def test_ruta_salida_por_defecto_y_explicita(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            params = er.validar_parametros(body_desde(BASE))
            self.assertEqual(
                er.ruta_salida(params, root),
                (root / "resultados/baseline/minigolfo/hnet-causal-s42").resolve(),
            )
            params = er.validar_parametros(body_desde({**BASE, "etapa": "golfo", "pasos": 40}))
            self.assertEqual(
                er.ruta_salida(params, root),
                (root / "resultados/baseline/golfo/hnet-causal-s42-p40").resolve(),
            )
            params = er.validar_parametros(body_desde({**BASE, "salida": "resultados/mi-run"}))
            self.assertEqual(er.ruta_salida(params, root), (root / "resultados/mi-run").resolve())

    def test_ruta_salida_no_escapa_por_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "resultados").mkdir()
            fuera = root / "fuera"
            fuera.mkdir()
            os.symlink(fuera, root / "resultados" / "enlace")
            params = {"variante": "x", "etapa": "minigolfo", "semilla": 1, "salida": "resultados/enlace/run"}
            with self.assertRaisesRegex(er.ParametrosInvalidos, "resultados"):
                er.ruta_salida(params, root)
            params = {"variante": "x", "etapa": "minigolfo", "semilla": 1, "salida": str(fuera / "run")}
            with self.assertRaisesRegex(er.ParametrosInvalidos, "resultados"):
                er.ruta_salida(params, root)

    def test_construir_comando_completo(self):
        params = er.validar_parametros(body_desde({
            **BASE, "pasos": 40, "microbatch": 8, "salida": "resultados/mi-run",
        }))
        self.assertEqual(er.construir_comando(params, nproc_per_node=4, root=Path("/repo")), [
            "torchrun", "--nproc_per_node=4", "baseline/train.py",
            "--etapa", "minigolfo", "--variante", "hnet-causal", "--semilla", "42",
            "--salida", "resultados/mi-run", "--pasos", "40", "--microbatch", "8",
        ])

    def test_construir_comando_minimo_omite_opcionales(self):
        params = er.validar_parametros(body_desde(BASE))
        self.assertEqual(er.construir_comando(params, nproc_per_node=2, root=Path("/repo")), [
            "torchrun", "--nproc_per_node=2", "baseline/train.py",
            "--etapa", "minigolfo", "--variante", "hnet-causal", "--semilla", "42",
            "--salida", "resultados/baseline/minigolfo/hnet-causal-s42",
        ])

    def test_construir_comando_rechaza_nproc_invalido(self):
        params = er.validar_parametros(body_desde(BASE))
        for valor in (0, -1, True, 1.5, "2"):
            with self.subTest(valor=valor), self.assertRaises(er.ParametrosInvalidos):
                er.construir_comando(params, nproc_per_node=valor, root=Path("/repo"))


class GithubCli(unittest.TestCase):
    def test_gh_exito_pasa_argumentos(self):
        with patch.object(er.subprocess, "run", return_value=respuesta("ok")) as run:
            self.assertEqual(er.gh("issue", "list", "--repo", "x/y").stdout, "ok")
        run.assert_called_once_with(
            ["gh", "issue", "list", "--repo", "x/y"], capture_output=True, text=True, timeout=120.0,
        )

    def test_gh_fallo_incluye_ultima_linea(self):
        fallo = respuesta("", 1, "primera línea\nlínea final\n")
        with patch.object(er.subprocess, "run", return_value=fallo):
            with self.assertRaisesRegex(er.RunnerError, "código 1: línea final"):
                er.gh("issue", "list")
        fallo = respuesta("", 2, "")
        with patch.object(er.subprocess, "run", return_value=fallo):
            with self.assertRaisesRegex(er.RunnerError, "sin detalle"):
                er.gh("issue", "list")

    def test_gh_sin_binario_o_timeout(self):
        with patch.object(er.subprocess, "run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(er.RunnerError, "No se encontró el comando `gh`"):
                er.gh("issue", "list")
        with patch.object(er.subprocess, "run", side_effect=subprocess.TimeoutExpired("gh", 5)):
            with self.assertRaisesRegex(er.RunnerError, "tiempo límite"):
                er.gh("issue", "list")

    def test_issues_con_etiqueta_ordena_y_pide_campos(self):
        datos = [
            {"number": 9, "createdAt": "2026-12-29T10:00:00Z"},
            {"number": 3, "createdAt": "2026-12-29T09:00:00Z"},
            {"number": 5, "createdAt": "2026-12-29T09:00:00Z"},
        ]
        with patch.object(er, "gh", return_value=respuesta(json.dumps(datos))) as gh:
            issues = er.issues_con_etiqueta("org/repo", "experimento:pendiente")
        self.assertEqual([i["number"] for i in issues], [3, 5, 9])
        gh.assert_called_once_with(
            "issue", "list", "--repo", "org/repo", "--label", "experimento:pendiente",
            "--state", "open", "--limit", "100",
            "--json", "number,title,body,createdAt,labels,updatedAt",
        )

    def test_issues_con_etiqueta_rechaza_respuesta_no_lista(self):
        with patch.object(er, "gh", return_value=respuesta("{}")):
            with self.assertRaises(er.RunnerError):
                er.issues_con_etiqueta("org/repo", "x")

    def test_get_queued_issues_usa_etiqueta_pendiente(self):
        with patch.object(er, "issues_con_etiqueta", return_value=[{"number": 1}]) as consultar:
            self.assertEqual(er.get_queued_issues("org/repo"), [{"number": 1}])
        consultar.assert_called_once_with("org/repo", er.LABEL_PENDIENTE)

    def test_actualizar_etiquetas(self):
        with patch.object(er, "gh") as gh:
            er.actualizar_etiquetas("org/repo", 5, quitar="a", poner="b")
            er.actualizar_etiquetas("org/repo", 5, quitar="a")
            er.actualizar_etiquetas("org/repo", 5, poner="b")
            er.actualizar_etiquetas("org/repo", 5)
        self.assertEqual(gh.call_args_list, [
            call("issue", "edit", "5", "--repo", "org/repo", "--remove-label", "a", "--add-label", "b"),
            call("issue", "edit", "5", "--repo", "org/repo", "--remove-label", "a"),
            call("issue", "edit", "5", "--repo", "org/repo", "--add-label", "b"),
            call("issue", "edit", "5", "--repo", "org/repo"),
        ])

    def test_listar_comentarios_aplana_paginas(self):
        paginas = [[{"id": 2}], [{"id": 1}, {"id": 3}]]
        with patch.object(er, "gh", return_value=respuesta(json.dumps(paginas))) as gh:
            comentarios = er.listar_comentarios("org/repo", 7)
        self.assertEqual([c["id"] for c in comentarios], [2, 1, 3])
        gh.assert_called_once_with(
            "api", "--paginate", "--slurp", "repos/org/repo/issues/7/comments?per_page=100",
        )

    def test_listar_comentarios_rechaza_respuestas_invalidas(self):
        for stdout in ("no json", "{}", '"texto"'):
            with self.subTest(stdout=stdout), patch.object(er, "gh", return_value=respuesta(stdout)):
                with self.assertRaises(er.RunnerError):
                    er.listar_comentarios("org/repo", 7)

    def test_crear_comentario_valida_respuesta(self):
        salida = json.dumps({"id": 11, "created_at": "2026-12-29T10:00:00Z"})
        with patch.object(er, "gh", return_value=respuesta(salida)) as gh:
            datos = er.crear_comentario("org/repo", 7, "hola")
        self.assertEqual(datos["id"], 11)
        gh.assert_called_once_with(
            "api", "--method", "POST", "repos/org/repo/issues/7/comments", "-f", "body=hola",
        )
        for stdout in ("no json", "{}", json.dumps({"id": "11", "created_at": "x"}), json.dumps([1])):
            with self.subTest(stdout=stdout), patch.object(er, "gh", return_value=respuesta(stdout)):
                with self.assertRaises(er.RunnerError):
                    er.crear_comentario("org/repo", 7, "hola")

    def test_editar_y_borrar_comentario(self):
        with patch.object(er, "gh") as gh:
            er.editar_comentario("org/repo", 42, "nuevo")
            er.borrar_comentario("org/repo", 42)
        self.assertEqual(gh.call_args_list, [
            call("api", "--method", "PATCH", "repos/org/repo/issues/comments/42", "-f", "body=nuevo"),
            call("api", "--method", "DELETE", "repos/org/repo/issues/comments/42"),
        ])

    def test_estado_issue_y_sigue_pendiente(self):
        abierta = {"state": "OPEN", "labels": [{"name": er.LABEL_PENDIENTE}]}
        with patch.object(er, "gh", return_value=respuesta(json.dumps(abierta))) as gh:
            self.assertTrue(er.sigue_pendiente("org/repo", 7))
        gh.assert_called_once_with("issue", "view", "7", "--repo", "org/repo", "--json", "state,labels")
        with patch.object(er, "gh", return_value=respuesta(json.dumps({"state": "CLOSED", "labels": [{"name": er.LABEL_PENDIENTE}]}))):
            self.assertFalse(er.sigue_pendiente("org/repo", 7))
        with patch.object(er, "gh", return_value=respuesta(json.dumps({"state": "OPEN", "labels": [{"name": er.LABEL_EJECUTANDO}]}))):
            self.assertFalse(er.sigue_pendiente("org/repo", 7))
        self.assertEqual(
            er.etiquetas_de({"labels": [{"name": "a"}, "b", None, {"sin": "nombre"}]}), {"a", "b"},
        )
        with patch.object(er, "gh", return_value=respuesta("[]")):
            with self.assertRaises(er.RunnerError):
                er.estado_issue("org/repo", 7)


class ResolverTorchrun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.bin = self.tmp / "venv" / "bin"
        self.bin.mkdir(parents=True)
        self.python = self.bin / "python"
        self.python.write_text("", encoding="utf-8")

    def _crear_torchrun(self, modo=0o755):
        ruta = self.bin / "torchrun"
        ruta.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        ruta.chmod(modo)
        return ruta

    def test_encuentra_torchrun_junto_al_interprete_aunque_no_este_en_el_path(self):
        torchrun = self._crear_torchrun()
        with (
            patch.object(er.sys, "executable", str(self.python)),
            patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}),
        ):
            self.assertEqual(er.resolver_torchrun(), str(torchrun))

    def test_prefiere_el_vecino_al_torchrun_del_path(self):
        torchrun = self._crear_torchrun()
        otro_bin = self.tmp / "otro" / "bin"
        otro_bin.mkdir(parents=True)
        otro = otro_bin / "torchrun"
        otro.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        otro.chmod(0o755)
        with (
            patch.object(er.sys, "executable", str(self.python)),
            patch.dict(os.environ, {"PATH": str(otro_bin)}),
        ):
            self.assertEqual(er.resolver_torchrun(), str(torchrun))

    def test_sin_vecino_devuelve_torchrun_para_buscarlo_en_el_path(self):
        with patch.object(er.sys, "executable", str(self.python)):
            self.assertEqual(er.resolver_torchrun(), "torchrun")

    def test_ignora_vecino_sin_permiso_de_ejecucion(self):
        self._crear_torchrun(0o644)
        with patch.object(er.sys, "executable", str(self.python)):
            self.assertEqual(er.resolver_torchrun(), "torchrun")

    def test_ignora_vecino_que_es_un_directorio(self):
        (self.bin / "torchrun").mkdir()
        with patch.object(er.sys, "executable", str(self.python)):
            self.assertEqual(er.resolver_torchrun(), "torchrun")

    def test_interprete_vacio_devuelve_torchrun(self):
        with patch.object(er.sys, "executable", ""):
            self.assertEqual(er.resolver_torchrun(), "torchrun")

    def test_no_resuelve_symlink_del_interprete(self):
        # En un venv real sys.executable suele ser un symlink; hay que buscar junto al symlink.
        real = self.tmp / "base" / "python3"
        real.parent.mkdir(parents=True)
        real.write_text("", encoding="utf-8")
        real.chmod(0o755)
        self.python.unlink()
        self.python.symlink_to(real)
        torchrun = self._crear_torchrun()
        with patch.object(er.sys, "executable", str(self.python)):
            self.assertEqual(er.resolver_torchrun(), str(torchrun))


class Entrenamiento(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_run_experiment_exito(self):
        datos = {**BASE, "pasos": 40, "microbatch": 8, "salida": "resultados/mi-run"}
        params = er.validar_parametros(body_desde(datos))
        comando_esperado = er.construir_comando(params, nproc_per_node=2, root=self.root)
        comando_esperado[0] = er.resolver_torchrun()
        resumen = {
            "parametros": 1234567, "tokens": 5000000, "flops_6nd": 3.7e16,
            "segundos": 2270.4, "vram_max_gb": 11.124,
        }

        def falso_run(comando, **kwargs):
            self.assertEqual(comando, comando_esperado)
            self.assertEqual(kwargs["cwd"], self.root)
            self.assertIs(kwargs["stderr"], subprocess.STDOUT)
            self.assertIs(kwargs["check"], False)
            self.assertNotIn("shell", kwargs)
            destino = self.root / comando[comando.index("--salida") + 1]
            destino.mkdir(parents=True, exist_ok=True)
            (destino / "resumen.json").write_text(json.dumps(resumen), encoding="utf-8")
            kwargs["stdout"].write("entrenando...\n")
            return subprocess.CompletedProcess(comando, 0)

        with patch.object(er.subprocess, "run", side_effect=falso_run) as run:
            texto = er.run_experiment(
                issue(body=body_desde(datos), number=17, title="Prueba\n  runner"),
                nproc_per_node=2, root=self.root, run_id="a" * 32,
            )
        run.assert_called_once()
        self.assertIn("- Salida: `resultados/mi-run`", texto)
        self.assertIn("- Log: `resultados/runner/issue-17-aaaaaaaa.log`", texto)
        self.assertIn("1.234.567 parámetros", texto)
        self.assertIn("5.000.000 tokens", texto)
        self.assertIn("3.700e+16 FLOPs (6ND)", texto)
        self.assertIn("2270 s", texto)
        self.assertIn("11.12 GiB de VRAM máx.", texto)
        self.assertIn("evaluar_ejecucion.py", texto)
        self.assertIn("preparar_envio.py", texto)
        log = self.root / "resultados/runner/issue-17-aaaaaaaa.log"
        contenido = log.read_text(encoding="utf-8")
        self.assertIn("# issue #17 · Prueba runner", contenido)
        self.assertIn("# run " + "a" * 32, contenido)
        self.assertIn("$ " + shlex.join(comando_esperado) + "\n", contenido)
        self.assertIn("entrenando...", contenido)

    def test_run_experiment_sin_resumen_json(self):
        def falso_run(comando, **kwargs):
            return subprocess.CompletedProcess(comando, 0)

        with patch.object(er.subprocess, "run", side_effect=falso_run):
            texto = er.run_experiment(issue(number=3), root=self.root, run_id="b" * 32)
        self.assertIn("- Salida: `resultados/baseline/minigolfo/hnet-causal-s42`", texto)
        self.assertIn("- Log: `resultados/runner/issue-3-bbbbbbbb.log`", texto)
        self.assertNotIn("parámetros", texto)
        self.assertTrue((self.root / "resultados/runner/issue-3-bbbbbbbb.log").is_file())

    def test_run_experiment_fallo_muestra_cola_del_log(self):
        def falso_run(comando, **kwargs):
            for numero in range(1, 26):
                kwargs["stdout"].write(f"error {numero}\n")
            return subprocess.CompletedProcess(comando, 2)

        with patch.object(er.subprocess, "run", side_effect=falso_run):
            with self.assertRaises(er.RunnerError) as ctx:
                er.run_experiment(issue(number=5), root=self.root, run_id="c" * 32)
        mensaje = str(ctx.exception)
        self.assertIn("código 2", mensaje)
        self.assertIn("resultados/runner/issue-5-cccccccc.log", mensaje)
        self.assertIn("error 25", mensaje)
        self.assertIn("error 6", mensaje)
        self.assertNotIn("error 5\n", mensaje)
        log = (self.root / "resultados/runner/issue-5-cccccccc.log").read_text(encoding="utf-8")
        self.assertIn("error 1\n", log)
        self.assertIn("error 25\n", log)

    def test_run_experiment_torchrun_ausente(self):
        with patch.object(er.subprocess, "run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(
                er.RunnerError, "torchrun.*ni junto al intérprete actual ni en el PATH",
            ):
                er.run_experiment(issue(), root=self.root, run_id="d" * 32)
        self.assertTrue((self.root / "resultados/runner/issue-7-dddddddd.log").is_file())

    def test_run_experiment_usa_torchrun_del_venv_aunque_no_este_en_el_path(self):
        # Caso cron: .venv/bin/python sin activar el entorno y con un PATH mínimo.
        bin_venv = self.root / "venv" / "bin"
        bin_venv.mkdir(parents=True)
        python = bin_venv / "python"
        python.write_text("", encoding="utf-8")
        torchrun = bin_venv / "torchrun"
        torchrun.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        torchrun.chmod(0o755)
        datos = {**BASE, "pasos": 5}
        params = er.validar_parametros(body_desde(datos))
        comando_esperado = er.construir_comando(params, nproc_per_node=1, root=self.root)
        comando_esperado[0] = str(torchrun)

        def falso_run(comando, **kwargs):
            return subprocess.CompletedProcess(comando, 0)

        with (
            patch.object(er.sys, "executable", str(python)),
            patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}),
            patch.object(er.subprocess, "run", side_effect=falso_run) as run,
        ):
            er.run_experiment(
                issue(number=9, body=body_desde(datos)), root=self.root, run_id="f" * 32,
            )
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], comando_esperado)
        self.assertEqual(run.call_args.args[0][0], str(torchrun))
        contenido = (self.root / "resultados/runner/issue-9-ffffffff.log").read_text(encoding="utf-8")
        self.assertIn("$ " + shlex.join(comando_esperado) + "\n", contenido)

    def test_run_experiment_error_de_sistema(self):
        with patch.object(er.subprocess, "run", side_effect=OSError("permiso denegado")):
            with self.assertRaisesRegex(er.RunnerError, "No se pudo lanzar"):
                er.run_experiment(issue(), root=self.root, run_id="e" * 32)

    def test_run_experiment_no_lanza_si_parametros_invalidos(self):
        with patch.object(er.subprocess, "run") as run:
            with self.assertRaises(er.ParametrosInvalidos):
                er.run_experiment(issue(body=body_desde({**BASE, "semilla": -1})), root=self.root)
        run.assert_not_called()
        self.assertFalse((self.root / "resultados").exists())

    def test_formatear_resumen_ignora_datos_no_numericos(self):
        texto = er.formatear_resumen(
            {"parametros": True, "tokens": "muchos", "flops_6nd": None, "segundos": [], "vram_max_gb": 0},
            "resultados/x", "resultados/runner/l.log",
        )
        self.assertIn("- Salida: `resultados/x`", texto)
        self.assertIn("- Log: `resultados/runner/l.log`", texto)
        self.assertNotIn("parámetros", texto)
        self.assertNotIn("tokens", texto)
        self.assertIn("0.00 GiB de VRAM máx.", texto)
        self.assertIn("evaluar_ejecucion.py", texto)

    def test_resumen_entrenamiento_tolera_ficheros_invalidos(self):
        self.assertEqual(er._resumen_entrenamiento(self.root), {})
        (self.root / "resumen.json").write_text("{roto", encoding="utf-8")
        self.assertEqual(er._resumen_entrenamiento(self.root), {})
        (self.root / "resumen.json").write_text("[1, 2]", encoding="utf-8")
        self.assertEqual(er._resumen_entrenamiento(self.root), {})


class Reclamacion(unittest.TestCase):
    def _comentario(self, ident, run_id, created_at, *, estado=False, updated_at=None):
        cuerpo = (
            er.cuerpo_estado(run_id, INICIO) if estado else marca_reclamo(run_id)
        )
        return {
            "id": ident, "body": cuerpo, "created_at": created_at,
            "updated_at": updated_at or created_at,
        }

    def test_gana_el_comentario_de_menor_id(self):
        comentarios = [
            self._comentario(101, RUN_B, "2026-12-29T10:00:01Z"),
            self._comentario(100, RUN_A, "2026-12-29T10:00:00Z"),
        ]
        with (
            patch.object(er, "crear_comentario", return_value={"id": 100, "created_at": "2026-12-29T10:00:00Z"}) as crear,
            patch.object(er, "listar_comentarios", return_value=comentarios),
            patch.object(er, "sigue_pendiente", return_value=True) as pendiente,
            patch.object(er, "actualizar_etiquetas") as etiquetas,
            patch.object(er, "editar_comentario") as editar,
            patch.object(er, "borrar_comentario") as borrar,
        ):
            dormir = Mock()
            resultado = er.reclamar_issue("org/repo", 7, RUN_A, espera=2.0, dormir=dormir, inicio=INICIO)
        self.assertEqual(resultado, 100)
        dormir.assert_called_once_with(2.0)
        crear.assert_called_once_with("org/repo", 7, marca_reclamo(RUN_A))
        pendiente.assert_called_once_with("org/repo", 7)
        etiquetas.assert_called_once_with(
            "org/repo", 7, quitar=er.LABEL_PENDIENTE, poner=er.LABEL_EJECUTANDO,
        )
        editar.assert_called_once()
        self.assertEqual(editar.call_args.args[:2], ("org/repo", 100))
        cuerpo = editar.call_args.args[2]
        self.assertIn(marca_reclamo(RUN_A), cuerpo)
        self.assertIn(f"<!-- experiment-runner:status:{RUN_A} -->", cuerpo)
        self.assertIn("Runner iniciado", cuerpo)
        self.assertIn("2026-12-29 10:00:00 UTC", cuerpo)
        borrar.assert_not_called()

    def test_pierde_y_borra_su_comentario(self):
        comentarios = [
            self._comentario(100, RUN_A, "2026-12-29T10:00:00Z"),
            self._comentario(101, RUN_B, "2026-12-29T10:00:01Z"),
        ]
        with (
            patch.object(er, "crear_comentario", return_value={"id": 101, "created_at": "2026-12-29T10:00:01Z"}),
            patch.object(er, "listar_comentarios", return_value=comentarios),
            patch.object(er, "sigue_pendiente") as pendiente,
            patch.object(er, "actualizar_etiquetas") as etiquetas,
            patch.object(er, "editar_comentario") as editar,
            patch.object(er, "borrar_comentario") as borrar,
        ):
            resultado = er.reclamar_issue("org/repo", 7, RUN_B, espera=2.0, dormir=Mock(), inicio=INICIO)
        self.assertIsNone(resultado)
        borrar.assert_called_once_with("org/repo", 101)
        pendiente.assert_not_called()
        etiquetas.assert_not_called()
        editar.assert_not_called()

    def test_ve_al_ganador_aunque_ya_haya_convertido_su_comentario_en_estado(self):
        # El ganador conserva la marca de reclamación al editar el comentario; si la borrara,
        # un candidato que consulta después creería que no hay competencia y ejecutaría de más.
        comentarios = [
            self._comentario(100, RUN_A, "2026-12-29T10:00:00Z", estado=True, updated_at="2026-12-29T10:00:02Z"),
            self._comentario(101, RUN_B, "2026-12-29T10:00:01Z"),
        ]
        with (
            patch.object(er, "crear_comentario", return_value={"id": 101, "created_at": "2026-12-29T10:00:01Z"}),
            patch.object(er, "listar_comentarios", return_value=comentarios),
            patch.object(er, "sigue_pendiente", return_value=True) as pendiente,
            patch.object(er, "actualizar_etiquetas") as etiquetas,
            patch.object(er, "editar_comentario") as editar,
            patch.object(er, "borrar_comentario") as borrar,
        ):
            resultado = er.reclamar_issue("org/repo", 7, RUN_B, espera=2.0, dormir=Mock(), inicio=INICIO)
        self.assertIsNone(resultado)
        borrar.assert_called_once_with("org/repo", 101)
        pendiente.assert_not_called()
        etiquetas.assert_not_called()
        editar.assert_not_called()

    def test_ignora_reclamaciones_antiguas_y_comentarios_raros(self):
        comentarios = [
            {"id": 1, "body": marca_reclamo("f" * 32), "created_at": "2026-12-29T09:00:00Z"},
            {"id": 5, "body": "comentario normal", "created_at": "2026-12-29T10:00:10Z"},
            {"id": 6, "body": marca_reclamo("e" * 32), "created_at": None},
            {"id": 200, "body": marca_reclamo(RUN_A), "created_at": "2026-12-29T10:00:10Z"},
        ]
        with (
            patch.object(er, "crear_comentario", return_value={"id": 200, "created_at": "2026-12-29T10:00:10Z"}),
            patch.object(er, "listar_comentarios", return_value=comentarios),
            patch.object(er, "sigue_pendiente", return_value=True),
            patch.object(er, "actualizar_etiquetas") as etiquetas,
            patch.object(er, "editar_comentario") as editar,
        ):
            resultado = er.reclamar_issue("org/repo", 7, RUN_A, espera=2.0, dormir=Mock(), inicio=INICIO)
        self.assertEqual(resultado, 200)
        etiquetas.assert_called_once()
        editar.assert_called_once()

    def test_si_la_issue_ya_no_esta_pendiente_se_retira(self):
        with (
            patch.object(er, "crear_comentario", return_value={"id": 100, "created_at": "2026-12-29T10:00:00Z"}),
            patch.object(er, "listar_comentarios", return_value=[self._comentario(100, RUN_A, "2026-12-29T10:00:00Z")]),
            patch.object(er, "sigue_pendiente", return_value=False),
            patch.object(er, "actualizar_etiquetas") as etiquetas,
            patch.object(er, "editar_comentario") as editar,
            patch.object(er, "borrar_comentario") as borrar,
        ):
            self.assertIsNone(er.reclamar_issue("org/repo", 7, RUN_A, espera=2.0, dormir=Mock()))
        borrar.assert_called_once_with("org/repo", 100)
        etiquetas.assert_not_called()
        editar.assert_not_called()

    def test_sin_candidatos_propios_falla_y_limpia(self):
        with (
            patch.object(er, "crear_comentario", return_value={"id": 100, "created_at": "2026-12-29T10:00:00Z"}),
            patch.object(er, "listar_comentarios", return_value=[]),
            patch.object(er, "actualizar_etiquetas") as etiquetas,
            patch.object(er, "borrar_comentario") as borrar,
        ):
            with self.assertRaisesRegex(er.RunnerError, "No se encontró"):
                er.reclamar_issue("org/repo", 7, RUN_A, espera=1.0, dormir=Mock())
        borrar.assert_called_once_with("org/repo", 100)
        etiquetas.assert_not_called()

    def test_si_falla_el_cambio_de_etiquetas_limpia(self):
        with (
            patch.object(er, "crear_comentario", return_value={"id": 100, "created_at": "2026-12-29T10:00:00Z"}),
            patch.object(er, "listar_comentarios", return_value=[self._comentario(100, RUN_A, "2026-12-29T10:00:00Z")]),
            patch.object(er, "sigue_pendiente", return_value=True),
            patch.object(er, "actualizar_etiquetas", side_effect=er.RunnerError("sin permisos")) as etiquetas,
            patch.object(er, "editar_comentario") as editar,
            patch.object(er, "borrar_comentario") as borrar,
        ):
            with self.assertRaisesRegex(er.RunnerError, "sin permisos"):
                er.reclamar_issue("org/repo", 7, RUN_A, espera=1.0, dormir=Mock())
        etiquetas.assert_called_once_with("org/repo", 7, quitar=er.LABEL_PENDIENTE, poner=er.LABEL_EJECUTANDO)
        editar.assert_not_called()
        borrar.assert_called_once_with("org/repo", 100)

    def test_si_falla_editar_estado_revierte_etiquetas(self):
        with (
            patch.object(er, "crear_comentario", return_value={"id": 100, "created_at": "2026-12-29T10:00:00Z"}),
            patch.object(er, "listar_comentarios", return_value=[self._comentario(100, RUN_A, "2026-12-29T10:00:00Z")]),
            patch.object(er, "sigue_pendiente", return_value=True),
            patch.object(er, "actualizar_etiquetas") as etiquetas,
            patch.object(er, "editar_comentario", side_effect=er.RunnerError("caído")) as editar,
            patch.object(er, "borrar_comentario") as borrar,
        ):
            with self.assertRaisesRegex(er.RunnerError, "caído"):
                er.reclamar_issue("org/repo", 7, RUN_A, espera=1.0, dormir=Mock())
        self.assertEqual(etiquetas.call_args_list, [
            call("org/repo", 7, quitar=er.LABEL_PENDIENTE, poner=er.LABEL_EJECUTANDO),
            call("org/repo", 7, quitar=er.LABEL_EJECUTANDO, poner=er.LABEL_PENDIENTE),
        ])
        editar.assert_called_once()
        borrar.assert_called_once_with("org/repo", 100)

    def test_espera_invalida(self):
        with patch.object(er, "crear_comentario") as crear:
            for espera in (-1, float("nan"), float("inf")):
                with self.subTest(espera=espera), self.assertRaises(ValueError):
                    er.reclamar_issue("org/repo", 7, RUN_A, espera=espera, dormir=Mock())
        crear.assert_not_called()

    def test_cuerpo_estado_conserva_marca_y_latido(self):
        cuerpo = er.cuerpo_estado(
            RUN_A, INICIO, datetime(2026, 12, 29, 10, 5, 3, tzinfo=timezone.utc),
        )
        self.assertIn(marca_reclamo(RUN_A), cuerpo)
        self.assertIn(f"<!-- experiment-runner:status:{RUN_A} -->", cuerpo)
        self.assertIn("2026-12-29 10:00:00 UTC", cuerpo)
        self.assertIn("último latido 10:05:03 UTC", cuerpo)

    def test_latido_actualiza_comentario(self):
        evento = threading.Event()
        llamadas = []

        def falso_editar(repo, comentario_id, cuerpo):
            llamadas.append((repo, comentario_id, cuerpo))
            evento.set()

        with patch.object(er, "editar_comentario", side_effect=falso_editar):
            latido = er.Latido("org/repo", 77, RUN_A, inicio=INICIO, intervalo=0.01)
            latido.start()
            self.assertTrue(evento.wait(2.0))
            latido.detener()
        self.assertFalse(latido.is_alive())
        repo, comentario_id, cuerpo = llamadas[0]
        self.assertEqual((repo, comentario_id), ("org/repo", 77))
        self.assertIn(marca_reclamo(RUN_A), cuerpo)
        self.assertIn(f"<!-- experiment-runner:status:{RUN_A} -->", cuerpo)
        self.assertIn("último latido", cuerpo)

    def test_latido_sobrevive_a_un_error_de_github(self):
        evento = threading.Event()
        intentos = []

        def falso_editar(repo, comentario_id, cuerpo):
            intentos.append(cuerpo)
            if len(intentos) == 1:
                raise er.RunnerError("fallo temporal")
            evento.set()

        with patch.object(er, "editar_comentario", side_effect=falso_editar):
            latido = er.Latido("org/repo", 77, RUN_A, inicio=INICIO, intervalo=0.01)
            latido.start()
            self.assertTrue(evento.wait(2.0))
            latido.detener()
        self.assertGreaterEqual(len(intentos), 2)
        self.assertFalse(latido.is_alive())

    def test_latido_rechaza_intervalo_invalido(self):
        for intervalo in (0, -1, float("nan"), float("inf")):
            with self.subTest(intervalo=intervalo), self.assertRaises(ValueError):
                er.Latido("org/repo", 77, RUN_A, intervalo=intervalo)


class RecuperacionYFinalizacion(unittest.TestCase):
    def test_recuperar_colgadas_devuelve_solo_lease_caducado(self):
        ahora = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
        issues = [
            {"number": 1, "updatedAt": "2026-12-29T11:55:00Z", "createdAt": "2026-12-29T08:00:00Z"},
            {"number": 2, "updatedAt": "2026-12-29T11:55:00Z", "createdAt": "2026-12-29T08:00:00Z"},
            {"number": 3, "updatedAt": "2026-12-29T09:00:00Z", "createdAt": "2026-12-29T08:00:00Z"},
            {"number": 4, "updatedAt": "2026-12-29T11:59:00Z", "createdAt": "2026-12-29T08:00:00Z"},
        ]
        comentarios = {
            1: [{
                "body": er.cuerpo_estado(RUN_A, INICIO),
                "created_at": "2026-12-29T08:00:00Z", "updated_at": "2026-12-29T10:00:00Z",
            }],
            2: [{
                "body": er.cuerpo_estado(RUN_B, INICIO),
                "created_at": "2026-12-29T09:00:00Z", "updated_at": "2026-12-29T11:30:00Z",
            }],
            3: [{"body": "comentario normal", "created_at": "2026-12-29T11:59:00Z"}],
            4: [],
        }
        with (
            patch.object(er, "issues_con_etiqueta", return_value=issues) as consultar,
            patch.object(er, "listar_comentarios", side_effect=lambda repo, numero: comentarios[numero]),
            patch.object(er, "actualizar_etiquetas") as etiquetas,
            patch.object(er, "crear_comentario") as comentar,
        ):
            liberadas = er.recuperar_colgadas("org/repo", 3600.0, ahora=ahora)
        self.assertEqual(liberadas, [1, 3])
        consultar.assert_called_once_with("org/repo", er.LABEL_EJECUTANDO)
        self.assertEqual(etiquetas.call_args_list, [
            call("org/repo", 1, quitar=er.LABEL_EJECUTANDO, poner=er.LABEL_PENDIENTE),
            call("org/repo", 3, quitar=er.LABEL_EJECUTANDO, poner=er.LABEL_PENDIENTE),
        ])
        self.assertEqual(comentar.call_count, 2)
        for llamada in comentar.call_args_list:
            self.assertIn("Lease caducado", llamada.args[2])
            self.assertIn(er.LABEL_PENDIENTE, llamada.args[2])
            self.assertIn("60 min", llamada.args[2])

    def test_recuperar_colgadas_cuenta_reclamacion_reciente(self):
        ahora = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
        issues = [{"number": 5, "updatedAt": "2026-12-29T08:00:00Z", "createdAt": "2026-12-29T08:00:00Z"}]
        comentarios = [{
            "body": er.cuerpo_estado("f" * 32, INICIO),
            "created_at": "2026-12-29T08:00:00Z", "updated_at": "2026-12-29T10:00:00Z",
        }, {
            "body": marca_reclamo(RUN_A),
            "created_at": "2026-12-29T11:59:00Z", "updated_at": "2026-12-29T11:59:00Z",
        }]
        with (
            patch.object(er, "issues_con_etiqueta", return_value=issues),
            patch.object(er, "listar_comentarios", return_value=comentarios),
            patch.object(er, "actualizar_etiquetas") as etiquetas,
            patch.object(er, "crear_comentario") as comentar,
        ):
            self.assertEqual(er.recuperar_colgadas("org/repo", 3600.0, ahora=ahora), [])
        etiquetas.assert_not_called()
        comentar.assert_not_called()

    def test_recuperar_colgadas_rechaza_lease_invalido(self):
        with patch.object(er, "issues_con_etiqueta") as consultar:
            for lease in (0, -1, float("nan"), float("inf")):
                with self.subTest(lease=lease), self.assertRaises(ValueError):
                    er.recuperar_colgadas("org/repo", lease, ahora=datetime(2026, 12, 29, tzinfo=timezone.utc))
        consultar.assert_not_called()

    def test_recuperar_colgadas_tolera_fechas_invalidas(self):
        ahora = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
        issues = [{"number": 6, "updatedAt": None, "createdAt": None}]
        comentarios = [{"body": er.cuerpo_estado(RUN_A, INICIO), "updated_at": None, "created_at": None}]
        with (
            patch.object(er, "issues_con_etiqueta", return_value=issues),
            patch.object(er, "listar_comentarios", return_value=comentarios),
            patch.object(er, "actualizar_etiquetas") as etiquetas,
        ):
            self.assertEqual(er.recuperar_colgadas("org/repo", 60.0, ahora=ahora), [])
        etiquetas.assert_not_called()

    def test_finalizar_issue_exito_y_fallo(self):
        with (
            patch.object(er, "actualizar_etiquetas") as etiquetas,
            patch.object(er, "crear_comentario") as comentar,
            patch.object(er, "ahora_utc", return_value=datetime(2026, 12, 29, 12, 34, 56, tzinfo=timezone.utc)),
        ):
            er.finalizar_issue("org/repo", 7, True, "  resumen ok  ")
            er.finalizar_issue("org/repo", 8, False, "")
        self.assertEqual(etiquetas.call_args_list, [
            call("org/repo", 7, quitar=er.LABEL_EJECUTANDO, poner=er.LABEL_COMPLETADO),
            call("org/repo", 8, quitar=er.LABEL_EJECUTANDO, poner=er.LABEL_FALLIDO),
        ])
        self.assertEqual(comentar.call_args_list, [
            call("org/repo", 7, "✅ **Experimento completado** · 2026-12-29 12:34:56 UTC\n\nresumen ok"),
            call("org/repo", 8, "❌ **Experimento fallido** · 2026-12-29 12:34:56 UTC"),
        ])

    def test_finalizar_issue_intenta_ambas_operaciones(self):
        with (
            patch.object(er, "actualizar_etiquetas", side_effect=er.RunnerError("label")) as etiquetas,
            patch.object(er, "crear_comentario", side_effect=er.RunnerError("comentario")) as comentar,
        ):
            with self.assertRaises(er.RunnerError) as ctx:
                er.finalizar_issue("org/repo", 7, False, "detalle")
        etiquetas.assert_called_once()
        comentar.assert_called_once()
        self.assertIn("label", str(ctx.exception))
        self.assertIn("comentario", str(ctx.exception))
        self.assertIn("detalle", comentar.call_args.args[2])


class CandadoLocal(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_bloquea_y_libera(self):
        candado = er.bloquear_maquina(self.root, "run1")
        self.assertIsNotNone(candado)
        try:
            fichero = self.root / "resultados" / ".runner.lock"
            self.assertTrue(fichero.is_file())
            contenido = fichero.read_text(encoding="utf-8")
            self.assertIn(f"pid={os.getpid()}", contenido)
            self.assertIn("run=run1", contenido)
            self.assertIsNone(er.bloquear_maquina(self.root, "run2"))
        finally:
            er.liberar_candado(candado)
        candado = er.bloquear_maquina(self.root, "run3")
        self.assertIsNotNone(candado)
        er.liberar_candado(candado)
        er.liberar_candado(None)

    def test_error_al_crear_lock_se_envuelve(self):
        archivo = self.root / "no-es-carpeta"
        archivo.write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(er.RunnerError, "lock local"):
            er.bloquear_maquina(archivo)


class LatidoFalso:
    instancias: list["LatidoFalso"] = []

    def __init__(self, repo, comentario_id, run_id, *, inicio=None, intervalo=300.0):
        self.repo = repo
        self.comentario_id = comentario_id
        self.run_id = run_id
        self.inicio = inicio
        self.intervalo = intervalo
        self.iniciado = False
        self.detenido = False
        self.__class__.instancias.append(self)

    def start(self):
        self.iniciado = True

    def detener(self):
        self.detenido = True


@contextmanager
def entorno_main(root: Path, **cambios):
    LatidoFalso.instancias = []
    valores = {
        "ROOT": root,
        "recuperar_colgadas": Mock(return_value=[]),
        "get_queued_issues": Mock(return_value=[]),
        "reclamar_issue": Mock(return_value=100),
        "run_experiment": Mock(return_value="resumen ok"),
        "finalizar_issue": Mock(),
        "Latido": LatidoFalso,
    }
    valores.update(cambios)
    with ExitStack() as pila:
        for nombre, valor in valores.items():
            pila.enter_context(patch.object(er, nombre, valor))
        salida, error = io.StringIO(), io.StringIO()
        with redirect_stdout(salida), redirect_stderr(error):
            mocks = SimpleNamespace(**valores)
            mocks.salida = salida
            mocks.error = error
            yield mocks


class Main(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.issue = issue(number=7, title="Experimento de prueba")
        self.argv = ["--repo", "org/repo", "--nproc-per-node", "2"]

    def _assert_lock_libre(self):
        candado = er.bloquear_maquina(self.root, "comprobacion")
        self.assertIsNotNone(candado)
        er.liberar_candado(candado)

    def test_sin_cola_no_ejecuta_ni_escribe(self):
        with entorno_main(self.root, get_queued_issues=Mock(return_value=[])) as m:
            codigo = er.main(["--repo", "org/repo"])
        self.assertEqual(codigo, 0)
        m.recuperar_colgadas.assert_called_once_with("org/repo", 3600.0)
        m.get_queued_issues.assert_called_once_with("org/repo")
        m.reclamar_issue.assert_not_called()
        m.run_experiment.assert_not_called()
        m.finalizar_issue.assert_not_called()
        self.assertIn("No hay experimentos en cola.", m.salida.getvalue())
        self.assertEqual(m.error.getvalue(), "")
        self.assertEqual(LatidoFalso.instancias, [])
        self._assert_lock_libre()

    def test_flujo_completo_exito(self):
        argumentos = [
            "--repo", "org/repo", "--nproc-per-node", "4", "--espera-reclamo", "0",
            "--latido-segundos", "7", "--lease-minutos", "30",
        ]
        with entorno_main(
            self.root,
            get_queued_issues=Mock(return_value=[self.issue]),
            reclamar_issue=Mock(return_value=100),
            run_experiment=Mock(return_value="resumen ok"),
            ahora_utc=Mock(return_value=INICIO),
        ) as m:
            codigo = er.main(argumentos)
        self.assertEqual(codigo, 0)
        m.recuperar_colgadas.assert_called_once_with("org/repo", 1800.0)
        m.get_queued_issues.assert_called_once_with("org/repo")
        m.reclamar_issue.assert_called_once_with("org/repo", 7, ANY, espera=0.0, inicio=INICIO)
        run_id = m.reclamar_issue.call_args.args[2]
        self.assertEqual(len(run_id), 32)
        m.run_experiment.assert_called_once_with(
            self.issue, nproc_per_node=4, root=self.root, run_id=run_id,
        )
        m.finalizar_issue.assert_called_once_with("org/repo", 7, True, "resumen ok")
        self.assertEqual(len(LatidoFalso.instancias), 1)
        latido = LatidoFalso.instancias[0]
        self.assertEqual(
            (latido.repo, latido.comentario_id, latido.run_id, latido.intervalo, latido.inicio),
            ("org/repo", 100, run_id, 7.0, INICIO),
        )
        self.assertTrue(latido.iniciado)
        self.assertTrue(latido.detenido)
        self.assertIn("#7: completado.", m.salida.getvalue())
        self.assertEqual(m.error.getvalue(), "")
        self._assert_lock_libre()

    def test_fallo_del_entrenamiento_marca_fallido(self):
        with entorno_main(
            self.root,
            get_queued_issues=Mock(return_value=[self.issue]),
            run_experiment=Mock(side_effect=er.RunnerError("explota\nlínea 2")),
        ) as m:
            codigo = er.main(self.argv)
        self.assertEqual(codigo, 1)
        m.finalizar_issue.assert_called_once_with("org/repo", 7, False, "explota\nlínea 2")
        self.assertEqual(len(LatidoFalso.instancias), 1)
        self.assertTrue(LatidoFalso.instancias[0].iniciado)
        self.assertTrue(LatidoFalso.instancias[0].detenido)
        self.assertIn("Error: explota", m.error.getvalue())
        self.assertIn("#7: fallido.", m.salida.getvalue())
        self._assert_lock_libre()

    def test_excepcion_sin_mensaje_usa_nombre_del_tipo(self):
        with entorno_main(
            self.root,
            get_queued_issues=Mock(return_value=[self.issue]),
            run_experiment=Mock(side_effect=RuntimeError()),
        ) as m:
            codigo = er.main(self.argv)
        self.assertEqual(codigo, 1)
        m.finalizar_issue.assert_called_once_with("org/repo", 7, False, "RuntimeError")
        self._assert_lock_libre()

    def test_keyboard_interrupt_marca_fallido(self):
        with entorno_main(
            self.root,
            get_queued_issues=Mock(return_value=[self.issue]),
            run_experiment=Mock(side_effect=KeyboardInterrupt()),
        ) as m:
            codigo = er.main(self.argv)
        self.assertEqual(codigo, 1)
        m.finalizar_issue.assert_called_once_with(
            "org/repo", 7, False, "Interrumpido por el operador (KeyboardInterrupt).",
        )
        self.assertTrue(LatidoFalso.instancias[0].detenido)
        self._assert_lock_libre()

    def test_reclamacion_perdida_no_ejecuta(self):
        with entorno_main(
            self.root,
            get_queued_issues=Mock(return_value=[self.issue]),
            reclamar_issue=Mock(return_value=None),
        ) as m:
            codigo = er.main(self.argv)
        self.assertEqual(codigo, 0)
        m.run_experiment.assert_not_called()
        m.finalizar_issue.assert_not_called()
        self.assertEqual(LatidoFalso.instancias, [])
        self.assertIn("Otro runner ha reclamado", m.salida.getvalue())
        self._assert_lock_libre()

    def test_error_de_github_en_cola_devuelve_1(self):
        with entorno_main(
            self.root,
            get_queued_issues=Mock(side_effect=er.RunnerError("API caída")),
        ) as m:
            codigo = er.main(self.argv)
        self.assertEqual(codigo, 1)
        m.finalizar_issue.assert_not_called()
        self.assertIn("Error: API caída", m.error.getvalue())
        self._assert_lock_libre()

    def test_error_en_recuperacion_impide_seguir(self):
        with entorno_main(
            self.root,
            recuperar_colgadas=Mock(side_effect=er.RunnerError("sin red")),
        ) as m:
            codigo = er.main(self.argv)
        self.assertEqual(codigo, 1)
        m.get_queued_issues.assert_not_called()
        self.assertIn("Error: sin red", m.error.getvalue())
        self._assert_lock_libre()

    def test_anuncia_issues_recuperadas(self):
        with entorno_main(
            self.root,
            recuperar_colgadas=Mock(return_value=[3, 4]),
        ) as m:
            codigo = er.main(self.argv)
        self.assertEqual(codigo, 0)
        self.assertIn("#3 devuelta a la cola", m.salida.getvalue())
        self.assertIn("#4 devuelta a la cola", m.salida.getvalue())
        self._assert_lock_libre()

    def test_error_al_finalizar_devuelve_1(self):
        with entorno_main(
            self.root,
            get_queued_issues=Mock(return_value=[self.issue]),
            finalizar_issue=Mock(side_effect=er.RunnerError("gh caído")),
        ) as m:
            codigo = er.main(self.argv)
        self.assertEqual(codigo, 1)
        self.assertIn("Error: gh caído", m.error.getvalue())
        self.assertTrue(LatidoFalso.instancias[0].detenido)
        self._assert_lock_libre()

    def test_lock_ocupado_no_toca_la_cola(self):
        candado = er.bloquear_maquina(self.root, "otro")
        self.assertIsNotNone(candado)
        try:
            with entorno_main(self.root, get_queued_issues=Mock(return_value=[self.issue])) as m:
                codigo = er.main(self.argv)
            self.assertEqual(codigo, 0)
            m.recuperar_colgadas.assert_not_called()
            m.get_queued_issues.assert_not_called()
            m.reclamar_issue.assert_not_called()
            self.assertIn("Ya hay un experimento en marcha", m.salida.getvalue())
        finally:
            er.liberar_candado(candado)

    def test_argumentos_invalidos(self):
        casos = [
            ["--nproc-per-node", "0"], ["--espera-reclamo", "-1"],
            ["--espera-reclamo", "nan"], ["--lease-minutos", "0"],
            ["--lease-minutos", "inf"], ["--latido-segundos", "0"],
            ["--latido-segundos", "nan"],
        ]
        for argumentos in casos:
            with self.subTest(argumentos=argumentos):
                with entorno_main(self.root) as m:
                    with self.assertRaises(SystemExit) as ctx, redirect_stderr(io.StringIO()):
                        er.main(argumentos)
                self.assertEqual(ctx.exception.code, 2)
                m.get_queued_issues.assert_not_called()

    def test_parser_lee_variables_de_entorno(self):
        entorno = {"RUNNER_REPO": "otra/cola", "RUNNER_NPROC_PER_NODE": "3"}
        with patch.dict(os.environ, entorno, clear=False):
            args = er.construir_parser().parse_args([])
        self.assertEqual(args.repo, "otra/cola")
        self.assertEqual(args.nproc_per_node, 3)
        for valor in ("0", "-2", "abc", "1.5"):
            with self.subTest(valor=valor), patch.dict(os.environ, {"RUNNER_NPROC_PER_NODE": valor}):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    er.construir_parser()

    def test_parser_valores_por_defecto(self):
        with patch.dict(os.environ, {}, clear=True):
            args = er.construir_parser().parse_args([])
        self.assertEqual(args.repo, er.REPO_POR_DEFECTO)
        self.assertEqual(args.nproc_per_node, 1)
        self.assertEqual(args.espera_reclamo, 2.0)
        self.assertEqual(args.lease_minutos, 60.0)
        self.assertEqual(args.latido_segundos, 300.0)


if __name__ == "__main__":
    unittest.main()
