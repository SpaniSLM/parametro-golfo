import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leaderboard"))
import piloto


def propuesta(n, autores, bpb):
    return dict(pr=n, autores=autores, referencia=False, ponderado=bpb,
                pesos=dict(repo="autor/modelo", revision=str(n) * 40))


def nota(n, bpb):
    return dict(source="autor/modelo/" + str(n) * 40, status="done", score=bpb)


class Piloto(unittest.TestCase):
    def setUp(self):
        self.filas = piloto.candidaturas({
            "a": propuesta(1, ["Ada", "Lin"], 1.0),
            "b": propuesta(2, ["@ADA"], .9),
            "c": propuesta(3, ["Kai"], .8),
            "d": dict(propuesta(4, ["Dan"], .7), tokens=2000000000),
            "base": dict(referencia=True),
        })

    def test_solo_mejor_por_persona_con_ambas_notas(self):
        tabla, pendientes = piloto.clasificar(self.filas, {1: nota(1, 1.1), 2: nota(2, 1.3)})
        self.assertEqual([x[2] for x in tabla], ["ada", "lin"])
        self.assertAlmostEqual(tabla[0][0], 1.06)
        self.assertEqual(pendientes, [(3, "Próximo corte")])
        md, discord = piloto.vistas(self.filas, {1: nota(1, 1.1)})
        self.assertIn("| 1 | lin |", md)
        self.assertIn("1,0600", discord)
        self.assertNotIn("kai", discord)

    def test_no_reutiliza_resultados_al_cambiar_revision(self):
        tabla, pendientes = piloto.clasificar(self.filas, {
            1: nota(2, 1), 2: nota(2, float("nan")), 3: dict(nota(3, 0), status="architecture")})
        self.assertEqual(tabla, [])
        self.assertEqual(len(pendientes), 3)
        self.assertIn((3, "En revisión"), pendientes)

    def test_no_publica_la_nota_hasta_el_corte(self):
        pendiente = dict(nota(1, .9), status="pending", score=None)
        tabla, pendientes = piloto.clasificar(self.filas, {1: pendiente})
        self.assertEqual(tabla, [])
        self.assertIn((1, "Evaluado, pendiente de publicación"), pendientes)

    def test_fallo_del_piloto_no_bloquea_la_tabla(self):
        with patch("piloto.urlopen", side_effect=TimeoutError) as abrir:
            self.assertIsNone(piloto.consultar())
            self.assertEqual(abrir.call_args.args[0].get_header("User-agent"), "Minigolfo/1.0")
        self.assertEqual(piloto.vistas(self.filas, None)[1], "")
