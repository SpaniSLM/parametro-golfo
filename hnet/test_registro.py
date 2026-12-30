"""Pruebas de registro.py con registros sintéticos. No necesitan torch ni GPU."""
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from registro import analizar, correlacion, leer, picos


def sintetico(n=600, pico=None, salto=None, acoplado=0.0, semilla=0):
    azar = random.Random(semilla)
    filas = []
    for paso in range(1, n+1):
        ruido = azar.gauss(0, 1)
        rate = .5 + .01*azar.gauss(0, 1) + acoplado*.01*ruido
        nll = 4 - math.log(paso)/5 + .02*ruido
        if paso == pico:
            rate += .3
        if paso == salto:
            nll += 1
        filas.append({"step": paso, "nll": nll, "rate": rate})
    return filas


class Pruebas(unittest.TestCase):
    def test_sin_picos(self):
        r = analizar(sintetico())
        self.assertEqual(r["picos_rate"], [])
        self.assertEqual(r["saltos_nll"], [])
        self.assertLess(abs(r["correlacion_cambios"]), .15)

    def test_detecta_pico_y_salto(self):
        r = analizar(sintetico(pico=300, salto=400))
        self.assertEqual([s["paso"] for s in r["picos_rate"]], [300])
        self.assertEqual([s["paso"] for s in r["saltos_nll"]], [400])

    def test_salto_solo_mira_el_pasado(self):
        serie = [1.0]*120
        serie[60] = 5.0
        self.assertEqual([s["paso"] for s in picos(serie, previa=True, w=10)], [61])

    def test_correlacion_acoplada(self):
        self.assertGreater(analizar(sintetico(acoplado=3.0))["correlacion_cambios"], .5)
        self.assertAlmostEqual(correlacion([1, 2, 3], [2, 4, 6]), 1.0)

    def test_cortes(self):
        r = analizar(sintetico(n=3906))
        self.assertEqual([c["paso"] for c in r["cortes"].values()], [391, 976, 1953, 2930, 3906])

    def test_rechaza_pasos_saltados(self):
        filas = sintetico(n=10)
        del filas[4]
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d)/"log.jsonl"
            ruta.write_text("\n".join(json.dumps(f) for f in filas))
            with self.assertRaises(ValueError):
                leer(ruta)


if __name__ == "__main__":
    unittest.main()
