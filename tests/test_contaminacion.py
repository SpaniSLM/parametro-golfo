"""Pruebas de la reconstrucción de documentos del cruce de contaminación."""
from pathlib import Path
import sys
import unittest

import numpy as np
from tokenizers import Tokenizer

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "evals/contaminacion"))
from descontaminar import EOS, documentos, ngramas, palabras


def bloques_de(flujo, largo):
    """Corta un flujo como build.py: bloques de `largo` tokens que comparten el último."""
    paso = largo - 1
    return [np.array(flujo[i:i + largo], np.uint16) for i in range(0, len(flujo) - largo + 1, paso)]


class Documentos(unittest.TestCase):
    def test_rehace_documentos_de_dos_flujos_intercalados(self):
        docs_a = [[5, 6, 7, 8, 9, 10, 11], [12, 13], [14, 15, 16, 17, 18]]
        docs_b = [[20, 21, 22], [23, 24, 25, 26, 27, 28, 29, 30]]
        flujo_a = [t for d in docs_a for t in d + [EOS]]
        flujo_b = [t for d in docs_b for t in d + [EOS]]
        a, b = bloques_de(flujo_a, 5), bloques_de(flujo_b, 5)
        orden = [(0, x) for x in a[:2]] + [(1, x) for x in b[:1]] + [(0, x) for x in a[2:]] + [(1, x) for x in b[1:]]
        flujos = [f for f, _ in orden]
        lotes = [(0, [x for _, x in orden[:3]]), (3, [x for _, x in orden[3:]])]
        rehechos = [d.tolist() for d in documentos(lotes, flujos)]
        cubiertos_a = flujo_a[:4 * (len(a) - 1) + 5]
        cubiertos_b = flujo_b[:4 * (len(b) - 1) + 5]
        esperados = [d for flujo in (cubiertos_a, cubiertos_b) for d in _partir(flujo)]
        self.assertCountEqual(rehechos, esperados)

    def test_falla_si_un_bloque_no_continua_su_flujo(self):
        bloques = [np.array([5, 6, 7], np.uint16), np.array([8, 9, 10], np.uint16)]
        with self.assertRaises(ValueError):
            list(documentos([(0, bloques)], [0, 0]))

    def test_frase_al_final_de_un_documento_y_entre_bloques(self):
        tok = Tokenizer.from_file(str(RAIZ / "tokenizer/spanislm-16k-baseline/tokenizer.json"))
        frase = "el consejo aprobó ayer por la tarde el nuevo reglamento de uso de las bibliotecas"
        ids = tok.encode(frase, add_special_tokens=False).ids + [EOS] + tok.encode("otro", add_special_tokens=False).ids + [EOS]
        relleno = tok.encode("texto previo sin relación", add_special_tokens=False).ids + [EOS]
        flujo = relleno + ids + relleno * 3
        largo = len(relleno) + 6  # la frase queda partida entre dos bloques
        bloques = bloques_de(flujo, largo)
        self.assertGreater(len(bloques), 1)
        textos = tok.decode_batch([d.tolist() for d in documentos([(0, bloques)], [0] * len(bloques))])
        buscados = ngramas(palabras(frase))
        hallados = set().union(*(ngramas(palabras(t)) for t in textos))
        self.assertEqual(buscados & hallados, buscados)


def _partir(flujo):
    docs, actual = [], []
    for t in flujo:
        if t == EOS:
            if actual:
                docs.append(actual)
            actual = []
        else:
            actual.append(t)
    if actual:
        docs.append(actual)
    return docs


if __name__ == "__main__":
    unittest.main()
