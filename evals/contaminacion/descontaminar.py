# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pyarrow", "huggingface_hub", "tokenizers==0.22.2"]
# ///
"""Busca 13-gramas del texto de prueba dentro de corpus de entrenamiento en Hugging Face.

Lee por rangos los parquet (sin guardarlos en disco) y marca qué 13-gramas del texto de prueba
aparecen en el corpus. Escribe, por documento, la fracción de sus 13-gramas encontrada.

Uso: uv run descontaminar.py [--n=N] PRUEBA.jsonl INFORME.json PRESUPUESTO_GB ORIGEN [ORIGEN ...]
  ORIGEN = repo:ruta_dentro_del_repo[:col1+col2] para corpus de texto (un parquet o una carpeta de
           parquets; columnas de texto a leer, por defecto text), o
           repo@revisión:carpeta:tokens:tokenizer.json para los bloques de parametro-golfo-train: se
           leen enteros y en orden, y se reconstruyen los documentos antes de decodificarlos.
  PRESUPUESTO_GB = GB comprimidos de esas columnas que se leen de cada corpus de texto; 0 = todo
  --n = longitud de los n-gramas, 13 por defecto (las frases de COPA son más cortas)
"""
import hashlib
import json
import random
import re
import sys
import threading
import unicodedata
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer

N = 13
PALABRA = re.compile(r"\w+")
EOS = 1


def palabras(texto):
    return PALABRA.findall(unicodedata.normalize("NFKC", texto).lower())


def ngramas(ws):
    return {" ".join(ws[i:i + N]) for i in range(len(ws) - N + 1)}


def textos(valor):
    # Las columnas pueden ser anidadas, como los mensajes de un chat.
    if isinstance(valor, str):
        return [valor]
    if isinstance(valor, (list, tuple)):
        return [t for v in valor for t in textos(v)]
    if isinstance(valor, dict):
        return [t for v in valor.values() for t in textos(v)]
    return []


_NG = set()
_BI = set()
_TOK = None


def _init(n, ng, bi, tokenizador=None):
    global N, _NG, _BI, _TOK
    N, _NG, _BI = n, ng, bi
    _TOK = Tokenizer.from_file(tokenizador) if tokenizador else None


def _hallar(texto, hallados):
    ws = palabras(texto)
    for i in range(len(ws) - N + 1):
        # Filtro barato por las dos primeras palabras antes de montar el 13-grama.
        if (ws[i], ws[i + 1]) in _BI:
            g = " ".join(ws[i:i + N])
            if g in _NG:
                hallados.add(g)


def _buscar(tarea):
    ruta, rgs, columnas = tarea
    fs = HfFileSystem()
    hallados = set()
    filas = 0
    with fs.open(ruta, "rb", block_size=4 * 2**20) as f:
        pf = pq.ParquetFile(f)
        for lote in pf.iter_batches(batch_size=2000, row_groups=rgs, columns=columnas):
            filas += lote.num_rows
            valores = [lote.column(c).to_pylist() for c in columnas]
            for fila in zip(*valores):
                _hallar("\n".join(textos(fila)), hallados)
    return hallados, filas


def _buscar_docs(docs):
    hallados = set()
    for texto in _TOK.decode_batch([d.tolist() for d in docs]):
        _hallar(texto, hallados)
    return hallados


def flujos_de_bloques(n_bloques):
    """Flujo (lengua, fuente, nivel) de cada bloque, como block_plan() de build.py.

    https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/blob/afaac338583a34e7437504a26f2bfb12f7424285/build.py
    Cada flujo es un texto continuo con documentos terminados en <eos>, y sus bloques salen en orden.
    """
    slots = [s for s, c in zip(["es", "ca", "gl", "eu", "R", "X0", "X1", "X2"], [60, 9, 9, 9, 10, 1, 1, 1]) for _ in range(c)]
    nivel = {"R": ("es", "R"), "X0": ("ca", "X"), "X1": ("gl", "X"), "X2": ("eu", "X")}
    indice, vistos, ids = {}, {}, np.empty(n_bloques, np.int16)
    i = 0
    for g in range(n_bloques // 100):
        semilla = int.from_bytes(hashlib.blake2b("\x1f".join(map(str, ("group", 101, g))).encode(), digest_size=8).digest(), "big")
        for k in np.random.default_rng(semilla).permutation(100):
            contenido, tier = nivel.get(slots[k], (slots[k], "shared"))
            j = vistos.get((contenido, tier), 0)
            vistos[contenido, tier] = j + 1
            wiki = int((j + 1) * 0.2 + 1e-9) > int(j * 0.2 + 1e-9)
            ids[i] = indice.setdefault((contenido, wiki, tier), len(indice))
            i += 1
    return ids


def documentos(lotes, flujos):
    """Rehace los documentos de los bloques. Bloques consecutivos de un flujo comparten un token.

    lotes: (índice del primer bloque, array de bloques) en orden. Devuelve arrays de tokens sin <eos>;
    los documentos cortados al final de un flujo se devuelven tal cual.
    """
    pendiente = {}
    for inicio, bloques in lotes:
        for b, bloque in enumerate(bloques):
            f = flujos[inicio + b]
            if f in pendiente:
                ultimo, resto = pendiente[f]
                if bloque[0] != ultimo:
                    raise ValueError(f"el bloque {inicio + b} no continúa su flujo: el orden no es el de build.py")
                seq = np.concatenate([resto, bloque[1:]])
            else:
                seq = bloque
            cortes = np.flatnonzero(seq == EOS)
            ini = 0
            for c in cortes:
                if c > ini:
                    yield seq[ini:c]
                ini = c + 1
            pendiente[f] = (bloque[-1], seq[ini:])
    for _, resto in pendiente.values():
        if len(resto):
            yield resto


def tareas(origen, presupuesto, rng):
    repo, ruta, *resto = origen.split(":")
    columnas = resto[0].split("+") if resto else ["text"]
    fs = HfFileSystem()
    base = f"datasets/{repo}/{ruta}"
    ficheros = [base] if base.endswith(".parquet") else sorted(fs.glob(base.rstrip("/") + "/*.parquet"))
    if not ficheros:
        raise SystemExit(f"{origen}: no hay parquets")
    n_ficheros = len(ficheros)
    if presupuesto and n_ficheros > 12:
        # Los índices de los 146 parquet de FineWeb-2 es no caben en RAM a la vez (unos 14 MB cada uno);
        # con una muestra el total se estima con la media por fichero.
        ficheros = rng.sample(ficheros, 12)
    grupos = []
    for fi in ficheros:
        with fs.open(fi, "rb") as f:
            meta = pq.ParquetFile(f).metadata
        idx = [i for i in range(meta.num_columns)
               if meta.row_group(0).column(i).path_in_schema.split(".")[0] in columnas]
        for rg in range(meta.num_row_groups):
            grupos.append((fi, rg, sum(meta.row_group(rg).column(i).total_compressed_size for i in idx)))
    rng.shuffle(grupos)
    total = sum(t for _, _, t in grupos) * n_ficheros / len(ficheros)
    elegidos, leido = {}, 0
    for fi, rg, tam in grupos:
        if presupuesto and leido + tam > presupuesto:
            continue
        elegidos.setdefault(fi, []).append(rg)
        leido += tam
    # Trozos de 10 row groups del mismo fichero: una apertura por trozo.
    lotes = [(fi, sorted(rgs)[i:i + 10], columnas) for fi, rgs in elegidos.items() for i in range(0, len(rgs), 10)]
    return lotes, leido, total


def cruzar_texto(origen, presupuesto, rng, todos, bigramas):
    lista, leido, total = tareas(origen, presupuesto, rng)
    hallados, filas = set(), 0
    with Pool(4, initializer=_init, initargs=(N, todos, bigramas)) as pool:
        for h, n in pool.imap_unordered(_buscar, lista):
            hallados |= h
            filas += n
    return hallados, {"origen": origen, "lotes": len(lista), "gb_comprimidos_leidos": round(leido / 1e9, 2),
                      "gb_comprimidos_total": round(total / 1e9, 2), "fraccion_leida": round(leido / total, 3),
                      "documentos_leidos": filas}


def cruzar_bloques(origen, todos, bigramas):
    repo, ruta, columna, tokenizador = origen.split(":")
    fs = HfFileSystem()
    ficheros = sorted(fs.glob(f"datasets/{repo}/{ruta.rstrip('/')}/*.parquet"))
    if not ficheros:
        raise SystemExit(f"{origen}: no hay parquets")
    metas = []
    for fi in ficheros:
        with fs.open(fi, "rb") as f:
            metas.append(pq.ParquetFile(f).metadata)
    n_bloques = sum(m.num_rows for m in metas)
    flujos = flujos_de_bloques(n_bloques)

    def lotes():
        inicio = 0
        for fi in ficheros:
            with fs.open(fi, "rb", block_size=4 * 2**20) as f:
                for lote in pq.ParquetFile(f).iter_batches(batch_size=10_000, columns=[columna]):
                    col = lote.column(0)
                    bloques = col.values.to_numpy().reshape(len(col), -1)
                    yield inicio, bloques
                    inicio += len(col)

    # El semáforo limita los trozos en vuelo: sin él, el pool leería el corpus entero a memoria.
    en_vuelo = threading.BoundedSemaphore(32)
    n_docs = 0

    def trozos():
        nonlocal n_docs
        trozo = []
        for doc in documentos(lotes(), flujos):
            trozo.append(doc)
            n_docs += 1
            if len(trozo) == 2000:
                en_vuelo.acquire()
                yield trozo
                trozo = []
        en_vuelo.acquire()
        yield trozo

    hallados = set()
    with Pool(4, initializer=_init, initargs=(N, todos, bigramas, tokenizador)) as pool:
        for h in pool.imap_unordered(_buscar_docs, trozos()):
            en_vuelo.release()
            hallados |= h
    gb = sum(m.row_group(r).column(0).total_compressed_size for m in metas for r in range(m.num_row_groups)) / 1e9
    return hallados, {"origen": origen, "bloques": n_bloques, "gb_comprimidos_leidos": round(gb, 2),
                      "fraccion_leida": 1.0, "documentos_leidos": n_docs}


def main():
    global N
    args = sys.argv[1:]
    if args and args[0].startswith("--n="):
        N = int(args.pop(0)[4:])
    if len(args) < 4:
        raise SystemExit(__doc__)
    prueba, informe, presupuesto_gb, *origenes = args
    presupuesto = int(float(presupuesto_gb) * 1e9)
    docs = [json.loads(l) for l in open(prueba, encoding="utf-8")]
    por_doc = [ngramas(palabras(d["text"])) for d in docs]
    todos = set().union(*por_doc)
    bigramas = {tuple(g.split(" ", 2)[:2]) for g in todos}
    print(f"{len(docs)} documentos, {len(todos)} {N}-gramas distintos", file=sys.stderr)

    rng = random.Random("spanislm-descontaminar")
    hallados, cobertura = set(), []
    for origen in origenes:
        if origen.count(":") == 3:
            h, cob = cruzar_bloques(origen, todos, bigramas)
        else:
            h, cob = cruzar_texto(origen, presupuesto, rng, todos, bigramas)
        if not cob["documentos_leidos"]:
            raise SystemExit(f"{origen}: no se ha leído ningún documento")
        hallados |= h
        cobertura.append(cob)
        print(f"{origen}: {cob['documentos_leidos']} documentos, "
              f"{len(hallados)} {N}-gramas encontrados hasta ahora", file=sys.stderr)

    resultado = []
    for d, ng in zip(docs, por_doc):
        comun = ng & hallados
        resultado.append({"title": d["title"], "n13": len(ng), "n13_encontrados": len(comun),
                          "fraccion": round(len(comun) / len(ng), 4) if ng else 0.0,
                          "ejemplo": sorted(comun)[:3]})
    json.dump({"cobertura": cobertura, "documentos": resultado}, open(informe, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
