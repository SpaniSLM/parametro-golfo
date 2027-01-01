#!/usr/bin/env python3
"""Compara los JSON de bpb_por_posicion.py de varios modelos frente a una referencia.

python evals/bpb_heldout/tools/comparar_posicion.py \
    Baseline=resultados/baseline_pos.json "DPCNet 5:1"=resultados/dpcnet_pos.json > tablas.md

Cada argumento es NOMBRE=JSON. El primero es la referencia: las columnas Δ son
modelo − referencia (negativo = mejor que la referencia). Escribe en la salida estándar
tablas Markdown con el BPB por lengua, el total y el ponderado oficial (PESOS de
contexto_core), y el BPB por decil de posición dentro de la ventana y por longitud de
documento, en tres vistas: agregado (bits/bytes de las cuatro lenguas), ponderado y
por lengua. Solo biblioteca estándar.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contexto_core import LANGS, PESOS  # noqa: E402

LONGITUDES = ["<=1000", "1001-2000", "2001-4000", ">4000"]


def cargar(args):
    modelos = []
    for a in args:
        nombre, sep, ruta = a.rpartition("=")  # el nombre puede contener "=" (p. ej. "W=0")
        if not sep or not nombre:
            raise SystemExit(f"Argumento sin la forma NOMBRE=JSON: {a}")
        modelos.append((nombre, json.loads(Path(ruta).read_text(encoding="utf-8"))))
    if len(modelos) < 2:
        raise SystemExit(__doc__)
    return modelos


def por_grupo(tabla):
    """{'es/pos0-99': {...}} -> {'pos0-99': {'es': {...}}}"""
    d = defaultdict(dict)
    for k, v in tabla.items():
        lengua, grupo = k.split("/", 1)
        d[grupo][lengua] = v
    return d


def agregado(por_lengua):
    nbytes = sum(v["bytes"] for v in por_lengua.values())
    return sum(v["bits"] for v in por_lengua.values()) / nbytes if nbytes else None


def ponderado(por_lengua):
    if set(por_lengua) != set(LANGS):
        return None
    return sum(PESOS[l] * por_lengua[l]["bpb"] for l in LANGS)


def f(x):
    return "—" if x is None else f"{x:.4f}".replace(".", ",")


def fd(ref, x):
    return "—" if ref is None or x is None else f"{x - ref:+.4f}".replace(".", ",")


def fp(ref, x):
    return "—" if ref is None or x is None else f"{100 * (x - ref) / ref:+.2f} %".replace(".", ",")


def orden_posicion(grupos):
    return sorted(grupos, key=lambda s: int(s[3:].split("-")[0]))


def orden_longitud(grupos):
    return [g for g in LONGITUDES if g in grupos]


def tablas(modelos):
    nombres = [n for n, _ in modelos]
    ref, otros = nombres[0], nombres[1:]
    cab = (" | ".join(nombres) + " | " + " | ".join(f"Δ {n}" for n in otros)
           + " | " + " | ".join(f"Δ% {n}" for n in otros) + " |")
    sep = "|---" + "|---:" * (len(nombres) + 2 * len(otros)) + "|"
    out = []

    def fila(etiqueta, valores, negrita=False):
        r = valores[0]
        celdas = [f(v) for v in valores] + [fd(r, v) for v in valores[1:]] + [fp(r, v) for v in valores[1:]]
        if negrita:
            celdas = [f"**{c}**" for c in celdas]
            etiqueta = f"**{etiqueta}**"
        return f"| {etiqueta} | " + " | ".join(celdas) + " |"

    out += [f"## BPB total y por lengua\n\nΔ = modelo − {ref} (negativo = mejor).\n",
            "| | " + cab, sep]
    for l in LANGS:
        out.append(fila(l, [m["por_lengua"][l]["bpb"] for _, m in modelos]))
    out.append(fila("total (bits/bytes)", [m["total"]["bpb"] for _, m in modelos]))
    out.append(fila("ponderado", [ponderado(m["por_lengua"]) for _, m in modelos], negrita=True))

    secciones = (("Por decil de posición dentro de la ventana", "por_posicion_ventana", orden_posicion, "posición"),
                 ("Por longitud de documento (tokens)", "por_longitud_doc", orden_longitud, "longitud"))
    for titulo, clave, orden, etiqueta in secciones:
        datos = [por_grupo(m[clave]) for _, m in modelos]
        grupos = orden(datos[0])
        out.append(f"\n## {titulo}")
        for subtitulo, fn in (("Agregado (bits/bytes de las cuatro lenguas)", agregado), ("Ponderado", ponderado)):
            out += [f"\n### {subtitulo}\n", f"| {etiqueta} | " + cab, sep]
            for g in grupos:
                out.append(fila(g, [fn(d[g]) if g in d else None for d in datos]))
        cols = []
        for l in LANGS:
            cols += [f"{l} {ref}"] + [f"{l} Δ {n}" for n in otros]
        out += [f"\n### Por lengua (Δ frente a {ref})\n",
                f"| {etiqueta} | " + " | ".join(cols) + " |",
                "|---|" + "---:|" * len(cols)]
        for g in grupos:
            celdas = []
            for l in LANGS:
                r = datos[0].get(g, {}).get(l, {}).get("bpb")
                celdas.append(f(r))
                celdas += [fd(r, d.get(g, {}).get(l, {}).get("bpb")) for d in datos[1:]]
            out.append(f"| {g} | " + " | ".join(celdas) + " |")
    return "\n".join(out) + "\n"


def main(argv=None):
    sys.stdout.write(tablas(cargar(sys.argv[1:] if argv is None else argv)))


if __name__ == "__main__":
    main()
