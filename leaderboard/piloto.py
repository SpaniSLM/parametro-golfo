"""Tabla independiente del piloto 40/60, sin acceso al examen."""
import json
import math
from urllib.request import Request, urlopen

from comun import clasificable
from historico import URL

API = "https://minigolfo-pool.cervanteslabs-discord.workers.dev/scores"


def candidaturas(envios):
    filas = []
    for d in envios.values():
        if not clasificable(d):
            continue
        pesos = d.get("pesos", {})
        autores = sorted({a.strip().removeprefix("@").lower() for a in d["autores"]})
        filas.append(dict(pr=d["pr"], authors=autores, public=d["ponderado"],
                          repo=pesos.get("repo"), rev=pesos.get("revision")))
    return sorted(filas, key=lambda x: x["pr"])


def consultar():
    try:
        with urlopen(Request(API, headers={"User-Agent": "Minigolfo/1.0"}), timeout=10) as r:
            datos = json.loads(r.read(2_000_000))
        return datos["combined"], {x["pr"]: x for x in datos["results"]}
    except (OSError, ValueError, KeyError, TypeError):
        print("No se pudo consultar la clasificación.")
        return None


def clasificar(filas, resultados):
    mejores = {}
    pendientes = []
    for fila in filas:
        pr = fila["pr"]
        dato = resultados.get(pr, {})
        if not fila["repo"]:
            pendientes.append((pr, "Faltan pesos"))
            continue
        if dato.get("source") != f"{fila['repo']}/{fila['rev']}":
            pendientes.append((pr, "Próximo corte"))
            continue
        oculto = dato.get("score")
        if (dato.get("status") != "done" or type(oculto) not in (int, float)
                or not math.isfinite(oculto) or not 0 < oculto <= 100):
            estado = {"queued": "En cola", "running": "Evaluando",
                      "pending": "Evaluado, pendiente de publicación"}.get(dato.get("status"), "En revisión")
            pendientes.append((pr, estado))
            continue
        publico = fila["public"]
        nota = (2 * publico + 3 * oculto) / 5
        for autor in fila["authors"]:
            marca = (nota, pr, autor, publico, oculto)
            if autor not in mejores or marca < mejores[autor]:
                mejores[autor] = marca
    return sorted(mejores.values()), pendientes


def mostrar(numero):
    return f"{numero:.4f}".replace(".", ",")


def puestos(tabla):
    anterior = None
    for i, fila in enumerate(tabla, 1):
        if fila[0] != anterior:
            puesto = i
        anterior = fila[0]
        yield puesto, *fila


def vistas(filas, resultados, combinada=False):
    titulo = "Clasificación histórica" if combinada else "Piloto 40/60"
    if resultados is None:
        return f"## {titulo}\n\nResultados temporalmente no disponibles.", ""
    tabla, pendientes = clasificar(filas, resultados)
    md = [f"## {titulo}", "", "40 % del BPB público y 60 % del reservado. Menos es mejor. "
          "Solo se comparan propuestas con ambas notas. [Reglas del piloto](README.md#piloto-4060).", ""]
    discord = [f"**{titulo}** | {len(tabla)} participantes"]
    if tabla:
        md.extend(["| # | Participante | PR | Público | Reservado | Total |", "|---:|---|---|---:|---:|---:|"])
    else:
        md.append("Todavía no hay propuestas con ambas notas.")
    for i, (puesto, nota, pr, autor, publico, oculto) in enumerate(puestos(tabla), 1):
        md.append(f"| {puesto} | {autor} | [#{pr}]({URL}/pull/{pr}) | {mostrar(publico)} | "
                  f"{mostrar(oculto)} | **{mostrar(nota)}** |")
        if i <= 5:
            discord.append(f"{puesto}. {autor} | {mostrar(nota)}")
    if pendientes:
        md.extend(["", "<details>", f"<summary>Pendientes ({len(pendientes)})</summary>", "",
                   "| PR | Estado |", "|---|---|"])
        md.extend(f"| [#{pr}]({URL}/pull/{pr}) | {estado} |" for pr, estado in reversed(pendientes))
        md.extend(["", "</details>"])
    discord.append(f"[Ver tabla y pendientes](<{URL}/blob/main/leaderboard/LEADERBOARD.md#piloto-4060>)")
    return "\n".join(md), "\n".join(discord)
