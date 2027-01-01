#!/usr/bin/env python3
"""Comprueba envíos y genera leaderboard/LEADERBOARD.md.

  python leaderboard/generar.py --comprobar leaderboard/envios/SEMANA/NOMBRE   # quien envía
  python leaderboard/generar.py                                               # quien mantiene

GitHub Actions publica ambas vistas a partir de main.
"""
import argparse
import json
import sys
from pathlib import Path

import piloto
from comentarios import GUIA
from comun import RAIZ, SEMANA, clasificable, comprobar, datos_ampliados
from requisitos import revisar_envios, validar
from historico import URL, aceptados, clasificacion
from imagen import discord
from propuestas import incorporar, propuestas
from vinculos import BASE_PR, numeros, relacionar

CABECERA = """# Leaderboard de minigolfo

Mejor marca histórica por persona. Cuenta el BPB ponderado del último checkpoint en el examen v1.2. Cuanto más bajo, mejor. La referencia queda fuera del ranking. [Cómo participar](README.md).

«Parcial» muestra el BPB sin puesto hasta que el envío supere las comprobaciones. «Completo» valida los cinco cortes y los datos declarados. Solo «Verificado» implica reproducción confirmada por el equipo.

«Δ base» compara el BPB con la base declarada. Un valor negativo indica mejora. La comparación con el baseline se muestra aparte. El baseline tiene una sola semilla y todavía no sabemos qué diferencia de BPB se debe al azar.

«Datos ampliados» indica que el envío usó más de 500.000 filas distintas. Sigue visible, pero queda fuera del ranking.
"""


def num(x, d=4, signo=False):
    return f"{x:{'+' if signo else ''}.{d}f}".replace(".", ",")


def celda(texto, largo=160):
    texto = " ".join(str(texto).split())
    if len(texto) > largo:
        texto = texto[: largo - 1] + "…"
    for c in "\\`*_[]<>|":
        texto = texto.replace(c, "\\" + c)
    return texto.replace("@", "@​")


def cumplen_reglas(envios):
    """Quita los envíos que el equipo ha apuntado en excluidos.json por incumplir las reglas."""
    excluidos = json.loads((RAIZ / "excluidos.json").read_text(encoding="utf-8"))
    return {k: d for k, d in envios.items() if str(d.get("pr")) not in excluidos}


def cargar():
    envios, fallos = {}, []
    carpetas = sorted((RAIZ / "envios").glob("*/*")) + sorted((RAIZ / "referencia").glob("*"))
    for carpeta in carpetas:
        if not carpeta.is_dir():
            continue
        referencia = carpeta.parent.name == "referencia"
        clave = carpeta.name if referencia else f"{carpeta.parent.name}/{carpeta.name}"
        try:
            d = comprobar(carpeta)
            if not referencia and (not SEMANA.match(carpeta.parent.name) or d.get("semana") != carpeta.parent.name):
                raise ValueError("`semana` debe coincidir con la carpeta")
            envios[clave] = {**d, "clave": clave, "referencia": referencia}
        except ValueError as error:
            fallos.append(f"{clave}: {error}")
    for d in envios.values():
        if not d["referencia"] and d.get("base") not in envios and not BASE_PR.fullmatch(d.get("base") or ""):
            fallos.append(f"{d['clave']}: la base `{d.get('base')}` no existe")
    return envios, fallos


def id_marca(d):
    # La identidad se conserva al fusionar, pero cambia si se actualiza la puntuación.
    return f"pr-{d['pr']}@{d['ponderado']}"


def estado(d, verificados):
    if d["referencia"]:
        return "—"
    if datos_ampliados(d):
        texto = "Datos ampliados"
    else:
        texto = "Completo" if clasificable(d) else "Parcial"
        if clasificable(d) and "pr" in d and any(id_marca({**d, "pr": n}) in verificados for n in numeros(d)):
            texto = "Verificado"
    if d.get("cortes", 5) < 5:
        texto += f" ({d['cortes']}/5 cortes)"
    return texto


def enlaces(d):
    enlace = f"[{d['nombre']}]({URL}/pull/{d['pr']})"
    if "pr_codigo" in d:
        enlace += f" ([código]({URL}/pull/{d['pr_codigo']}))"
    return enlace


def diferencia(d, envios):
    base = envios.get(d.get("base"))
    if d["referencia"]:
        return "—"
    if not base:
        return f"{d['base']} sin marca disponible" if BASE_PR.fullmatch(d.get("base", "")) else "—"
    delta = num(d["ponderado"] - base["ponderado"], signo=True)
    if base["referencia"]:
        return delta + " vs. baseline"
    autores = ", ".join(a.strip().lstrip("@") for a in base["autores"])
    return f"{delta} vs. {enlaces(base)} ({autores})"


def tabla(filas, envios, verificados, combinada=False):
    lineas = ["| # | Envío | Estado | BPB | ES | CA | GL | EU | Δ base | Qué aporta | Parámetros | FLOPs | Pesos |",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    if combinada:
        lineas = ["| Envío | Estado | BPB público | ES | CA | GL | EU | Δ base | Qué aporta | Parámetros | FLOPs | Pesos |",
                  "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    puesto = 0
    orden = (lambda d: -d.get("pr", 0)) if combinada else (lambda d: (not clasificable(d), d["ponderado"], d["clave"]))
    for d in sorted(filas, key=orden):
        if clasificable(d):
            puesto += 1
        posicion = puesto if clasificable(d) else "—"
        inicio = "| " if combinada else f"| {posicion} | "
        delta = diferencia(d, envios)
        ruta = f"referencia/{d['nombre']}" if d["referencia"] else f"envios/{d['clave']}"
        nombre = f"[{d['nombre']}]({ruta}/envio.json)" + (" (referencia)" if d["referencia"] else "")
        if not d["referencia"] and "pr" in d:
            nombre = enlaces(d)
        nombre += f" | {estado(d, verificados)}"
        if "resultado" in d:
            puntuaciones = " | ".join(num(d["bpb"][l]) for l in ("es", "ca", "gl", "eu"))
            lineas.append(f"{inicio}{nombre} | **{num(d['ponderado'])}** | {puntuaciones} | "
                          f"{delta} | [Evaluación final]({d['resultado']}) | — | — | — |")
            continue
        if "release" in d:
            pesos = f"[Release]({d['release']})"
        else:
            pesos = f"[HF](https://huggingface.co/{d['pesos']['repo']}/tree/{d['pesos']['revision']})"
        lineas.append(
            f"{inicio}{nombre} | **{num(d['ponderado'])}** | " + " | ".join(num(d["bpb"][l]) for l in ("es", "ca", "gl", "eu"))
            + f" | {delta} | {celda(d['aporta'])} | {num(d['parametros']['totales'] / 1e6, 1)} M"
            + f" | {num(d['flops'] / 1e17, 3)}e17 | {pesos} |")
    return "\n".join(lineas)


def generar(envios, verificados, seccion=None):
    referencias = [d for d in envios.values() if d["referencia"]]
    ranking = clasificacion(envios)
    partes = [CABECERA, "## Clasificación histórica", ""]
    if seccion:
        partes = ["# Leaderboard de minigolfo", "<!-- ranking-40-60 -->", "", seccion]
    elif ranking:
        partes += ["| # | Participante | Envío | BPB | Mejora frente al baseline | Estado |", "|---:|---|---|---:|---:|---|"]
        for puesto, autor, d in ranking:
            mejora = 100 * (1 - d["ponderado"] / envios["baseline"]["ponderado"])
            enlace = enlaces(d) if "pr" in d else d["nombre"]
            partes.append(f"| {puesto} | [{autor}](https://github.com/{autor}) | {enlace} | "
                          f"**{num(d['ponderado'])}** | {num(mejora, 2, True)} % | {estado(d, verificados)} |")
    else:
        partes += ["Todavía no hay marcas válidas."]
    enviados = [d for d in envios.values() if not d["referencia"]]
    if enviados:
        partes += ["", "## Todos los envíos", "", tabla(enviados, envios, verificados, bool(seccion))]
    partes += [""]
    partes += ["## Referencia", "", tabla(referencias, envios, verificados, bool(seccion)), ""]
    return "\n".join(partes)


def comentarios(envios, prs, verificados, combinada=None):
    if combinada is not None:
        marcas, espera = combinada
        pendientes = dict(espera)
        posiciones = {a: puesto for puesto, _, _, a, _, _ in piloto.puestos(marcas)}
    ranking = clasificacion(envios)
    mejores = {autor.lower(): puesto for puesto, autor, d in ranking}
    por_pr = {n: d for d in envios.values() if not d["referencia"] for n in numeros(d)}
    excluidos = json.loads((RAIZ / "excluidos.json").read_text(encoding="utf-8"))
    fichas = {}
    for n, pr in sorted(prs.items(), reverse=True):
        if pr["state"] != "OPEN":
            continue
        d = por_pr.get(n)
        if pr["isDraft"] or not d:
            fichas[n] = None
            if pr["isDraft"]:
                continue
            if str(n) in excluidos:
                fichas[n] = "### ⛳ Minigolfo\n\nFuera de clasificación. " + excluidos[str(n)]
            elif any(r.startswith("leaderboard/envios/") or r.endswith("results_ck_100.json")
                     for r in pr["rutas"]):
                fichas[n] = ("### ⛳ Minigolfo\n\nNo se pudo validar la marca. Revisa los avisos de "
                             f"**Comprobar datos de Minigolfo**. {GUIA}")
            continue
        bpb = d["ponderado"]
        mejora = 100 * (1 - bpb / envios["baseline"]["ponderado"])
        lineas = [f"### ⛳ Minigolfo | {estado(d, verificados)}",
                  f"**{num(bpb)} BPB** | {num(mejora, 2, True)} % frente al baseline"]
        if datos_ampliados(d):
            lineas.append("Fuera de clasificación por superar las 500.000 filas distintas.")
        elif not clasificable(d):
            lineas.append("Sin puesto. " + celda(d.get("incidencia", "Falta el envío formal con sus pesos."), 450))
        elif combinada is not None:
            lineas[1] = f"BPB público **{num(bpb)}**"
            if d["pr"] in pendientes:
                lineas.append("Sin puesto. " + pendientes[d["pr"]] + ".")
            else:
                personas = dict.fromkeys(a.strip().lstrip("@").lower() for a in d["autores"])
                lineas.append("Mejor puesto personal 40/60 | " + ", ".join(
                    f"{a} ({posiciones[a]}.º)" for a in personas))
        else:
            personas = list(dict.fromkeys(a.strip().lstrip("@").lower() for a in d["autores"]))
            puestos = ", ".join(f"{a} ({mejores[a]}.º)" for a in personas)
            distancia = bpb - ranking[0][2]["ponderado"]
            lineas.append(f"Mejor puesto personal entre {len(ranking)} participantes: {puestos}. "
                          + (f"Esta marca está a {num(distancia, 6)} BPB del líder." if distancia else "Marca líder."))
        if d.get("base") and d["base"] != "baseline":
            lineas.append("Δ BPB: " + diferencia(d, envios))
        if clasificable(d):
            lineas.append(f"5/5 checkpoints | {num(d['flops'] / 1e17, 3)} × 10¹⁷ FLOPs declarados | "
                          "Versión declarada del dataset correcta")
        elif "resultado" in d:
            faltan = ", ".join(d["faltan"])
            lineas.append(f"{d['cortes']}/5 checkpoints. " + (f"Faltan {faltan}. " if faltan else "")
                          + f"Para comprobar datos, cómputo y pesos, publica el envío completo en otra PR. {GUIA}")
        if "pr_codigo" in d:
            lineas.append(f"[Envío]({URL}/pull/{d['pr']}) | [Código]({URL}/pull/{d['pr_codigo']})")
        if not estado(d, verificados).startswith("Verificado"):
            lineas.append("Reproducción pendiente.")
        lineas.append(f"[Clasificación y experimentos]({URL}/blob/main/leaderboard/LEADERBOARD.md)")
        fichas[n] = "\n\n".join(lineas)
    return fichas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comprobar", type=Path, help="solo comprueba la carpeta de un envío")
    ap.add_argument("--discord", type=Path, help="escribe también el mensaje de Discord en JSON y PNG")
    ap.add_argument("--comentarios", type=Path, help="prepara los comentarios de las PR abiertas")
    args = ap.parse_args()
    if args.comprobar:
        try:
            carpeta = args.comprobar.resolve()
            d = comprobar(carpeta)
            validar(d, carpeta.parent.name)
        except (ValueError, RuntimeError) as error:
            sys.exit(f"El envío no es válido. {error}")
        print(f"Envío válido. BPB ponderado {num(d['ponderado'])}")
        return
    envios, fallos = cargar()
    if fallos:
        sys.exit("No se genera la tabla.\n" + "\n".join(fallos))
    prs = {pr["number"]: pr for pr in propuestas()}
    envios = cumplen_reglas(incorporar(aceptados(envios), prs.values()))
    revisar_envios(envios, prs)
    envios = relacionar(envios, prs)
    for d in envios.values():
        if not d["referencia"]:
            print(id_marca(d))
    filas = piloto.candidaturas(envios)
    (RAIZ / "pool.json").write_text(json.dumps(filas, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    activa, resultados = piloto.consultar() or (False, None)
    anterior = RAIZ / "LEADERBOARD.md"
    if not activa and anterior.exists() and "<!-- ranking-40-60 -->" in anterior.read_text(encoding="utf-8"):
        sys.exit("Se conserva la última tabla ponderada hasta recuperar la conexión con la pool.")
    combinada = piloto.clasificar(filas, resultados) if activa else None
    seccion, resumen = piloto.vistas(filas, resultados, activa)
    if args.discord:
        mensaje = discord(envios, args.discord.with_suffix(".png"), combinada)
        if resumen and not activa:
            mensaje["content"] = resumen + "\n\n**Examen público** | " + mensaje["content"]
        args.discord.write_text(json.dumps(mensaje, ensure_ascii=False), encoding="utf-8")
    verificados = set(json.loads((RAIZ / "verificados.json").read_text(encoding="utf-8")))
    if args.comentarios:
        args.comentarios.write_text(json.dumps(comentarios(envios, prs, verificados, combinada)), encoding="utf-8")
    texto = generar(envios, verificados, seccion if activa else None)
    if not activa:
        texto += "\n" + seccion
    (RAIZ / "LEADERBOARD.md").write_text(texto + "\n", encoding="utf-8")
    print(f"Escrito leaderboard/LEADERBOARD.md con {len(envios)} entradas.")


if __name__ == "__main__":
    main()
