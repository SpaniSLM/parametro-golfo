"""Comprueba el envío sobre datos públicos sin ejecutar la rama de la PR."""
import json
import os
import re
from pathlib import Path

from requisitos import validar
from vinculos import BASE_PR, base_de_pr
from propuestas import REPO, experimento, formal, paginas


def revisar(pr):
    rutas = pr["rutas"]
    carpetas = {"/".join(r.split("/")[:4]) for r in rutas if r.startswith("leaderboard/envios/")}
    if carpetas:
        if len(carpetas) != 1 or any(not r.startswith("leaderboard/envios/") for r in rutas):
            return "Separa el código del envío. Cada PR de envío debe añadir solo una carpeta."
        carpeta = carpetas.pop()
        try:
            d = formal(pr, carpeta)
            validar(d, carpeta.split('/')[2], pr)
        except ValueError as error:
            return str(error)
        if base_de_pr(pr["body"]) or BASE_PR.fullmatch(d["base"]):
            return None
        if d.get("base") != "baseline" and d.get("base") not in [
                str(p.relative_to("leaderboard/envios")) for p in Path("leaderboard/envios").glob("*/*") if str(p) != carpeta]:
            return "Indica como base baseline, #N o la carpeta de un envío anterior."
        return None

    datos = experimento(pr)
    if datos:
        avisos = []
        if datos["faltan"]:
            archivos = ", ".join(f"results_{c}.json" for c in datos["faltan"])
            avisos.append(f"El BPB parcial se muestra sin puesto. Para completar la evaluación añade {archivos}.")
        if not re.search(r"(?im)^[- *]*autores[^\n]*:[ *]*@?[a-z0-9]", pr["body"]):
            avisos.append("Se usará el autor de la PR. Indica todos los participantes en una línea Autores: @usuario1, @usuario2.")
        return " ".join(avisos) or None
    elif re.search(r"(?i)\d+[.,]\d+\s*BPB|BPB\s*[:=]?\s*\d+[.,]\d+", pr["title"] + "\n" + pr["body"]) or any(
            re.search(r"(^|/)(results_)?ck_\d{3}\.json$", r) for r in rutas):
        return "Falta la evaluación final. Añade results_ck_100.json o enlaza la publicación de GitHub que lo contiene."


def datos_pr(evento):
    # La copia local es main. Consulta las rutas de la PR sin descargar su código.
    numero = evento["number"]
    archivos = paginas(f"repos/{REPO}/pulls/{numero}/files?per_page=100")
    ficheros = [f for pagina in archivos for f in pagina]
    if any(f["status"] in ("removed", "renamed") and
           f.get("previous_filename", f["filename"]).startswith("leaderboard/envios/") for f in ficheros):
        raise ValueError("No borres ni renombres envíos anteriores")
    rutas = [f["filename"] for f in ficheros if f["status"] != "removed"]
    return dict(rutas=rutas, solo_altas=all(f["status"] == "added" for f in ficheros), number=numero, author=evento["user"], title=evento["title"],
                body=evento["body"] or "", headRefOid=evento["head"]["sha"])


if __name__ == "__main__":
    evento = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["pull_request"]
    try:
        aviso = revisar(datos_pr(evento))
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        aviso = f"Revisa los JSON con el validador de la guía. {error}"
    if aviso:
        seguro = aviso.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::error title=Minigolfo::{seguro} Guía: https://github.com/cervanteslabs/parametro-golfo/blob/main/leaderboard/README.md")
        raise SystemExit(1)
