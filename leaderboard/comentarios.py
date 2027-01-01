"""Publica una única ficha por PR desde el workflow de main, después de la tabla."""
import json
import subprocess
import sys
import time
from pathlib import Path

from historico import REPO, URL

MARCA = "<!-- minigolfo:clasificacion -->"
GUIA = f"[Guía de envío]({URL}/blob/main/leaderboard/README.md)"


def existentes(fichas):
    pendientes = set(fichas)
    pagina = 1
    while pendientes:
        ruta = f"repos/{REPO}/issues/comments?per_page=100&sort=created&direction=desc&page={pagina}"
        lote = json.loads(subprocess.check_output(["gh", "api", ruta]))
        for c in lote:
            if c["user"]["login"] == "github-actions[bot]" and (c["body"] or "").startswith(MARCA):
                numero = int(c["issue_url"].rsplit("/", 1)[1])
                if numero in pendientes:
                    pendientes.remove(numero)
                    yield numero, c
        if len(lote) < 100:
            break
        pagina += 1


def cambios(fichas, anteriores):
    for numero, texto in fichas.items():
        previo = anteriores.get(numero)
        if not texto:
            if not previo:
                continue
            texto = f"### ⛳ Minigolfo\n\nEsta PR ya no aporta una marca válida a la clasificación. {GUIA}"
        cuerpo = f"{MARCA}\n{texto}"
        if not previo:
            yield "POST", f"issues/{numero}/comments", cuerpo
        elif previo["body"] != cuerpo:
            yield "PATCH", f"issues/comments/{previo['id']}", cuerpo


def publicar(fichas):
    anteriores = dict(existentes(fichas))
    for i, (metodo, ruta, cuerpo) in enumerate(cambios(fichas, anteriores)):
        if i:
            time.sleep(1.5)
        subprocess.run(["gh", "api", "--silent", "--method", metodo, f"repos/{REPO}/{ruta}",
                        "--input", "-"], input=json.dumps({"body": cuerpo}), text=True, check=True)
        print(f"{metodo} {ruta}", flush=True)


if __name__ == "__main__":
    datos = json.loads(Path(sys.argv[1]).read_text())
    publicar({int(n): texto for n, texto in datos.items()})
