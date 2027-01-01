"""Lee exclusivamente datos públicos de PR de Minigolfo, sin ejecutar sus ramas."""
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from comun import CORTES, NOMBRE, PESOS, SEMANA, comprobar, puntuar
from historico import REPO
from vinculos import BASE_PR, base_de_pr

CONSULTA = """
query($endCursor: String) {
  repository(owner:"cervanteslabs", name:"parametro-golfo") {
    pullRequests(states:[OPEN,MERGED], first:40, after:$endCursor) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number state isDraft body headRefOid author { login }
        files(first:100) { nodes { path changeType } pageInfo { hasNextPage } }
      }
    }
  }
}
"""
USUARIO = re.compile(r"@?[A-Za-z0-9][A-Za-z0-9-]{0,38}")
RELEASE = re.compile(
    r"https://github\.com/([A-Za-z0-9-]+/[A-Za-z0-9_.-]+)/releases/"
    r"(?:download|tag)/([A-Za-z0-9_-][A-Za-z0-9_.-]{0,100})(?=[/\s)>]|$)"
)


def paginas(*args):
    salida = subprocess.check_output(["gh", "api", "--paginate", "--slurp", *args])
    return json.loads(salida)


def propuestas():
    for pagina in paginas("graphql", "-f", "query=" + CONSULTA):
        for pr in pagina["data"]["repository"]["pullRequests"]["nodes"]:
            archivos = pr["files"]
            if archivos["pageInfo"]["hasNextPage"]:
                ruta = f"repos/{REPO}/pulls/{pr['number']}/files?per_page=100"
                ficheros = [f for pag in paginas(ruta) for f in pag]
                pr["solo_altas"] = all(f["status"] == "added" for f in ficheros)
                pr["rutas"] = [f["filename"] for f in ficheros if f["status"] != "removed"]
            else:
                pr["solo_altas"] = all(f["changeType"] == "ADDED" for f in archivos["nodes"])
                pr["rutas"] = [f["path"] for f in archivos["nodes"] if f["changeType"] != "DELETED"]
            yield pr


def descargar(url, token=None):
    # Las URL se construyen aquí, nunca se toma una URL arbitraria. El token solo se usa con la API.
    peticion = Request(url)
    if token:
        # La cabecera no se reenvía si la respuesta redirige.
        peticion.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with urlopen(peticion, timeout=15) as respuesta:
            datos = respuesta.read(2_000_001)
    except HTTPError as error:
        if error.code == 404:
            return None
        raise
    if len(datos) > 2_000_000:
        raise ValueError("JSON demasiado grande")
    return json.loads(datos)


def publicaciones(repo):
    # Sin token la API admite 60 consultas por hora, compartidas por IP, y en Actions no bastan.
    url = f"https://api.github.com/repos/{repo}/releases?per_page=100"
    return descargar(url, os.environ.get("GH_TOKEN")) or []


def crudo(pr, ruta):
    return f"https://raw.githubusercontent.com/{REPO}/{pr['headRefOid']}/{quote(ruta)}"


def formal(pr, carpeta):
    _, _, semana, nombre = carpeta.split("/")
    if not SEMANA.fullmatch(semana) or not NOMBRE.fullmatch(nombre):
        raise ValueError("ruta inválida")
    with tempfile.TemporaryDirectory() as tmp:
        destino = Path(tmp) / nombre
        (destino / "bpb").mkdir(parents=True)
        faltan = []
        for archivo in ["envio.json", *(f"bpb/{c}.json" for c in CORTES)]:
            datos = descargar(crudo(pr, f"{carpeta}/{archivo}"))
            if datos is None:
                faltan.append(archivo)
                continue
            (destino / archivo).write_text(json.dumps(datos), encoding="utf-8")
        if faltan:
            raise ValueError("Genera con leaderboard/preparar_envio.py los archivos que faltan: " + ", ".join(faltan))
        envio = comprobar(destino)
    if envio.get("semana") != semana or not isinstance(envio.get("base"), str):
        raise ValueError("semana o base incorrecta")
    return envio


def autores(pr):
    campo = re.search(r"(?im)^[- *]*autores(?: \(usuarios de GitHub\))?[*: ]+([^\n]+)", pr["body"])
    if campo:
        nombres = [a.strip() for a in campo[1].split(",")]
        if all(USUARIO.fullmatch(a) for a in nombres):
            return nombres
    login = (pr["author"] or {}).get("login", "")
    if not USUARIO.fullmatch(login):
        raise ValueError("falta autor")
    return [login]


def fuentes(pr):
    # La primera publicación corresponde a la ejecución principal, no a las réplicas.
    login = (pr["author"] or {}).get("login", "")
    enlaces = [(repo, tag) for repo, tag in RELEASE.findall(pr["body"])
               if repo.split("/")[0].lower() == login.lower() or repo == REPO]
    if not enlaces and USUARIO.fullmatch(login) and any(
            re.search(r"(^|/)resumen[^/]*\.json$", r) for r in pr["rutas"]):
        # Una publicación puede terminar de subirse después de abrir la PR.
        repo = f"{login}/parametro-golfo"
        enlaces = [(repo, r["tag_name"]) for r in publicaciones(repo) if r["target_commitish"] == pr["headRefOid"]
                   and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,100}", r["tag_name"])]
    for repo, tag in list(dict.fromkeys(enlaces))[:3]:
        if repo.split("/")[1] in (".", ".."):
            continue
        raiz = f"https://github.com/{repo}/releases/download/{tag}"
        nombre = re.sub(r"(?:-minigolfo)?-s\d+$", "", tag)[:41]
        yield nombre, {c: f"{raiz}/results_{c}.json" for c in CORTES}
    for ruta in pr["rutas"]:
        if re.fullmatch(r"(?:[\w-]+/)*(?:results_)?ck_100\.json", ruta) and not ruta.startswith("leaderboard/"):
            yield f"PR {pr['number']}", {c: crudo(pr, ruta.replace("ck_100.json", c + ".json")) for c in CORTES}


def experimento(pr):
    for nombre, urls in fuentes(pr):
        final = descargar(urls["ck_100"])
        if final is None:
            continue
        bpb = puntuar(final)
        faltan = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for corte, datos in zip(CORTES[:-1], pool.map(descargar, [urls[c] for c in CORTES[:-1]])):
                if datos is None:
                    faltan.append(corte)
                else:
                    puntuar(datos)
        return dict(nombre=nombre, autores=autores(pr), bpb=bpb, cortes=len(CORTES) - len(faltan), faltan=faltan,
                    ponderado=sum(PESOS[l] * bpb[l] for l in PESOS), resultado=urls["ck_100"])


def incorporar(envios, prs):
    publicados = {d.get("pr") for d in envios.values()}
    for pr in prs:
        numero = pr["number"]
        if pr["isDraft"] or pr["state"] not in ("OPEN", "MERGED") or numero in publicados:
            continue
        carpetas = {"/".join(r.split("/")[:4]) for r in pr["rutas"]
                    if r.startswith("leaderboard/envios/") and len(r.split("/")) >= 5}
        try:
            if carpetas:
                if len(carpetas) != 1:
                    raise ValueError("se espera una carpeta por envío")
                d = formal(pr, carpetas.pop())
                if d["base"] not in envios and not BASE_PR.fullmatch(d["base"]) and not base_de_pr(pr["body"]):
                    raise ValueError("base desconocida")
            else:
                d = experimento(pr)
                if not d:
                    continue
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
            print(f"PR #{numero}: datos incompletos o inválidos, se omite")
            continue
        clave = f"pr-{numero}"
        envios[clave] = dict(d, clave=clave, referencia=False, pr=numero)
    return envios
