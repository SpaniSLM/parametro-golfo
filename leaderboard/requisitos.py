"""Reglas de admisión compartidas por CLI, PR y clasificación."""
import datetime
import hashlib
import json
import os
import time
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor

from comun import CORTES, PENDIENTE, SEMANA, datos_ampliados
from pesos import validar_pesos
from vinculos import BASE_PR, base_de_pr


def validar_codigo(url):
    m = re.fullmatch(r"https://github\.com/([a-zA-Z0-9-]+/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*)/"
                     r"(?:commit|tree|blob)/([a-f0-9]{40})(?:/[^\s]*)?", url)
    if not m:
        raise ValueError("En codigo enlaza el commit de GitHub con su SHA completo de 40 caracteres")
    req = Request(f"https://api.github.com/repos/{m[1]}/commits/{m[2]}",
                  headers={"Accept": "application/vnd.github.sha", "User-Agent": "Minigolfo/1.0"})
    if os.environ.get("GH_TOKEN"):
        req.add_unredirected_header("Authorization", "Bearer " + os.environ["GH_TOKEN"])
    try:
        with urlopen(req, timeout=15) as respuesta:
            if respuesta.read(100).strip() != m[2].encode():
                raise ValueError("El commit de codigo no coincide")
    except (URLError, TimeoutError) as error:
        if isinstance(error, HTTPError) and error.code in (404, 422):
            raise ValueError("No se encontró el commit de codigo en GitHub") from error
        raise RuntimeError("No se pudo consultar GitHub. Reintenta la comprobación.") from error


def validar(d, semana, pr=None):
    if not SEMANA.fullmatch(semana) or d.get("semana") != semana:
        raise ValueError("La semana de envio.json debe coincidir con la carpeta AAAA-Snn")
    datetime.date.fromisocalendar(int(semana[:4]), int(semana[-2:]), 1)
    if len({a.strip().lstrip("@").lower() for a in d["autores"]}) != len(d["autores"]):
        raise ValueError("No repitas autores")
    if not all(c.strip() for c in d["cambios"]) or PENDIENTE in str(d["hiperparametros"]):
        raise ValueError("Completa cambios e hiperparametros")
    p = d["parametros"]
    if p["activos"] <= 0 or p["totales"] <= 0:
        raise ValueError("Los parámetros totales y activos deben ser positivos")
    if int(d["semilla"]) != d["semilla"] or int(d["tokens"]) != d["tokens"]:
        raise ValueError("Usa números enteros en semilla y tokens")
    if datos_ampliados(d):
        raise ValueError("Se superan las 500.000 filas distintas. Declara las filas repetidas reales")
    base = d.get("base")
    if not isinstance(base, str) or not (base == "baseline" or BASE_PR.fullmatch(base)
                                         or re.fullmatch(r"\d{4}-S\d{2}/[a-z0-9][a-z0-9-]{1,40}", base)):
        raise ValueError("Indica baseline, #N o SEMANA/nombre en base")
    if pr:
        declarada = base_de_pr(pr["body"])
        if (declarada or base) == f"#{pr['number']}":
            raise ValueError("Una PR no puede ser su propia base")
        carpeta = f"leaderboard/envios/{semana}/{d['nombre']}"
        obligatorios = {f"{carpeta}/envio.json", *(f"{carpeta}/bpb/{c}.json" for c in CORTES)}
        if (not pr.get("solo_altas", True) or not obligatorios.issubset(pr["rutas"])
                or any(not r.startswith(carpeta + "/") for r in pr["rutas"])):
            raise ValueError("La PR debe añadir solo su carpeta con envio.json y los cinco bpb/ck_NNN.json")
    cache = os.getenv("MINIGOLFO_CACHE")
    if cache:
        identidad = json.dumps([d["codigo"], d["pesos"]["repo"], d["pesos"]["revision"]])
        marca = Path(cache) / hashlib.sha256(identidad.encode()).hexdigest()
        if marca.exists() and time.time() - marca.stat().st_mtime < 6 * 3600:
            return
    validar_codigo(d["codigo"])
    validar_pesos(d["pesos"])
    if cache:
        marca.parent.mkdir(parents=True, exist_ok=True)
        marca.touch()


def revisar_envios(envios, prs):
    def revisar(d):
        try:
            validar(d, d["semana"], prs.get(d["pr"]))
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError) as error:
            d["incidencia"] = str(error)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(revisar, (d for d in envios.values() if not d["referencia"] and "pesos" in d)))
