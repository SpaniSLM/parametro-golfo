"""Relaciona ejecuciones y bases sin depender del orden de las PR."""
import re
from collections import defaultdict

# Las PR #267 y #268 describen explícitamente la red de #212, cuando solo se
# admitían bases fusionadas. Se conserva la comparación solo para ese commit.
BASES_ANTERIORES = {(268, "c3fd58b42604005d4b19198d71dbe009dbf0238c"): "#212"}

BASE_PR = re.compile(r"#[1-9][0-9]{0,8}")


def base_de_pr(texto):
    campo = re.search(r"(?im)^[- *]*base[* ]*:[ *`]*(#[1-9][0-9]{0,8})\b", texto)
    return campo[1] if campo else None


def numeros(d):
    return [d["pr"]] + ([d["pr_codigo"]] if "pr_codigo" in d else [])


def relacionar(envios, prs):
    """Solo agrupa la misma evaluación de la misma persona con evidencia de procedencia."""
    por_commit = defaultdict(list)
    anteriores = {}
    for clave, d in envios.items():
        if "resultado" in d:
            por_commit[prs[d["pr"]]["headRefOid"]].append(clave)

    for d in list(envios.values()):
        if d["referencia"] or "codigo" not in d:
            continue
        commit = re.search(r"/(?:tree|commit|blob)/([0-9a-f]{40})(?:/|$)", d["codigo"])
        if not commit:
            continue
        anteriores[d["pr"]] = BASES_ANTERIORES.get((d["pr"], commit[1]))
        for clave in por_commit.get(commit[1], []):
            codigo = envios.get(clave)
            if not codigo or codigo["bpb"] != d["bpb"]:
                continue
            autor = prs[codigo["pr"]]["author"]
            if not autor or autor != prs.get(d["pr"], {}).get("author"):
                continue
            d["pr_codigo"] = codigo["pr"]
            d["autores"] = list({a.strip().lstrip("@").lower(): a.strip().lstrip("@")
                                 for a in d["autores"] + codigo["autores"]}.values())
            del envios[clave]
            break

    por_pr = {n: d for d in envios.values() if not d["referencia"] for n in numeros(d)}
    for d in envios.values():
        if d["referencia"]:
            continue
        declarada = base_de_pr(prs.get(d["pr"], {}).get("body", ""))
        if not declarada and "pr_codigo" in d:
            declarada = base_de_pr(prs[d["pr_codigo"]]["body"])
        base = declarada or d.get("base")
        if base == "baseline" and anteriores.get(d["pr"]):
            base = anteriores[d["pr"]]
        if base and BASE_PR.fullmatch(base):
            origen = por_pr.get(int(base[1:]))
            d["base"] = origen["clave"] if origen and origen is not d else base
    return envios
