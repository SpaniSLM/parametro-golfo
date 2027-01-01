"""Verifica los artefactos publicados sin descargar pesos ni ejecutar código de PR."""
import json
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from comun import CORTES, VENTANA

# Git blob y SHA-256 del tokenizer.json oficial (Git normal y LFS).
TOKENIZADOR = "5194b5ccc83e1900438ee0e5a1ae706ed9298738"
TOKENIZADOR_LFS = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
REPO = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*/[A-Za-z0-9_-][A-Za-z0-9_.-]*")
SHA = re.compile(r"[0-9a-f]{40}")


def consultar(url):
    for intento in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "Minigolfo/1.0"}), timeout=15) as respuesta:
                datos = respuesta.read(2_097_153)
            if len(datos) > 2_097_152:
                raise ValueError("JSON de Hugging Face mayor de 2 MiB")
            return json.loads(datos)
        except (URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code in (400, 401, 403, 404):
                raise ValueError("La revisión o el archivo de Hugging Face no es público o no existe") from error
            if intento == 2:
                # Una caída no debe convertir envíos válidos en parciales.
                raise RuntimeError("Hugging Face no responde. Reintenta la comprobación.") from error
            time.sleep(2 ** intento)


def validar_pesos(pesos):
    repo, revision = pesos["repo"], pesos["revision"]
    if not REPO.fullmatch(repo) or not SHA.fullmatch(revision):
        raise ValueError("Indica el repo de Hugging Face y su SHA completo")
    info = consultar(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true")
    if info.get("sha") != revision or info.get("private") or info.get("gated"):
        raise ValueError("Se necesita una revisión pública de Hugging Face sin restricciones")
    archivos = {f["rfilename"]: f for f in info["siblings"]}
    vistos = {}
    errores = []
    for corte in CORTES:
        prefijo = corte + "/"
        carpeta = {ruta[len(prefijo):]: f for ruta, f in archivos.items()
                   if ruta.startswith(prefijo) and "/" not in ruta[len(prefijo):]}

        def leer(nombre):
            blob = carpeta[nombre]["blobId"]
            if blob not in vistos:
                vistos[blob] = consultar(f"https://huggingface.co/{repo}/resolve/{revision}/{corte}/{nombre}")
            return vistos[blob]

        try:
            if "config.json" not in carpeta:
                raise ValueError("falta config.json directamente en la carpeta")
            tok = carpeta.get("tokenizer.json", {})
            if tok.get("blobId") != TOKENIZADOR and tok.get("lfs", {}).get("sha256") != TOKENIZADOR_LFS:
                raise ValueError("falta tokenizer.json o difiere del oficial")
            config = leer("config.json")
            if (config.get("max_position_embeddings") != VENTANA or config.get("vocab_size") != 16384
                    or config.get("eos_token_id") != 1 or config.get("bos_token_id") not in (0, None)):
                raise ValueError("config.json requiere ventana 1000, vocabulario 16384, EOS 1 y BOS 0 o nulo")
            mapa = config.get("auto_map") or {}
            if mapa:
                for clase in ("AutoConfig", "AutoModelForCausalLM"):
                    if clase == "AutoConfig" and clase not in mapa and config.get("model_type"):
                        continue
                    ref = mapa.get(clase, "")
                    if not re.fullmatch(r"[a-zA-Z_]\w*\.\w+", ref) or ref.split(".")[0] + ".py" not in carpeta:
                        raise ValueError(f"falta el módulo Python local de {clase}")
            elif not config.get("model_type"):
                raise ValueError("falta model_type")
            partes = {n for n, f in carpeta.items() if n.endswith(".safetensors") and f.get("size", 0) > 0}
            indices = [n for n in carpeta if re.fullmatch(r"[\w.-]*model\.safetensors\.index\.json", n)]
            if not partes or (not mapa and not {"model.safetensors", "model.safetensors.index.json"} & carpeta.keys()):
                raise ValueError("faltan pesos Safetensors o el índice de los fragmentos")
            for indice in indices:
                pref = indice.removesuffix("model.safetensors.index.json")
                tabla = leer(indice).get("weight_map")
                if not isinstance(tabla, dict) or not tabla or any(
                    not isinstance(n, str) or (n not in partes and pref + n not in partes) for n in tabla.values()
                ):
                    raise ValueError(f"{indice} no contiene un mapa válido o faltan fragmentos")
        except ValueError as error:
            errores.append(f"{corte}/: {error}")
        except (KeyError, AttributeError, TypeError, RecursionError):
            errores.append(f"{corte}/: metadatos o configuración inválidos")
    if errores:
        raise ValueError("Revisa los cinco directorios en la raíz de la revisión. " + ". ".join(errores))
