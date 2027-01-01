#!/usr/bin/env python3
"""Runner de experimentos en cola sobre issues de GitHub.

Cada ejecución reclama como mucho un experimento de la cola (el issue abierto más antiguo
con la etiqueta ``experimento:pendiente``), lo ejecuta en la GPU local con
``torchrun baseline/train.py`` y deja el resultado en el propio issue.

Convención de etiquetas:
  experimento:pendiente  → en cola, listo para ejecutarse
  experimento:ejecutando → reclamado por un runner
  experimento:completado → terminado correctamente
  experimento:fallido    → terminado con error

El body del issue debe incluir un bloque YAML con los parámetros de ``baseline/train.py``:

  ```yaml
  variante: mi-variante   # obligatorio: letras ASCII, cifras, punto, _ y -
  etapa: minigolfo        # obligatorio: minigolfo | golfo
  semilla: 42             # obligatorio: entero >= 0
  pasos: null             # opcional: entero positivo; ausente o null = entrenamiento completo
  microbatch: 16          # opcional: entero positivo; bájalo si falta VRAM
  salida: null            # opcional: ruta relativa dentro de resultados/; null = la de por defecto
  ```

Seguridad y concurrencia:
- Solo se ejecuta ``baseline/train.py`` del checkout en el que vive este script; no se ejecuta
  código de PRs ni de ramas ajenas. Los parámetros se validan con lista blanca y nunca se
  construye un comando de shell.
- La carpeta de salida queda siempre dentro de ``resultados/`` (ya ignorada por Git).
- La reclamación es atómica entre máquinas: cada runner publica un comentario oculto de
  candidatura, espera unos segundos y gana el de menor ID de GitHub. Los demás borran el suyo.
- ``flock`` sobre ``resultados/.runner.lock`` impide que dos invocaciones locales (por ejemplo
  dos ejecuciones solapadas del cron) usen la misma GPU a la vez.
- Mientras entrena se actualiza un comentario de estado (latido). Si un runner muere, otro
  puede devolver a la cola las issues con la etiqueta ``experimento:ejecutando`` cuyo último
  latido supere ``--lease-minutos``.

Requisitos: ``gh`` autenticado con permiso para comentar y editar issues y etiquetas del repo,
``PyYAML`` (``python -m pip install pyyaml``) y ``torchrun`` para entrenar de verdad. El runner
busca ``torchrun`` primero junto al intérprete que lo ejecuta (``.venv/bin/torchrun``) y, si no
está ahí, en el PATH; así el ejemplo de cron funciona con ``.venv/bin/python`` sin activar el
entorno virtual. Cada voluntario lo ejecuta desde su propio clon con la GPU. El repo de la cola por defecto es
el upstream; quien no tenga permisos de escritura allí puede usar su fork con
``--repo usuario/parametro-golfo`` (las issues de su fork actúan como cola).

Antes de usarlo por primera vez, crea las etiquetas en el repo de la cola:
  bash scripts/setup_labels.sh [usuario/parametro-golfo]

Uso manual (desde la raíz del repositorio):
  python scripts/experiment_runner.py
  python scripts/experiment_runner.py --nproc-per-node 4
  python scripts/experiment_runner.py --repo usuario/parametro-golfo

Cron cada 30 minutos (el lock evita que se solapen dos entrenamientos y el cron.log queda en
resultados/, que Git ignora):
  */30 * * * * cd /ruta/parametro-golfo && mkdir -p resultados && .venv/bin/python scripts/experiment_runner.py --nproc-per-node 4 >> resultados/runner-cron.log 2>&1

El runner no evalúa ni publica pesos y no crea la PR de envío: tras entrenar, la evaluación y
el envío siguen el flujo normal (``evaluar_ejecucion.py`` y ``preparar_envio.py``).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, TextIO

try:
    import yaml
except ModuleNotFoundError as exc:  # pragma: no cover - depende del entorno
    raise SystemExit("Falta PyYAML; instálalo con `python -m pip install pyyaml`.") from exc

ROOT = Path(__file__).resolve().parent.parent
REPO_POR_DEFECTO = "cervanteslabs/parametro-golfo"

LABEL_PENDIENTE = "experimento:pendiente"
LABEL_EJECUTANDO = "experimento:ejecutando"
LABEL_COMPLETADO = "experimento:completado"
LABEL_FALLIDO = "experimento:fallido"

ETAPAS = ("minigolfo", "golfo")
CLAVES_PERMITIDAS = frozenset({"variante", "etapa", "semilla", "pasos", "salida", "microbatch"})
VARIANTE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
BLOQUE_YAML_RE = re.compile(
    r"(?P<valla>```|~~~)[ \t]*ya?ml[ \t]*\r?\n(?P<contenido>.*?)(?P=valla)",
    re.DOTALL | re.IGNORECASE,
)
MARCA_RECLAMO_RE = re.compile(r"<!-- experiment-runner:claim:([0-9a-f]{32}) -->")
MARCA_ESTADO_RE = re.compile(r"<!-- experiment-runner:status:([0-9a-f]{32}) -->")
MARGEN_RECLAMO_SEGUNDOS = 5.0
MAX_PASOS = 10_000_000
MAX_MICROBATCH = 4096


class RunnerError(RuntimeError):
    """Fallo de GitHub, del entorno de ejecución o del propio entrenamiento."""


class ParametrosInvalidos(ValueError):
    """El bloque YAML del issue no cumple el contrato de parámetros."""


# ---------------------------------------------------------------------------
# Utilidades de tiempo y de GitHub
# ---------------------------------------------------------------------------

def ahora_utc() -> datetime:
    return datetime.now(timezone.utc)


def _parse_fecha(valor: Any) -> datetime:
    if not isinstance(valor, str) or not valor:
        raise ValueError("fecha vacía")
    fecha = datetime.fromisoformat(valor.replace("Z", "+00:00"))
    if fecha.tzinfo is None:
        fecha = fecha.replace(tzinfo=timezone.utc)
    return fecha.astimezone(timezone.utc)


def gh(*args: str, check: bool = True, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    try:
        resultado = subprocess.run(["gh", *args], capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise RunnerError("No se encontró el comando `gh` en el PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise RunnerError(f"`gh {args[0]}` superó el tiempo límite de {timeout:.0f} s.") from exc
    if check and resultado.returncode != 0:
        detalle = (resultado.stderr or resultado.stdout or "").strip()
        ultima = detalle.splitlines()[-1] if detalle else "sin detalle"
        raise RunnerError(f"`gh {args[0]}` falló con código {resultado.returncode}: {ultima}")
    return resultado


def _json(texto: str, contexto: str) -> Any:
    try:
        return json.loads(texto)
    except json.JSONDecodeError as exc:
        raise RunnerError(f"Respuesta JSON inválida de {contexto}.") from exc


def issues_con_etiqueta(repo: str, etiqueta: str) -> list[dict[str, Any]]:
    """Issues abiertos con ``etiqueta``, del más antiguo al más nuevo."""
    resultado = gh(
        "issue", "list",
        "--repo", repo,
        "--label", etiqueta,
        "--state", "open",
        "--limit", "100",
        "--json", "number,title,body,createdAt,labels,updatedAt",
    )
    issues = _json(resultado.stdout or "[]", "gh issue list")
    if not isinstance(issues, list):
        raise RunnerError("`gh issue list` no devolvió una lista.")
    return sorted(issues, key=lambda issue: (issue.get("createdAt") or "", issue.get("number") or 0))


def get_queued_issues(repo: str) -> list[dict[str, Any]]:
    """Experimentos pendientes ordenados del más antiguo al más nuevo."""
    return issues_con_etiqueta(repo, LABEL_PENDIENTE)


def actualizar_etiquetas(repo: str, numero: int, *, quitar: str | None = None, poner: str | None = None) -> None:
    argumentos = ["issue", "edit", str(numero), "--repo", repo]
    if quitar:
        argumentos += ["--remove-label", quitar]
    if poner:
        argumentos += ["--add-label", poner]
    gh(*argumentos)


def estado_issue(repo: str, numero: int) -> dict[str, Any]:
    resultado = gh("issue", "view", str(numero), "--repo", repo, "--json", "state,labels")
    datos = _json(resultado.stdout or "{}", "gh issue view")
    if not isinstance(datos, dict):
        raise RunnerError("`gh issue view` no devolvió un objeto.")
    return datos


def etiquetas_de(issue: dict[str, Any]) -> set[str]:
    nombres: set[str] = set()
    for etiqueta in issue.get("labels") or []:
        if isinstance(etiqueta, dict) and isinstance(etiqueta.get("name"), str):
            nombres.add(etiqueta["name"])
        elif isinstance(etiqueta, str):
            nombres.add(etiqueta)
    return nombres


def sigue_pendiente(repo: str, numero: int) -> bool:
    issue = estado_issue(repo, numero)
    return issue.get("state") == "OPEN" and LABEL_PENDIENTE in etiquetas_de(issue)


def listar_comentarios(repo: str, numero: int) -> list[dict[str, Any]]:
    resultado = gh(
        "api", "--paginate", "--slurp",
        f"repos/{repo}/issues/{numero}/comments?per_page=100",
    )
    paginas = _json(resultado.stdout or "[[]]", "listar comentarios")
    if not isinstance(paginas, list):
        raise RunnerError("La API de comentarios no devolvió una lista de páginas.")
    return [comentario for pagina in paginas if isinstance(pagina, list) for comentario in pagina]


def crear_comentario(repo: str, numero: int, cuerpo: str) -> dict[str, Any]:
    resultado = gh(
        "api", "--method", "POST",
        f"repos/{repo}/issues/{numero}/comments",
        "-f", f"body={cuerpo}",
    )
    datos = _json(resultado.stdout, "crear comentario")
    if not isinstance(datos, dict) or not isinstance(datos.get("id"), int) or not isinstance(datos.get("created_at"), str):
        raise RunnerError("La API no devolvió id y created_at al crear el comentario.")
    return datos


def editar_comentario(repo: str, comentario_id: int, cuerpo: str) -> None:
    gh(
        "api", "--method", "PATCH",
        f"repos/{repo}/issues/comments/{comentario_id}",
        "-f", f"body={cuerpo}",
    )


def borrar_comentario(repo: str, comentario_id: int) -> None:
    gh("api", "--method", "DELETE", f"repos/{repo}/issues/comments/{comentario_id}")


def _borrar_si_se_puede(repo: str, comentario_id: int) -> None:
    try:
        borrar_comentario(repo, comentario_id)
    except RunnerError:
        pass


def cuerpo_estado(run_id: str, inicio: datetime, latido: datetime | None = None) -> str:
    # Conserva la marca de reclamación para que los candidatos posteriores sigan viendo el ID ganador.
    texto = (
        f"<!-- experiment-runner:claim:{run_id} -->\n"
        f"<!-- experiment-runner:status:{run_id} -->\n"
        f"🤖 **Runner iniciado** · run `{run_id[:8]}` · {inicio:%Y-%m-%d %H:%M:%S} UTC"
    )
    if latido is not None:
        texto += f" · último latido {latido:%H:%M:%S} UTC"
    return texto


# ---------------------------------------------------------------------------
# Parseo y validación de parámetros
# ---------------------------------------------------------------------------

def parse_params(body: str) -> dict[str, Any]:
    """Extrae el primer bloque YAML cercado con ``` o ~~~ del body del issue."""
    coincidencia = BLOQUE_YAML_RE.search(body or "")
    if not coincidencia:
        raise ParametrosInvalidos("El body no contiene un bloque ```yaml ... ``` (o ~~~yaml ... ~~~).")
    try:
        datos = yaml.safe_load(textwrap.dedent(coincidencia.group("contenido")))
    except yaml.YAMLError as exc:
        problema = getattr(exc, "problem", None) or str(exc).splitlines()[0]
        raise ParametrosInvalidos(f"YAML inválido: {problema}") from exc
    if not isinstance(datos, dict):
        raise ParametrosInvalidos("El bloque YAML debe ser un mapa de clave: valor.")
    return datos


def normalizar_salida(valor: Any) -> str:
    if not isinstance(valor, str) or not valor.strip():
        raise ParametrosInvalidos("`salida` debe ser una ruta relativa dentro de resultados/ o null.")
    if valor != valor.strip() or "\\" in valor or any(ord(c) < 32 or ord(c) == 127 for c in valor):
        raise ParametrosInvalidos("`salida` contiene caracteres no permitidos.")
    ruta = PurePosixPath(valor)
    if ruta.is_absolute() or ".." in ruta.parts or len(ruta.parts) < 2 or ruta.parts[0] != "resultados":
        raise ParametrosInvalidos(
            "`salida` debe ser una ruta relativa con al menos una subcarpeta dentro de resultados/ "
            "(por ejemplo resultados/mi-variante)."
        )
    return ruta.as_posix()


def _entero_positivo(nombre: str, valor: Any, maximo: int) -> int:
    if isinstance(valor, bool) or not isinstance(valor, int) or not 1 <= valor <= maximo:
        raise ParametrosInvalidos(f"`{nombre}` debe ser un entero entre 1 y {maximo}.")
    return valor


def validar_parametros(body: str) -> dict[str, Any]:
    """Valida el bloque YAML y devuelve los parámetros normalizados."""
    datos = parse_params(body)
    desconocidas = [clave for clave in datos if clave not in CLAVES_PERMITIDAS]
    if desconocidas:
        raise ParametrosInvalidos("Claves no permitidas: " + ", ".join(repr(c) for c in desconocidas) + ".")
    faltan = [clave for clave in ("variante", "etapa", "semilla") if clave not in datos]
    if faltan:
        raise ParametrosInvalidos("Faltan claves obligatorias: " + ", ".join(faltan) + ".")

    variante = datos["variante"]
    if not isinstance(variante, str) or not VARIANTE_RE.fullmatch(variante):
        raise ParametrosInvalidos(
            "`variante` debe ser un texto ASCII que empiece por letra o cifra y solo use letras, cifras, punto, _ y -."
        )
    etapa = datos["etapa"]
    if not isinstance(etapa, str) or etapa not in ETAPAS:
        raise ParametrosInvalidos("`etapa` debe ser minigolfo o golfo.")
    semilla = datos["semilla"]
    if isinstance(semilla, bool) or not isinstance(semilla, int) or not 0 <= semilla <= 2**32 - 1:
        raise ParametrosInvalidos("`semilla` debe ser un entero entre 0 y 4294967295.")

    pasos = datos.get("pasos")
    if pasos is not None:
        pasos = _entero_positivo("pasos", pasos, MAX_PASOS)
    microbatch = datos.get("microbatch")
    if microbatch is not None:
        microbatch = _entero_positivo("microbatch", microbatch, MAX_MICROBATCH)
    salida = datos.get("salida")
    if salida is not None:
        salida = normalizar_salida(salida)

    return {
        "variante": variante,
        "etapa": etapa,
        "semilla": semilla,
        "pasos": pasos,
        "microbatch": microbatch,
        "salida": salida,
    }


def ruta_salida(params: dict[str, Any], root: Path | None = None) -> Path:
    """Carpeta de salida absoluta; siempre queda contenida en ``root/resultados``."""
    root = Path(root).resolve() if root is not None else ROOT
    base = (root / "resultados").resolve()
    if params.get("salida"):
        relativa = Path(params["salida"])
    else:
        nombre = f"{params['variante']}-s{params['semilla']}"
        if params.get("pasos") is not None:
            nombre += f"-p{params['pasos']}"
        relativa = Path("resultados") / "baseline" / params["etapa"] / nombre
    destino = (root / relativa).resolve()
    if not destino.is_relative_to(base) or destino == base:
        raise ParametrosInvalidos("La carpeta de salida debe quedar dentro de resultados/.")
    return destino


def construir_comando(params: dict[str, Any], nproc_per_node: int = 1, root: Path | None = None) -> list[str]:
    if isinstance(nproc_per_node, bool) or not isinstance(nproc_per_node, int) or nproc_per_node < 1:
        raise ParametrosInvalidos("`nproc_per_node` debe ser un entero positivo.")
    root = Path(root).resolve() if root is not None else ROOT
    destino = ruta_salida(params, root)
    salida_relativa = destino.relative_to(root).as_posix()
    comando = [
        "torchrun",
        f"--nproc_per_node={nproc_per_node}",
        "baseline/train.py",
        "--etapa", params["etapa"],
        "--variante", params["variante"],
        "--semilla", str(params["semilla"]),
        "--salida", salida_relativa,
    ]
    if params.get("pasos") is not None:
        comando += ["--pasos", str(params["pasos"])]
    if params.get("microbatch") is not None:
        comando += ["--microbatch", str(params["microbatch"])]
    return comando


def resolver_torchrun() -> str:
    """Devuelve el ``torchrun`` del entorno del intérprete actual o, si no, el del PATH.

    Ejecutar ``.venv/bin/python`` (por ejemplo desde cron) no añade ``.venv/bin`` al PATH, así
    que se busca primero junto a ``sys.executable``. No se resuelven enlaces simbólicos: el
    Python de un virtualenv suele ser un symlink y resolverlo perdería el directorio del venv.
    """
    if sys.executable:
        vecino = shutil.which("torchrun", path=str(Path(os.path.abspath(sys.executable)).parent))
        if vecino:
            return vecino
    return "torchrun"


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------

def _ultimas_lineas(ruta: Path, max_lineas: int = 20, max_caracteres: int = 2000) -> str:
    try:
        texto = ruta.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    lineas = texto.strip().splitlines()[-max_lineas:]
    return "\n".join(lineas)[-max_caracteres:]


def _resumen_entrenamiento(destino: Path) -> dict[str, Any]:
    ruta = destino / "resumen.json"
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return datos if isinstance(datos, dict) else {}


def _numero(valor: Any) -> bool:
    return isinstance(valor, (int, float)) and not isinstance(valor, bool)


def _entero_es(valor: int) -> str:
    return f"{valor:,}".replace(",", ".")


def formatear_resumen(datos: dict[str, Any], salida_relativa: str, log_relativo: str) -> str:
    lineas = [f"- Salida: `{salida_relativa}`", f"- Log: `{log_relativo}`"]
    piezas: list[str] = []
    if _numero(datos.get("parametros")):
        piezas.append(f"{_entero_es(int(datos['parametros']))} parámetros")
    if _numero(datos.get("tokens")):
        piezas.append(f"{_entero_es(int(datos['tokens']))} tokens")
    if _numero(datos.get("flops_6nd")):
        piezas.append(f"{float(datos['flops_6nd']):.3e} FLOPs (6ND)")
    if _numero(datos.get("segundos")):
        piezas.append(f"{float(datos['segundos']):.0f} s")
    if _numero(datos.get("vram_max_gb")):
        piezas.append(f"{float(datos['vram_max_gb']):.2f} GiB de VRAM máx.")
    if piezas:
        lineas.append("- " + " · ".join(piezas))
    lineas.append("")
    lineas.append(
        "La evaluación y el envío al leaderboard siguen el flujo habitual "
        "(`evals/bpb_heldout/tools/evaluar_ejecucion.py` y `leaderboard/preparar_envio.py`)."
    )
    return "\n".join(lineas)


def run_experiment(
    issue: dict[str, Any],
    *,
    nproc_per_node: int = 1,
    root: Path | None = None,
    run_id: str | None = None,
) -> str:
    """Lanza el entrenamiento descrito en el issue y devuelve la cola de su resumen."""
    root = Path(root).resolve() if root is not None else ROOT
    run_id = run_id or uuid.uuid4().hex
    parametros = validar_parametros(issue.get("body") or "")
    destino = ruta_salida(parametros, root)
    comando = construir_comando(parametros, nproc_per_node=nproc_per_node, root=root)
    comando[0] = resolver_torchrun()
    salida_relativa = destino.relative_to(root).as_posix()
    log = root / "resultados" / "runner" / f"issue-{issue['number']}-{run_id[:8]}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log_relativo = log.relative_to(root).as_posix()
    titulo = " ".join(str(issue.get("title") or "").split())

    with log.open("a", encoding="utf-8") as salida:
        salida.write(f"# issue #{issue.get('number')} · {titulo}\n")
        salida.write(f"# run {run_id} · {ahora_utc():%Y-%m-%d %H:%M:%S} UTC\n")
        salida.write(f"$ {shlex.join(comando)}\n")
        salida.flush()
        try:
            proceso = subprocess.run(
                comando, cwd=root, stdout=salida, stderr=subprocess.STDOUT, check=False,
            )
        except FileNotFoundError as exc:
            raise RunnerError(
                "No se encontró `torchrun` ni junto al intérprete actual ni en el PATH; "
                "instala PyTorch en el entorno o activa el virtualenv."
            ) from exc
        except OSError as exc:
            raise RunnerError(f"No se pudo lanzar `torchrun`: {exc}") from exc

    if proceso.returncode != 0:
        cola = _ultimas_lineas(log)
        mensaje = f"`torchrun` terminó con código {proceso.returncode}. Log: `{log_relativo}`."
        if cola:
            mensaje += f"\n\n```text\n{cola}\n```"
        raise RunnerError(mensaje)
    return formatear_resumen(_resumen_entrenamiento(destino), salida_relativa, log_relativo)


# ---------------------------------------------------------------------------
# Cola: reclamación atómica, latido y recuperación
# ---------------------------------------------------------------------------

def reclamar_issue(
    repo: str,
    numero: int,
    run_id: str,
    *,
    espera: float = 2.0,
    dormir: Callable[[float], None] = time.sleep,
    inicio: datetime | None = None,
) -> int | None:
    """Reclama la issue o devuelve None si otro runner con candidatura anterior la ganó.

    Todos los candidatos publican un comentario oculto; tras la espera gana el que tiene el ID
    de comentario más bajo (GitHub los asigna en orden creciente). El comentario ganador se
    convierte en el de estado sin borrar su marca de reclamación, de modo que cualquier
    candidato posterior sigue viendo el ID ganador. Los comentarios de rondas anteriores se
    ignoran por su marca temporal. Antes de cambiar las etiquetas se vuelve a comprobar que la
    issue sigue abierta y pendiente, por si otro runner ya la terminó.
    """
    if not math.isfinite(espera) or espera < 0:
        raise ValueError("espera debe ser finita y >= 0")
    mio = crear_comentario(repo, numero, f"<!-- experiment-runner:claim:{run_id} -->")
    comentario_id = mio["id"]
    etiquetas_cambiadas = False
    convertido = False
    try:
        dormir(espera)
        comentarios = listar_comentarios(repo, numero)
        umbral = _parse_fecha(mio["created_at"]).timestamp() - (espera + MARGEN_RECLAMO_SEGUNDOS)
        candidatos: list[tuple[int, str]] = []
        for comentario in comentarios:
            marca = MARCA_RECLAMO_RE.search(comentario.get("body") or "")
            if not marca:
                continue
            try:
                instante = _parse_fecha(comentario["created_at"]).timestamp()
            except (KeyError, TypeError, ValueError):
                continue
            if instante >= umbral:
                candidatos.append((int(comentario["id"]), marca.group(1)))
        if not candidatos:
            raise RunnerError(f"No se encontró el comentario de reclamación de la issue #{numero}.")
        _, ganador = min(candidatos)
        if ganador != run_id:
            _borrar_si_se_puede(repo, comentario_id)
            return None
        if not sigue_pendiente(repo, numero):
            _borrar_si_se_puede(repo, comentario_id)
            return None
        actualizar_etiquetas(repo, numero, quitar=LABEL_PENDIENTE, poner=LABEL_EJECUTANDO)
        etiquetas_cambiadas = True
        editar_comentario(repo, comentario_id, cuerpo_estado(run_id, inicio or ahora_utc()))
        convertido = True
        return comentario_id
    except Exception:
        if etiquetas_cambiadas:
            try:
                actualizar_etiquetas(repo, numero, quitar=LABEL_EJECUTANDO, poner=LABEL_PENDIENTE)
            except RunnerError:
                pass
        if not convertido:
            _borrar_si_se_puede(repo, comentario_id)
        raise


class Latido(threading.Thread):
    """Actualiza periódicamente el comentario de estado para renovar el lease."""

    def __init__(
        self,
        repo: str,
        comentario_id: int,
        run_id: str,
        *,
        inicio: datetime | None = None,
        intervalo: float = 300.0,
    ) -> None:
        super().__init__(name=f"latido-{run_id[:8]}", daemon=True)
        if not math.isfinite(intervalo) or intervalo <= 0:
            raise ValueError("intervalo debe ser finito y > 0")
        self.repo = repo
        self.comentario_id = comentario_id
        self.run_id = run_id
        self.inicio = inicio or ahora_utc()
        self.intervalo = intervalo
        self._parar = threading.Event()

    def run(self) -> None:
        while not self._parar.wait(self.intervalo):
            try:
                editar_comentario(
                    self.repo, self.comentario_id,
                    cuerpo_estado(self.run_id, self.inicio, ahora_utc()),
                )
            except RunnerError:
                continue

    def detener(self) -> None:
        self._parar.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=5.0)


def recuperar_colgadas(repo: str, lease_segundos: float, *, ahora: datetime | None = None) -> list[int]:
    """Devuelve a la cola las issues en ejecución cuyo último latido supera el lease."""
    if not math.isfinite(lease_segundos) or lease_segundos <= 0:
        raise ValueError("lease_segundos debe ser finito y > 0")
    ahora = ahora or ahora_utc()
    liberadas: list[int] = []
    for issue in issues_con_etiqueta(repo, LABEL_EJECUTANDO):
        numero = issue["number"]
        instantes: list[datetime] = []
        for comentario in listar_comentarios(repo, numero):
            cuerpo = comentario.get("body") or ""
            # Una reclamación recién creada también cuenta como actividad: cubre el hueco
            # entre cambiar las etiquetas y convertir el comentario en estado.
            if not (MARCA_ESTADO_RE.search(cuerpo) or MARCA_RECLAMO_RE.search(cuerpo)):
                continue
            valor = comentario.get("updated_at") or comentario.get("created_at")
            try:
                instantes.append(_parse_fecha(valor))
            except (TypeError, ValueError):
                continue
        if instantes:
            ultimo = max(instantes)
        else:
            try:
                ultimo = _parse_fecha(issue.get("updatedAt") or issue.get("createdAt") or "")
            except (TypeError, ValueError):
                continue
        if (ahora - ultimo).total_seconds() <= lease_segundos:
            continue
        actualizar_etiquetas(repo, numero, quitar=LABEL_EJECUTANDO, poner=LABEL_PENDIENTE)
        crear_comentario(
            repo, numero,
            f"♻️ **Lease caducado** ({lease_segundos / 60:.0f} min sin latido). "
            f"La issue vuelve a `{LABEL_PENDIENTE}` para que otro runner la recoja.",
        )
        liberadas.append(numero)
    return liberadas


def finalizar_issue(repo: str, numero: int, exito: bool, cuerpo: str = "") -> None:
    """Cambia la etiqueta a completado o fallido y publica el resultado sin cerrar la issue."""
    etiqueta = LABEL_COMPLETADO if exito else LABEL_FALLIDO
    icono = "✅" if exito else "❌"
    estado = "completado" if exito else "fallido"
    texto = f"{icono} **Experimento {estado}** · {ahora_utc():%Y-%m-%d %H:%M:%S} UTC"
    if cuerpo.strip():
        texto += f"\n\n{cuerpo.strip()}"
    errores: list[str] = []
    try:
        actualizar_etiquetas(repo, numero, quitar=LABEL_EJECUTANDO, poner=etiqueta)
    except RunnerError as exc:
        errores.append(str(exc))
    try:
        crear_comentario(repo, numero, texto)
    except RunnerError as exc:
        errores.append(str(exc))
    if errores:
        raise RunnerError("; ".join(errores))


# ---------------------------------------------------------------------------
# Candado local por máquina
# ---------------------------------------------------------------------------

def bloquear_maquina(root: Path | None = None, run_id: str = "") -> TextIO | None:
    """Toma un lock exclusivo no bloqueante; devuelve None si otra instancia lo tiene."""
    try:
        import fcntl
    except ImportError as exc:  # pragma: no cover - el proyecto se ejecuta en Linux/macOS
        raise RunnerError("El lock local necesita fcntl (Linux o macOS).") from exc
    root = Path(root).resolve() if root is not None else ROOT
    carpeta = root / "resultados"
    try:
        carpeta.mkdir(parents=True, exist_ok=True)
        fichero = (carpeta / ".runner.lock").open("a+", encoding="utf-8")
    except OSError as exc:
        raise RunnerError(f"No se pudo abrir el lock local en {carpeta}: {exc}") from exc
    try:
        fcntl.flock(fichero.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fichero.close()
        return None
    except OSError as exc:
        fichero.close()
        raise RunnerError(f"No se pudo bloquear {carpeta / '.runner.lock'}: {exc}") from exc
    fichero.seek(0)
    fichero.truncate()
    fichero.write(f"pid={os.getpid()} run={run_id} inicio={ahora_utc().isoformat()}\n")
    fichero.flush()
    return fichero


def liberar_candado(fichero: TextIO | None) -> None:
    if fichero is None:
        return
    try:
        import fcntl
        fcntl.flock(fichero.fileno(), fcntl.LOCK_UN)
    finally:
        fichero.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _entero_ambiente(nombre: str, defecto: int) -> int:
    valor = os.environ.get(nombre)
    if valor is None or not valor.strip():
        return defecto
    try:
        numero = int(valor)
    except ValueError as exc:
        raise SystemExit(f"{nombre} debe ser un entero positivo.") from exc
    if numero < 1:
        raise SystemExit(f"{nombre} debe ser un entero positivo.")
    return numero


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ejecuta el experimento pendiente más antiguo de la cola de issues de GitHub.",
    )
    parser.add_argument(
        "--repo", default=os.environ.get("RUNNER_REPO") or REPO_POR_DEFECTO,
        help=f"repositorio de GitHub con la cola (por defecto {REPO_POR_DEFECTO})",
    )
    parser.add_argument(
        "--nproc-per-node", type=int, default=_entero_ambiente("RUNNER_NPROC_PER_NODE", 1),
        help="GPUs por entrenamiento; también se puede fijar con RUNNER_NPROC_PER_NODE (por defecto 1)",
    )
    parser.add_argument(
        "--espera-reclamo", type=float, default=2.0,
        help="segundos de espera antes de resolver una reclamación (por defecto 2)",
    )
    parser.add_argument(
        "--lease-minutos", type=float, default=60.0,
        help="minutos sin latido tras los que una issue en ejecución vuelve a la cola (por defecto 60)",
    )
    parser.add_argument(
        "--latido-segundos", type=float, default=300.0,
        help="segundos entre latidos mientras se entrena (por defecto 300)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = construir_parser()
    args = parser.parse_args(argv)
    if args.nproc_per_node < 1:
        parser.error("--nproc-per-node debe ser >= 1")
    if not math.isfinite(args.espera_reclamo) or args.espera_reclamo < 0:
        parser.error("--espera-reclamo debe ser finito y >= 0")
    if not math.isfinite(args.lease_minutos) or args.lease_minutos <= 0:
        parser.error("--lease-minutos debe ser finito y > 0")
    if not math.isfinite(args.latido_segundos) or args.latido_segundos <= 0:
        parser.error("--latido-segundos debe ser finito y > 0")

    root = Path(ROOT)
    run_id = uuid.uuid4().hex
    try:
        candado = bloquear_maquina(root, run_id)
    except RunnerError as exc:
        print(f"[runner] Error: {exc}", file=sys.stderr)
        return 1
    if candado is None:
        print("[runner] Ya hay un experimento en marcha en esta máquina; no toco la cola.", flush=True)
        return 0

    try:
        try:
            for numero in recuperar_colgadas(args.repo, args.lease_minutos * 60):
                print(f"[runner] Issue #{numero} devuelta a la cola por lease caducado.", flush=True)
            issues = get_queued_issues(args.repo)
            if not issues:
                print("[runner] No hay experimentos en cola.", flush=True)
                return 0
            issue = issues[0]
            print(f"[runner] Reclamando #{issue['number']} – {issue['title']}", flush=True)
            inicio = ahora_utc()
            comentario_id = reclamar_issue(
                args.repo, issue["number"], run_id,
                espera=args.espera_reclamo, inicio=inicio,
            )
            if comentario_id is None:
                print("[runner] Otro runner ha reclamado ese experimento; no ejecuto nada.", flush=True)
                return 0

            latido = Latido(
                args.repo, comentario_id, run_id,
                inicio=inicio, intervalo=args.latido_segundos,
            )
            latido.start()
            exito = False
            resumen = ""
            try:
                resumen = run_experiment(
                    issue, nproc_per_node=args.nproc_per_node, root=root, run_id=run_id,
                )
                exito = True
            except (Exception, KeyboardInterrupt) as exc:
                resumen = str(exc).strip() or type(exc).__name__
                if isinstance(exc, KeyboardInterrupt):
                    resumen = "Interrumpido por el operador (KeyboardInterrupt)."
                else:
                    print(f"[runner] Error: {resumen}", file=sys.stderr)
            finally:
                latido.detener()

            finalizar_issue(args.repo, issue["number"], exito, resumen)
            print(f"[runner] #{issue['number']}: {'completado' if exito else 'fallido'}.", flush=True)
            return 0 if exito else 1
        except RunnerError as exc:
            print(f"[runner] Error: {exc}", file=sys.stderr)
            return 1
    finally:
        liberar_candado(candado)


if __name__ == "__main__":
    sys.exit(main())
