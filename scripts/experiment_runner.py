#!/usr/bin/env python3
"""
Cron job que recoge el experimento más antiguo de la cola de issues de GitHub
y lo ejecuta.

Convención de etiquetas:
  experimento:pendiente  → en cola, listo para ejecutarse
  experimento:ejecutando → reclamado por este runner
  experimento:completado → terminado correctamente
  experimento:fallido    → terminado con error

Uso manual:
  python scripts/experiment_runner.py

Cron (cada 30 min):
  */30 * * * * cd /ruta/parametro-golfo && .venv/bin/python scripts/experiment_runner.py >> logs/runner.log 2>&1

Parámetros del experimento en el body del issue (bloque YAML entre triple backtick):
  ```yaml
  variante: mi-variante
  etapa: minigolfo
  semilla: 42
  pasos: null          # null = todos los pasos
  salida: resultados/mi-variante
  ```
"""

import json
import os
import subprocess
import sys
import yaml
from datetime import datetime, timezone
from pathlib import Path

REPO = "cervanteslabs/parametro-golfo"
LABEL_PENDIENTE = "experimento:pendiente"
LABEL_EJECUTANDO = "experimento:ejecutando"
LABEL_COMPLETADO = "experimento:completado"
LABEL_FALLIDO = "experimento:fallido"

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# GitHub helpers
# ---------------------------------------------------------------------------

def gh(*args, check=True):
    return subprocess.run(["gh", *args], capture_output=True, text=True, check=check)


def get_queued_issues():
    """Devuelve los issues pendientes ordenados del más antiguo al más nuevo."""
    result = gh(
        "issue", "list",
        "--repo", REPO,
        "--label", LABEL_PENDIENTE,
        "--state", "open",
        "--json", "number,title,body,createdAt",
    )
    issues = json.loads(result.stdout)
    return sorted(issues, key=lambda x: x["createdAt"])


def claim_issue(number):
    gh("issue", "edit", str(number), "--repo", REPO,
       "--remove-label", LABEL_PENDIENTE, "--add-label", LABEL_EJECUTANDO)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    gh("issue", "comment", str(number), "--repo", REPO,
       "--body", f"🤖 Runner iniciado el {ts}")


def close_issue(number, success, comment=""):
    target = LABEL_COMPLETADO if success else LABEL_FALLIDO
    icon = "✅" if success else "❌"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    gh("issue", "edit", str(number), "--repo", REPO,
       "--remove-label", LABEL_EJECUTANDO, "--add-label", target)
    body = f"{icon} Experimento {'completado' if success else 'fallido'} el {ts}"
    if comment:
        body += f"\n\n{comment}"
    gh("issue", "comment", str(number), "--repo", REPO, "--body", body)


# ---------------------------------------------------------------------------
# Parseo de parámetros desde el body del issue
# ---------------------------------------------------------------------------

def parse_params(body: str) -> dict:
    """Extrae el primer bloque ```yaml ... ``` del body del issue."""
    import re
    match = re.search(r"```ya?ml\s*\n(.*?)```", body, re.DOTALL | re.IGNORECASE)
    if not match:
        return {}
    return yaml.safe_load(match.group(1)) or {}


# ---------------------------------------------------------------------------
# Lógica del experimento (IMPLEMENTAR AQUÍ)
# ---------------------------------------------------------------------------

def run_experiment(issue: dict) -> str:
    """
    Lanza el entrenamiento descrito en el issue y devuelve un resumen de resultados.

    TODO: leer `params` y construir el comando de entrenamiento correspondiente.
    """
    params = parse_params(issue.get("body") or "")
    print(f"[runner] issue #{issue['number']}: {issue['title']}")
    print(f"[runner] parámetros: {params}")

    # --- PLACEHOLDER: sustituir por la lógica real ---
    raise NotImplementedError("run_experiment aún no implementado")
    # -------------------------------------------------


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.chdir(ROOT)

    issues = get_queued_issues()
    if not issues:
        print("[runner] No hay experimentos en cola.")
        return

    issue = issues[0]
    print(f"[runner] Reclamando #{issue['number']} – {issue['title']}")
    claim_issue(issue["number"])

    success = False
    summary = ""
    try:
        summary = run_experiment(issue) or ""
        success = True
    except NotImplementedError as e:
        summary = str(e)
        print(f"[runner] Sin implementar: {e}", file=sys.stderr)
    except Exception as e:
        summary = str(e)
        print(f"[runner] Error: {e}", file=sys.stderr)
    finally:
        close_issue(issue["number"], success=success, comment=summary)


if __name__ == "__main__":
    main()
