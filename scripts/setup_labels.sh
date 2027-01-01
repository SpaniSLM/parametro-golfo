#!/usr/bin/env bash
# Crea o actualiza las etiquetas de la cola de experimentos en el repositorio.
# Requiere `gh` autenticado con permisos de escritura en ese repositorio.
#   bash scripts/setup_labels.sh [usuario/parametro-golfo]
# Sin argumento usa RUNNER_REPO o, si no, cervanteslabs/parametro-golfo.
set -euo pipefail

REPO="${1:-${RUNNER_REPO:-cervanteslabs/parametro-golfo}}"

upsert_label() {
  local name="$1" color="$2" description="$3"
  if ! gh label create "$name" --repo "$REPO" --color "$color" --description "$description" 2>/dev/null; then
    gh label edit "$name" --repo "$REPO" --color "$color" --description "$description"
  fi
}

upsert_label "experimento:pendiente"  "0075ca" "Experimento en cola, listo para ejecutarse"
upsert_label "experimento:ejecutando" "e4e669" "Runner activo sobre este experimento"
upsert_label "experimento:completado" "0e8a16" "Experimento terminado correctamente"
upsert_label "experimento:fallido"    "d93f0b" "Experimento terminado con error"

echo "Etiquetas listas en $REPO."
