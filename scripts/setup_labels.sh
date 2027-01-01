#!/usr/bin/env bash
# Crea las etiquetas de la cola de experimentos en el repositorio.
# Requiere `gh` autenticado con permisos de escritura.
#   bash scripts/setup_labels.sh

REPO="cervanteslabs/parametro-golfo"

gh label create "experimento:pendiente"  --repo "$REPO" --color "0075ca" --description "Experimento en cola, listo para ejecutarse" 2>/dev/null || \
  gh label edit  "experimento:pendiente"  --repo "$REPO" --color "0075ca" --description "Experimento en cola, listo para ejecutarse"

gh label create "experimento:ejecutando" --repo "$REPO" --color "e4e669" --description "Runner activo sobre este experimento" 2>/dev/null || \
  gh label edit  "experimento:ejecutando" --repo "$REPO" --color "e4e669" --description "Runner activo sobre este experimento"

gh label create "experimento:completado" --repo "$REPO" --color "0e8a16" --description "Experimento terminado correctamente" 2>/dev/null || \
  gh label edit  "experimento:completado" --repo "$REPO" --color "0e8a16" --description "Experimento terminado correctamente"

gh label create "experimento:fallido"    --repo "$REPO" --color "d93f0b" --description "Experimento terminado con error" 2>/dev/null || \
  gh label edit  "experimento:fallido"    --repo "$REPO" --color "d93f0b" --description "Experimento terminado con error"

echo "Etiquetas creadas."
