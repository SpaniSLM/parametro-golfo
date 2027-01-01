#!/usr/bin/env bash
# Máquina Vast nueva -> venv (torch cu130) + tokenizador oficial en la caché de datos.
# Estructura: $W/pg = copia del repositorio parametro-golfo con experimentos/alberti-v4-mhc4.
# El shard 0 (las 500.000 filas) lo descarga y comprueba (sha256) train_w7.py la primera vez.
set -euo pipefail
W=${W:-/workspace/alberti-v4-mhc4}
cd "$W"
[ -f /usr/include/python3.12/Python.h ] && command -v gcc >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc libc6-dev python3-dev >/dev/null; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -x venv/bin/python ] || uv venv -q -p 3.12 venv
uv pip install -q -p venv/bin/python -r pg/experimentos/alberti-v4-mhc4/vast/requirements-5090.txt \
  --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
mkdir -p cache
cp pg/tokenizer/spanislm-16k-baseline/tokenizer.json cache/tokenizer.json
echo "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55  cache/tokenizer.json" | sha256sum -c -
venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
echo SETUP_OK
