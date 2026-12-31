#!/usr/bin/env bash
# Descarga el primer fichero del dataset (lo hace train_w7: revision fija y SHA-256) y construye las tablas.
set -e
. ~/venv/bin/activate
cd ~/p2
python - <<'EOF'
from pathlib import Path
import train_w7ng as t
print(t.ensure_shard_cache(Path("/root/cache")))
print(t.ensure_tokenizer(Path("/root/cache")))
EOF
python tablas_gpu.py --tokens /root/cache/shard_0_tokens.uint16 --salida /root/tablas \
  --juegos ${JUEGOS:-S1,S3,S6,R,S2,S4,S5,S7,S8,L0,L1,L2,L3,L4}
echo TABLAS_OK
