set -eu
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export HF_MODULES_CACHE=$PWD/resultados/kan_v3/.private/modules
export TMPDIR=$PWD/resultados/kan_v3/.private
mkdir -pm700 "$TMPDIR"
V=../parametro-golfo/.venv/bin/python
$V -m kan_v3.audit
$V -m unittest kan_v3.test_kan -v
$V - <<'PY'
from kan_v3.pilot import anchor,candidate
import torch
with torch.no_grad():
    for m in (anchor,candidate):
        net=m.SplineLM(m.SplineConfig())
        assert sum(p.numel() for p in net.parameters())==m.audit()['params']
        assert net(torch.arange(1000)[None]).logits.shape==(1,1000,16384)
        print(m.__name__,'full shape OK')
PY
