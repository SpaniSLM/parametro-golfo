"""Enmienda 5 (E7-G sobre UltraGolfo-v9, ikergarcia1996, #347/#348): baja cortes de Iker/UltraGolfo-v9 en su revisión
fija y el shard de entreno que lee restore_prefix, y comprueba cada fichero contra el Hub: tamaño y SHA-256 de LFS, o
SHA-1 de blob git en los pequeños. Los dos .py del autor deben tener además el SHA-256 de la #335: UltraGolfo-v9 usa
modeling_golfo_ultra.py y configuration_golfo_ultra.py de GolfoUltra v8 byte a byte. Es descarga_gu.py con otro repo.
No ejecuta nada del repo.

Uso: python descarga_v9.py DESTINO [CORTE ...]   (por defecto ck_100; el shard va a la caché de HF_HOME)
"""
import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

REPO, REV = "Iker/UltraGolfo-v9", "f003b871168cd37eb29661634ef011f84589d396"
DATA, DREV = "rubenfb23/parametro-golfo-train", "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD = "data/train-00000-of-00004.parquet"
PY = {"modeling_golfo_ultra.py": "ad9a287fdbdb5d414207c46d7d5c4e07e7ea8b149e25487468c19b76f23b1772",
      "configuration_golfo_ultra.py": "e784cec49dc24ecbed9b210ba2bdbf37c84c16975465b6ffbe2805c15ce41dbe"}
api = HfApi()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def comprueba(p, s):
    assert p.stat().st_size == s.size, (str(p), p.stat().st_size, s.size)
    lfs = s.lfs if s.lfs is None or isinstance(s.lfs, dict) else vars(s.lfs)
    if lfs:
        assert sha256(p) == lfs["sha256"], str(p)
        return ["sha256", lfs["sha256"]]
    data = p.read_bytes()
    g = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    assert g == s.blob_id, str(p)
    return ["git", g]


dst = Path(sys.argv[1])
cortes = sys.argv[2:] or ["ck_100"]
res = {}
info = api.model_info(REPO, revision=REV, files_metadata=True, token=False)
for corte in cortes:
    meta = {s.rfilename: s for s in info.siblings if s.rfilename.startswith(corte + "/")}
    assert meta, corte
    snapshot_download(REPO, revision=REV, allow_patterns=[corte + "/*"], local_dir=dst, token=False)
    for name, s in sorted(meta.items()):
        res[name] = comprueba(dst / name, s)
        if name.split("/")[-1] in PY:
            assert sha256(dst / name) == PY[name.split("/")[-1]], name
dinfo = api.dataset_info(DATA, revision=DREV, files_metadata=True, token=False)
s = next(x for x in dinfo.siblings if x.rfilename == SHARD)
res[SHARD] = comprueba(Path(hf_hub_download(DATA, SHARD, repo_type="dataset", revision=DREV, token=False)), s)
print(json.dumps({"repo": REPO, "rev": REV, "ficheros": res}, indent=1))
print("DESCARGA_OK", len(res))
