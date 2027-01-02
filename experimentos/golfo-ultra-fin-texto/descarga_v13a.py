"""Contingencia E7-G sobre Brétema v13a (rubenfb23, #341/#342, base #335). Monta su ck_100 publicado tal cual en DESTINO:
- sus dos ficheros propios (config.json y modeling_golfo_ultra.py) bajados de rubenfb23/bretema-v13a-minigolfo-s101 en su
  revisión fija y comprobados contra el Hub (SHA-1 de blob) y contra el SHA-256 leído al revisar su código;
- los demás ficheros de ck_100 (pesos, tokenizador y configuration_golfo_ultra.py) son, según el Hub, los de la #335 byte
  a byte: se comprueba en los metadatos de las dos revisiones y se enlazan a la copia ya comprobada de la #335 (ORIGEN).
No ejecuta nada del repo.

Uso: python descarga_v13a.py ORIGEN_CK100_335 DESTINO_CK100
"""
import hashlib
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

V13A, VREV = "rubenfb23/bretema-v13a-minigolfo-s101", "c4f0a5b067b5102bad52c47cfda95ad5b4355e80"
GU, GREV = "Iker/golfo-ultra-v8-posthoc-s101", "0605821d746e659a976eab897a96a9699d34849a"
PROPIOS = {"config.json": "d6f38b3a7dc656ffd015bce7a58b2ef6b3835cd86de1274d25ba89ccaa5f7795",
           "modeling_golfo_ultra.py": "1306815bae014ae4e6b1b171e717f1fc97bc416a0c0403aca0ccde0e48113c8c"}
origen, dst = Path(sys.argv[1]), Path(sys.argv[2])
api = HfApi()


def meta(repo, rev):
    out = {}
    for s in api.model_info(repo, revision=rev, files_metadata=True, token=False).siblings:
        if s.rfilename.startswith("ck_100/"):
            lfs = s.lfs if s.lfs is None or isinstance(s.lfs, dict) else vars(s.lfs)
            out[s.rfilename[7:]] = (s.size, lfs["sha256"] if lfs else None, s.blob_id)
    return out


def blob(p):
    d = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()


V, G = meta(V13A, VREV), meta(GU, GREV)
assert set(V) == set(G), sorted(set(V) ^ set(G))
distintos = sorted(f for f in V if V[f] != G[f])
assert distintos == sorted(PROPIOS), distintos
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
for f, (size, lfs, b) in sorted(V.items()):
    if f in PROPIOS:
        p = Path(hf_hub_download(V13A, f"ck_100/{f}", revision=VREV, token=False))
        assert p.stat().st_size == size and blob(p) == b, f
        assert hashlib.sha256(p.read_bytes()).hexdigest() == PROPIOS[f], f
        shutil.copyfile(p, dst / f)
    else:
        o = origen / f
        assert o.stat().st_size == size, f
        if lfs is None:
            assert blob(o) == b, f
            shutil.copyfile(o, dst / f)
        else:  # el SHA-256 de LFS de este fichero lo comprobó descarga_gu.py sobre la copia de la #335
            (dst / f).symlink_to(o.resolve())
print("DESCARGA_V13A_OK", sorted(p.name for p in dst.iterdir()))
