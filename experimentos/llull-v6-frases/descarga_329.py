"""Descarga ck_100 de la #329 (Greg3001/minigolfo-llull-v6-s102@1acbd6fe) y comprueba cada fichero contra el Hub:
tamaño y SHA-256 LFS de los safetensors y SHA-1 de blob de git de los demás. Comprueba también el fichero de entreno.

Uso: python descarga_329.py DESTINO
"""
import hashlib
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

REPO, REV = "Greg3001/minigolfo-llull-v6-s102", "1acbd6fea46a6f03554872c79c8868ab9dbe4614"
dst = Path(sys.argv[1])
snapshot_download(REPO, revision=REV, local_dir=dst, token=False, max_workers=8,
                  allow_patterns=["ck_100/*", "LICENSE", "NOTICE*", "README.md"])
info = HfApi().model_info(REPO, revision=REV, files_metadata=True, token=False)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


malos = n = 0
for s in info.siblings:
    if not (s.rfilename.startswith("ck_100/") or s.rfilename in ("LICENSE", "README.md") or s.rfilename.startswith("NOTICE")):
        continue
    p = dst / s.rfilename
    if s.lfs is not None:
        ok = p.stat().st_size == s.size and sha256(p) == s.lfs.sha256
    else:
        d = p.read_bytes()
        ok = len(d) == s.size and hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest() == s.blob_id
    malos += not ok
    n += 1
    print(s.rfilename, s.size, "ok" if ok else "DISTINTO", flush=True)
p = hf_hub_download("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet",
                    revision="afaac338583a34e7437504a26f2bfb12f7424285", repo_type="dataset", token=False)
assert sha256(p) == "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
print("entreno ok", flush=True)
if malos:
    sys.exit(f"{malos} ficheros distintos")
print("DESCARGA_COMPLETA", n, "ficheros", REV)
