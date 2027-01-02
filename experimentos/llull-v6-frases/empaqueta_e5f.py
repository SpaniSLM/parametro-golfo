"""Monta una variante de ck_100 de la #329: enlaces a todos sus ficheros (pesos final__/prev__, índices, módulos de
Marea y tokenizadores), el modeling_llull_mezcla.py parcheado y un config.json: el publicado, más e5f_frases_slots y
e5f_receta con --frases.

Uso: python empaqueta_e5f.py ORIGEN_CK100 DESTINO MODELING [--frases]
"""
import json
import shutil
import sys
from pathlib import Path

orig, dst, mod = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
frases = "--frases" in sys.argv[4:]
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
for f in sorted(orig.iterdir()):
    if f.name in ("config.json", "modeling_llull_mezcla.py") or f.name.startswith("."):
        continue
    (dst / f.name).symlink_to(f.resolve())
shutil.copyfile(mod, dst / "modeling_llull_mezcla.py")
cfg = json.loads((orig / "config.json").read_text(encoding="utf-8"))
if frases:
    cfg["e5f_frases_slots"] = 1024
    cfg["e5f_receta"] = ("E5F (Neorichi): frases32 de la #284 (CalvoSeko) en modo fijo, 1.024 huecos y profundidad 32, "
                         "sobre la salida de llull-v6 (#329, Greg3001); sin contar las continuaciones especiales (0 y 1)")
(dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("EMPAQUETADO", dst, "frases" if frases else "apagado", len(list(dst.iterdir())), "ficheros")
