"""Monta una variante de ck_100 de GolfoUltra v8: enlace a model.safetensors y a los ficheros del tokenizador, copia de
los dos .py del autor (con su SHA-256 de la #335), nuestro modeling_fin_texto.py y un config.json:
- e7: el publicado con auto_map y architectures apuntando a GolfoUltraFinTexto, más e7_pen_especiales = ln 256 y
  e7_receta;
- apagado: igual, pero sin e7_pen_especiales (el forward publicado).

Uso: python empaqueta_e7.py ORIGEN_CK100 DESTINO MODULO {e7|apagado}
"""
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

orig, dst, mod, modo = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
assert modo in ("e7", "apagado"), modo
PY = {"modeling_golfo_ultra.py": "ad9a287fdbdb5d414207c46d7d5c4e07e7ea8b149e25487468c19b76f23b1772",
      "configuration_golfo_ultra.py": "e784cec49dc24ecbed9b210ba2bdbf37c84c16975465b6ffbe2805c15ce41dbe"}
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
for f in sorted(orig.iterdir()):
    if f.name == "config.json" or f.name.startswith("."):
        continue
    if f.name in PY:
        shutil.copyfile(f, dst / f.name)
        assert hashlib.sha256((dst / f.name).read_bytes()).hexdigest() == PY[f.name], f.name
    else:
        (dst / f.name).symlink_to(f.resolve())
shutil.copyfile(mod, dst / "modeling_fin_texto.py")
cfg = json.loads((orig / "config.json").read_text(encoding="utf-8"))
assert cfg["auto_map"]["AutoModelForCausalLM"] == "modeling_golfo_ultra.GolfoUltraForCausalLM", cfg["auto_map"]
assert cfg["posthoc_rutas_mode"] == "rutas6" and cfg["bos_token_id"] == 0 and cfg["eos_token_id"] == 1
cfg["auto_map"]["AutoModelForCausalLM"] = "modeling_fin_texto.GolfoUltraFinTexto"
cfg["architectures"] = ["GolfoUltraFinTexto"]
if modo == "e7":
    cfg["e7_pen_especiales"] = math.log(256)
    cfg["e7_receta"] = ("E7-R (Neorichi): salida publicada de GolfoUltra v8 (6 rutas mezcladas y renormalizadas) con "
                        "ln 256 restado a <bos> (id 0) y <eos> (id 1) y renormalizada; penalización de la #325 "
                        "(FranciscoAndreo, lectura.py:116). Sin la clave, el forward publicado")
(dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("EMPAQUETADO", dst, modo, sorted(p.name for p in dst.iterdir()))
