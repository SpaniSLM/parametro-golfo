"""Enmienda 5 (E7-G sobre UltraGolfo-v9, ikergarcia1996, #347/#348): monta una variante del ck_100 de UltraGolfo-v9
igual que empaqueta_e7.py sobre la #335: enlace a model.safetensors y a los ficheros del tokenizador, copia de los dos
.py del autor (con el SHA-256 de la #335: v9 los usa byte a byte), nuestro modeling_fin_texto.py (el de E7, sin
cambios) y un config.json:
- e7: el publicado con auto_map y architectures apuntando a GolfoUltraFinTexto, más e7_pen_especiales = ln 256 y
  e7_receta;
- apagado: igual, pero sin e7_pen_especiales (el forward publicado).

Uso: python empaqueta_e7v.py ORIGEN_CK100_V9 DESTINO MODULO {e7|apagado}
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
assert hashlib.sha256((dst / "modeling_fin_texto.py").read_bytes()).hexdigest() == (
    "965e0790c3d57fddce6dd5fca40d0b788251add000c4de58c990686fe9bf1176")
cfg = json.loads((orig / "config.json").read_text(encoding="utf-8"))
assert cfg["auto_map"]["AutoModelForCausalLM"] == "modeling_golfo_ultra.GolfoUltraForCausalLM", cfg["auto_map"]
assert cfg["posthoc_rutas_mode"] == "rutas6" and cfg["bos_token_id"] == 0 and cfg["eos_token_id"] == 1
assert cfg["use_bigram_logits"] is True and "bretema_v13a" not in cfg
cfg["auto_map"]["AutoModelForCausalLM"] = "modeling_fin_texto.GolfoUltraFinTexto"
cfg["architectures"] = ["GolfoUltraFinTexto"]
if modo == "e7":
    cfg["e7_pen_especiales"] = math.log(256)
    cfg["e7_receta"] = ("E7-G (Neorichi): salida publicada de UltraGolfo-v9 (ikergarcia1996, #347/#348: GolfoUltra v8 "
                        "con logits bigrama; 6 rutas mezcladas y renormalizadas) con ln 256 restado a <bos> (id 0) y "
                        "<eos> (id 1) y renormalizada; penalización de la #325 (FranciscoAndreo, lectura.py:116). Sin "
                        "la clave, el forward publicado")
(dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("EMPAQUETADO", dst, modo, sorted(p.name for p in dst.iterdir()))
