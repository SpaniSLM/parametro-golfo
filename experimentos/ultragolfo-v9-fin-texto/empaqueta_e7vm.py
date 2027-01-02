"""Enmienda 5 (E7V+M, si se cumplen sus dos condiciones): monta la variante de E7+M sobre UltraGolfo-v9
(ikergarcia1996, #347/#348), igual que empaqueta_e7m.py sobre la #335, en una carpeta plana como la #329
(verificar.py solo baja config.json, *.safetensors* y *.py):
- el ck_100 de v9 como en E7-G: enlaces a los pesos y al tokenizador, y copia de sus dos .py con su SHA-256 (los de la
  #335: v9 los usa byte a byte);
- los dos módulos: modeling_fin_texto.py (E7, sin cambios) y modeling_fin_texto_mezcla.py (E7+M, sin cambios);
- el ck_075 publicado de v9, del mismo entrenamiento: prev__model.safetensors es un enlace a su model.safetensors
  (tamaño comprobado; su SHA-256 lo comprobó descarga_v9.py contra el Hub), y su config.json va dentro del nuestro, en
  e7_prev_config, igual dict a dict (SHA-256 del fichero comprobado). Sus .py son los mismos que los de ck_100;
- e7vm: e7_pen_especiales = ln 256, e7_mezcla_prev = 0,05 y e7_receta; e7vm0: igual, con e7_mezcla_prev = 0, que debe
  dar E7' exacto.

Uso: python empaqueta_e7vm.py ORIGEN_CK100_V9 ORIGEN_CK075_V9 DESTINO DIR_MODULOS {e7vm|e7vm0}
"""
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

o100, o075, dst, mods, modo = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
assert modo in ("e7vm", "e7vm0"), modo
PY = {"modeling_golfo_ultra.py": "ad9a287fdbdb5d414207c46d7d5c4e07e7ea8b149e25487468c19b76f23b1772",  # los de la #335
      "configuration_golfo_ultra.py": "e784cec49dc24ecbed9b210ba2bdbf37c84c16975465b6ffbe2805c15ce41dbe"}
PY075 = dict(PY)  # v9 publica los mismos .py en todos sus cortes
MEZCLA_PY = "028e35af2a2f5fa8c4896f062a6924635a8eed86014da3d08ba56c82f31928ea"  # modeling_fin_texto_mezcla.py de E7+M
E7_PY = "965e0790c3d57fddce6dd5fca40d0b788251add000c4de58c990686fe9bf1176"  # modeling_fin_texto.py de E7
CFG075 = "5f8ac678003a34ead25a28019297c26c361d1984e3c9b39302f70c68c734e991"  # ck_075/config.json publicado de v9
PESOS075 = 13_521_023_624


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
for f in sorted(o100.iterdir()):
    if f.name.startswith(".") or f.name == "config.json":
        continue
    if f.name in PY:
        shutil.copyfile(f, dst / f.name)
        assert sha256(dst / f.name) == PY[f.name], f.name
    else:
        (dst / f.name).symlink_to(f.resolve())
for f in PY075:  # los .py del ck_075 publicado de v9
    assert sha256(o075 / f) == PY075[f], f"ck_075/{f}"
shutil.copyfile(mods / "modeling_fin_texto.py", dst / "modeling_fin_texto.py")
assert sha256(dst / "modeling_fin_texto.py") == E7_PY
shutil.copyfile(mods / "modeling_fin_texto_mezcla.py", dst / "modeling_fin_texto_mezcla.py")
assert sha256(dst / "modeling_fin_texto_mezcla.py") == MEZCLA_PY
p075 = (o075 / "model.safetensors").resolve()
assert p075.stat().st_size == PESOS075, p075
(dst / "prev__model.safetensors").symlink_to(p075)
assert sha256(o075 / "config.json") == CFG075
c075 = json.loads((o075 / "config.json").read_text(encoding="utf-8"))
assert c075["posthoc_rutas_mode"] == "none" and c075["auto_map"]["AutoModelForCausalLM"].startswith("modeling_golfo_ultra.")
cfg = json.loads((o100 / "config.json").read_text(encoding="utf-8"))
assert cfg["auto_map"]["AutoModelForCausalLM"] == "modeling_golfo_ultra.GolfoUltraForCausalLM", cfg["auto_map"]
assert cfg["posthoc_rutas_mode"] == "rutas6" and cfg["bos_token_id"] == 0 and cfg["eos_token_id"] == 1
assert cfg["use_bigram_logits"] is True and c075["use_bigram_logits"] is True and "bretema_v13a" not in cfg
assert sorted(k for k in set(cfg) | set(c075) if cfg.get(k) != c075.get(k)) == ["posthoc_rutas_mode"]
cfg["auto_map"]["AutoModelForCausalLM"] = "modeling_fin_texto_mezcla.GolfoUltraFinTextoMezcla"
cfg["architectures"] = ["GolfoUltraFinTextoMezcla"]
cfg["e7_pen_especiales"] = math.log(256)
cfg["e7_mezcla_prev"] = 0.05 if modo == "e7vm" else 0.0
cfg["e7_prev_config"] = c075
cfg["e7_receta"] = ("E7V+M (Neorichi): 0,95·p100 + 0,05·p075 en probabilidad, con p100 la salida publicada de "
                    "UltraGolfo-v9 (ikergarcia1996, #347/#348: 6 rutas) y p075 la de su ck_075 publicado tal cual "
                    "(prev__model.safetensors y e7_prev_config, ruta única), como la mezcla de llull-v6 (Greg3001, "
                    "#329); después ln 256 a <bos> (id 0) y <eos> (id 1) y renormalización, la penalización de la "
                    "#325 (FranciscoAndreo). Con e7_mezcla_prev = 0 es E7'")
(dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
assert json.loads((dst / "config.json").read_text(encoding="utf-8"))["e7_prev_config"] == c075
print("EMPAQUETADO", dst, modo, sorted(p.name for p in dst.iterdir()))
