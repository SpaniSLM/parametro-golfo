"""E7G+M (enmienda 4): monta la variante de E7+M sobre Brétema v13a (rubenfb23, #341/#342), igual que
empaqueta_e7m.py sobre la #335, en una carpeta plana como la #329 (verificar.py solo baja config.json, *.safetensors*
y *.py):
- el ck_100 de v13a como en E7-G: enlaces a los pesos y al tokenizador, y copia de sus dos .py con su SHA-256
  (el modeling_golfo_ultra.py de v13a y el configuration_golfo_ultra.py de la #335, que v13a no cambia);
- los dos módulos: modeling_fin_texto.py (E7, sin cambios) y modeling_fin_texto_mezcla.py;
- el ck_075 publicado de la #335 (v13a no lo cambia): prev__model.safetensors es un enlace a su model.safetensors
  (tamaño comprobado; su SHA-256 lo comprobó descarga_gu.py contra el Hub), y su config.json va dentro del nuestro, en
  e7_prev_config, igual dict a dict (SHA-256 del fichero comprobado). Sus .py son los de la #335; en la carpeta va el
  modeling de v13a, que con posthoc_rutas_mode = "none" y sin bretema_v13a hace lo mismo (lo comprueba la identidad
  frente al ck_075 publicado cargado con su propio código);
- e7gm: e7_pen_especiales = ln 256, e7_mezcla_prev = 0,05 y e7_receta; e7gm0: igual, con e7_mezcla_prev = 0, que debe
  dar E7' exacto.

Uso: python empaqueta_e7gm.py ORIGEN_CK100_V13A ORIGEN_CK075_335 DESTINO DIR_MODULOS {e7gm|e7gm0}
"""
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

o100, o075, dst, mods, modo = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
assert modo in ("e7gm", "e7gm0"), modo
PY = {"modeling_golfo_ultra.py": "1306815bae014ae4e6b1b171e717f1fc97bc416a0c0403aca0ccde0e48113c8c",  # v13a
      "configuration_golfo_ultra.py": "e784cec49dc24ecbed9b210ba2bdbf37c84c16975465b6ffbe2805c15ce41dbe"}
PY075 = {"modeling_golfo_ultra.py": "ad9a287fdbdb5d414207c46d7d5c4e07e7ea8b149e25487468c19b76f23b1772",  # #335
         "configuration_golfo_ultra.py": "e784cec49dc24ecbed9b210ba2bdbf37c84c16975465b6ffbe2805c15ce41dbe"}
MEZCLA_PY = "028e35af2a2f5fa8c4896f062a6924635a8eed86014da3d08ba56c82f31928ea"  # modeling_fin_texto_mezcla.py de E7+M
E7_PY = "965e0790c3d57fddce6dd5fca40d0b788251add000c4de58c990686fe9bf1176"  # modeling_fin_texto.py de E7
CFG075 = "2aa7d11dfb202b818305cf55b6b19b17488facdea4e286915c82ce59f8422819"  # ck_075/config.json publicado
PESOS075 = 12_447_279_188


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
for f in PY075:  # los .py del ck_075 publicado son los de la #335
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
assert cfg["bretema_v13a"] is True and "bretema_v13a" not in c075
assert sorted(k for k in set(cfg) | set(c075) if cfg.get(k) != c075.get(k)) == ["bretema_v13a", "posthoc_rutas_mode"]
cfg["auto_map"]["AutoModelForCausalLM"] = "modeling_fin_texto_mezcla.GolfoUltraFinTextoMezcla"
cfg["architectures"] = ["GolfoUltraFinTextoMezcla"]
cfg["e7_pen_especiales"] = math.log(256)
cfg["e7_mezcla_prev"] = 0.05 if modo == "e7gm" else 0.0
cfg["e7_prev_config"] = c075
cfg["e7_receta"] = ("E7G+M (Neorichi): 0,95·p100 + 0,05·p075 en probabilidad, con p100 la salida publicada de "
                    "Brétema v13a (rubenfb23, #341/#342: las 6 rutas de GolfoUltra v8 al 70 % y la ruta gradual al "
                    "30 %) y p075 la del ck_075 publicado de GolfoUltra v8 (ikergarcia1996, #335) tal cual "
                    "(prev__model.safetensors y e7_prev_config, ruta única), como la mezcla de llull-v6 (Greg3001, "
                    "#329); después ln 256 a <bos> (id 0) y <eos> (id 1) y renormalización, la penalización de la "
                    "#325 (FranciscoAndreo). Con e7_mezcla_prev = 0 es E7'")
(dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
assert json.loads((dst / "config.json").read_text(encoding="utf-8"))["e7_prev_config"] == c075
print("EMPAQUETADO", dst, modo, sorted(p.name for p in dst.iterdir()))
