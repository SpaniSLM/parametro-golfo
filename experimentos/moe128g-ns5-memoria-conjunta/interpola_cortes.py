#!/usr/bin/env python3
"""Interpolación de cortes sobre moe128g-ns5-memoria-conjunta: ck_100i = 0,8·W(ck_100) + 0,2·W(ck_075).

  python interpola_cortes.py --a PK/ck_100 --b PK/ck_075 --salida DIR/ck_100

La idea de interpolar los dos últimos cortes es de Baciyelmo (fj-blanco, PR #253/#254), y la receta 0,8/0,2 es la de
apilado-ns5 (VictorUceda, PR #273/#274). Está fijada antes de ver el examen y no se ajusta con él.

- Como en la #273, solo se interpolan los parámetros entrenables (named_parameters() del modelo), en float32 y
  guardados en su tipo. Aquí incluyen la compuerta de la memoria, que en la #267 se entrena con la red.
- Todo lo demás (búferes) se copia de ck_100. Las tablas de n-gramas tienen que ser idénticas en los dos cortes,
  porque ck_075 y ck_100 usan las mismas, las de todas las filas («R»); si no lo son, el script se para.
Los demás ficheros del corte (config.json, memoria.json, modeling_w7ngj.py, tokenizador) se copian de ck_100.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PESO_A = 0.8  # receta fijada de antemano (PR #273/#274)


PUERTA = ("ng_g1.", "ng_g2.", "ng_gh.")


def parametros(corte):
    """Nombres de los parámetros entrenables del modelo del corte (como named_parameters() en la #273)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(str(corte), trust_remote_code=True)
    try:
        with torch.device("meta"):
            m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    except Exception as e:  # algunos modelos calculan cosas al construirse: entonces se construye en la CPU
        print("from_config en meta no funciona, construyo en la CPU:", repr(e)[:200])
        m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32)
    todos = {n for n, _ in m.named_parameters(remove_duplicate=False)}  # con los alias de pesos atados
    unicos = {n for n, _ in m.named_parameters()}
    print(f"parámetros entrenables del modelo: {len(unicos)} tensores ({len(todos)} con alias), "
          f"{sum(p.numel() for p in m.parameters()):,} valores")
    del m
    return todos, unicos


def sha256(p, trozo=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(trozo):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True, help="corte final empaquetado (ck_100)")
    ap.add_argument("--b", type=Path, required=True, help="corte anterior empaquetado (ck_075)")
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    fa_p, fb_p = a.a / "model.safetensors", a.b / "model.safetensors"
    mem_a, mem_b = (json.loads((c / "memoria.json").read_text()) for c in (a.a, a.b))
    print("memoria.json ck_100:", json.dumps(mem_a, ensure_ascii=False)[:300])
    print("memoria.json ck_075:", json.dumps(mem_b, ensure_ascii=False)[:300])

    nombres, unicos = parametros(a.a)
    out, interp, copiados, buf_dif = {}, [], [], []
    n_interp = n_copia = 0
    with safe_open(str(fa_p), framework="pt") as fa, safe_open(str(fb_p), framework="pt") as fb:
        meta = fa.metadata()
        ka, kb = set(fa.keys()), set(fb.keys())
        assert ka == kb, f"claves distintas: {sorted(ka ^ kb)[:10]}"
        falta = unicos - ka
        assert not falta, f"parámetros que no están en el safetensors: {sorted(falta)[:10]}"
        for k in sorted(ka):
            ta, tb = fa.get_tensor(k), fb.get_tensor(k)
            assert ta.shape == tb.shape and ta.dtype == tb.dtype, (k, ta.shape, tb.shape, ta.dtype, tb.dtype)
            if k in nombres:
                assert ta.is_floating_point(), k
                out[k] = (PESO_A * ta.float() + (1.0 - PESO_A) * tb.float()).to(ta.dtype).contiguous()
                interp.append(k)
                n_interp += ta.numel()
            else:
                out[k] = ta
                copiados.append(k)
                n_copia += ta.numel()
                if not torch.equal(ta, tb):
                    buf_dif.append(k)
    puerta = [k for k in interp if k.startswith(PUERTA)]
    tabla_dif = [k for k in buf_dif if k.startswith("ng_") and not k.startswith(PUERTA)]
    print(f"interpolados: {len(interp)} parámetros ({n_interp:,} valores), de ellos {len(puerta)} de la compuerta")
    print(f"copiados de ck_100: {len(copiados)} búferes ({n_copia:,} valores); distintos en ck_075: {buf_dif[:20]}")
    if tabla_dif:
        raise SystemExit(f"INTERP_FALLO: tablas de n-gramas distintas entre ck_075 y ck_100: {tabla_dif[:5]}")
    assert len(puerta) > 0, "la compuerta de la memoria debería estar entre los parámetros"

    a.salida.mkdir(parents=True, exist_ok=True)
    for f in a.a.iterdir():
        if f.is_file() and f.name not in ("model.safetensors", "EMPAQUETADO_OK"):
            shutil.copy2(f, a.salida / f.name)
    save_file(out, str(a.salida / "model.safetensors"), metadata=meta)
    info = {
        "interpolacion_cortes": {"ck_100": PESO_A, "ck_075": round(1.0 - PESO_A, 6)},
        "origen": "Baciyelmo (fj-blanco, PR #253/#254); receta 0,8/0,2 de apilado-ns5 (VictorUceda, PR #273/#274)",
        "sha256_ck_100": sha256(fa_p), "sha256_ck_075": sha256(fb_p),
        "sha256_resultado": sha256(a.salida / "model.safetensors"),
        "parametros_interpolados": len(interp), "valores_interpolados": n_interp,
        "bufferes_copiados_de_ck_100": len(copiados), "valores_copiados": n_copia,
        "bufferes_distintos_en_ck_075": buf_dif,
        "tensores_compuerta_interpolados": puerta,
    }
    (a.salida / "interpolacion.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
    print("INTERP_OK", json.dumps({k: v for k, v in info.items() if k != "tensores_compuerta_interpolados"}))


if __name__ == "__main__":
    main()
