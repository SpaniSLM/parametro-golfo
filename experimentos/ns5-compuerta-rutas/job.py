"""Mezcla de rutas de expertos sobre ns5-conjunta-compuerta (PR #294/#295).

Único cambio respecto a la PR #294: al evaluar, la salida es una mezcla en probabilidad de tres pasadas de la misma red
con los mismos pesos: 0,5 · ruta normal (top-6 de 128 expertos) + 0,25 · ruta con el 6.º experto sustituido por el 7.º
+ 0,25 · ruta con 7 expertos. No hay parámetros nuevos ni se ajusta nada. La receta se eligió en un piloto con 192 filas
de entreno posteriores a los cortes del 25 % y del 50 % (rutas.py), nunca con el examen.

Lo demás es la PR #294:
Frases, pares BPE y compuerta de CalvoSeko (PR #283/#284) sobre moe128g-ns5-memoria-conjunta-interp (Neorichi, PR #287).

No entrena ni ajusta nada. Receta fijada antes de puntuar, sin elegir nada con el examen:
- Pesos de la red, compuerta de la memoria de n-gramas y tablas de cada corte: los publicados de
  moe128g-ns5-memoria-conjunta-interp (PR #287), sin cambios. ck_010 a ck_075 son los de la PR #286; ck_100 lleva la
  interpolación 0,8·W(ck_100) + 0,2·W(ck_075).
- Código y configuración de cada corte: los publicados de frases-compuerta-s101 (CalvoSeko, PR #283/#284), sin cambios
  salvo un comentario acortado: recuperación de frases de las filas de entreno ya recorridas en ese corte (76.480,
  191.232, 382.464 y 500.000; la red de la PR #286 sigue el mismo orden y calendario), penalización de pares BPE y
  compuerta de 483 valores (regla fija en ck_010 y ck_025). La compuerta se usa tal como se publicó, ajustada por su autor
  sobre otra red (moe128-memoria-conjunta, PR #267/#268); aquí no se reajusta.
"""
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

T0 = time.time()
W = Path(os.environ.get("WORK", "/w"))
REPO_SHA = "b45d95879006522b8662e36d9284fd56b4f3bf5f"
DATA = ("rubenfb23/parametro-golfo-train", "afaac338583a34e7437504a26f2bfb12f7424285")
RED = ("neorichi/minigolfo-moe128g-ns5-memoria-conjunta-interp-s101", "762ded1ce1502b49b72dba50b32995317ac9e29b")
RED_SHA = {
    "ck_010": "2b266501499118085ac3c38d2425f8453705c41e04d95e8ffe9d6ba915f5c1b7",
    "ck_025": "0dba956abf570803d204ded077424be0d546ab4c49a897dc9e924d102742db09",
    "ck_050": "407eceb65a1bc4a715fbbfc8673bd7bb091c31872f0abbb6d9d77e8ab049f581",
    "ck_075": "429f249eb6cb33f9651a45a758637cce11085d4a65aab6efbf51cb9d1130ad27",
    "ck_100": "7d30c5b58a41259c00b7356a118dab0a16c998e8c7b921357336d00d0868f0f0",
}
FC = ("calvoseko/minigolfo-frases-compuerta-s101", "0e4ca9cbc8262019cdfe802761550058a1fb56ed")
FC_CODE_SHA = {
    "ck_010": "68b777c6974dab41181f7a4dc2dfb0d821eaeb906d5b27bbeb55c003c64299a6",
    "ck_025": "d82c4a74f8495458d56a45e60ca5c269c74b4b789f2cdca3d7ee8365a70a7b44",
    "ck_050": "c3559d077f22440ac0218bc54d79495a158c3a2f1d23801cfbd13c094c1ee82d",
    "ck_075": "e9587927b7825229ec83d5e7165a6e3eb6353332ae065e963d60cc4e84ecf174",
    "ck_100": "e9587927b7825229ec83d5e7165a6e3eb6353332ae065e963d60cc4e84ecf174",
}
FC_CFG_SHA = {
    "ck_010": "0f969348369bdb0ec37d04abb4d3822bab97d09da7081f24eb72f92ef4927889",
    "ck_025": "331755ea057aa7652993acc9a16f49c631eaa57353b34e03fc32274dc97b0b85",
    "ck_050": "e6bd967e6cd1d46c96a556d511fa003d3546d9d9f4d02b3127101fd8e445538d",
    "ck_075": "0e8ee4faa68bb9552e848937d2157f874800f647ee662d45e4921f85655ae1dc",
    "ck_100": "0e8ee4faa68bb9552e848937d2157f874800f647ee662d45e4921f85655ae1dc",
}
L1 = "        k = self.moe_topk\n"
L2 = "        _, top_idx = sel_scores.topk(k, dim=-1)  # [N, K]\n"
ADDON = '''

# =====================================================================================================================
# Mezcla de rutas de expertos (añadido de ns5-conjunta-compuerta-rutas). Sin parámetros nuevos.
# Salida = 0,5 · ruta normal + 0,25 · ruta con el último experto elegido sustituido por el siguiente + 0,25 · ruta con
# 7 expertos, en probabilidad. Cada ruta es una pasada completa (red, memoria de n-gramas, frases, compuerta y pares BPE).
# =====================================================================================================================
_RUTA = {"k": None, "tau": None}
_RUTAS_EXTRA = ((None, float("inf")), (7, None))
_PESO_NORMAL = 0.5


def _RUTA_PICK(sel, k):
    v, idx = sel.topk(k + 1, dim=-1)
    top = idx[:, :k]
    if _RUTA["tau"] is None:
        return top
    cambia = (v[:, k - 1] - v[:, k]) < _RUTA["tau"]
    top = top.clone()
    top[:, k - 1] = torch.where(cambia, idx[:, k], top[:, k - 1])
    return top


_forward_una_ruta = Gen27W7NGJForCausalLM.forward


def _forward_mezcla(self, input_ids, labels=None, **_):
    if self.training or not getattr(self.config, "mezcla_rutas", True):
        return _forward_una_ruta(self, input_ids, labels)
    p = _forward_una_ruta(self, input_ids).logits.exp() * _PESO_NORMAL
    try:
        for k, tau in _RUTAS_EXTRA:
            _RUTA.update(k=k, tau=tau)
            p = p + _forward_una_ruta(self, input_ids).logits.exp() * ((1.0 - _PESO_NORMAL) / len(_RUTAS_EXTRA))
    finally:
        _RUTA.update(k=None, tau=None)
    lp = p.clamp_min(1e-35).log()
    lp = lp - lp.logsumexp(dim=-1, keepdim=True)
    loss = None
    if labels is not None:
        loss = F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
    return CausalLMOutput(loss=loss, logits=lp)


Gen27W7NGJForCausalLM.forward = _forward_mezcla
'''
TOKEN_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
CUTS = os.environ.get("CUTS", "ck_100").split(",")
UPLOAD = os.environ.get("UPLOAD_REPO", "")
DRY = os.environ.get("DRY_EVAL", "0") == "1"

README = """---
license: apache-2.0
language: [es, ca, gl, eu]
---
# minigolfo · ns5-conjunta-compuerta + mezcla de rutas de expertos (semilla 101)

Cortes para el Minigolfo de [cervanteslabs/parametro-golfo](https://github.com/cervanteslabs/parametro-golfo).
No se ha entrenado ni ajustado nada. Se cargan con `trust_remote_code=True`; la primera inferencia reconstruye en CPU el
índice de frases a partir de la partición oficial de entreno (unos 32 GB de RAM) y comprueba su huella.

- `model.safetensors` de cada corte: el de
  [moe128g-ns5-memoria-conjunta-interp](https://huggingface.co/neorichi/minigolfo-moe128g-ns5-memoria-conjunta-interp-s101)
  (Neorichi, PR #285–#287), sin cambios. `ck_100` lleva su interpolación 0,8·W(ck_100) + 0,2·W(ck_075).
- `modeling_w7ngj.py` y `config.json` de cada corte: los de
  [frases-compuerta-s101](https://huggingface.co/calvoseko/minigolfo-frases-compuerta-s101) (CalvoSeko, PR #283/#284),
  sin cambios salvo un comentario acortado y dos campos de procedencia en la configuración. Su compuerta de 483 valores se
  usa tal como se publicó: su autor la ajustó sobre otra red (moe128-memoria-conjunta, PR #267/#268) y aquí no se reajusta.
- Mezcla de rutas de expertos (lo único nuevo respecto a
  [ns5-conjunta-compuerta](https://huggingface.co/victorucd/minigolfo-ns5-conjunta-compuerta-s101)): al evaluar, la salida
  es 0,5 · ruta normal + 0,25 · ruta con el 6.º experto sustituido por el 7.º + 0,25 · ruta con 7 expertos, en
  probabilidad, con los mismos pesos. Son tres pasadas de la red por documento. `mezcla_rutas=false` en la configuración
  devuelve la salida de una sola ruta.
- El examen no se ha usado para ajustar ni para elegir nada.
- Desarrollo asistido por IA.
"""

NOTICE = """minigolfo-ns5-conjunta-compuerta-rutas: apilado sin entrenamiento sobre pesos y código de terceros (Apache License 2.0).

Esta obra deriva de:
1. moe128g-ns5-memoria-conjunta y moe128g-ns5-memoria-conjunta-interp, de Neorichi (PR #285, #286 y #287 de
   cervanteslabs/parametro-golfo): pesos de la red entrenada junto a una memoria de conteos de n-gramas, con 5 iteraciones
   de Newton-Schulz en los expertos, y su interpolación de cortes en ck_100.
   Pesos: https://huggingface.co/neorichi/minigolfo-moe128g-ns5-memoria-conjunta-interp-s101
   (revisión 762ded1ce1502b49b72dba50b32995317ac9e29b)
2. frases-compuerta-s101, de CalvoSeko (PR #283/#284): código de la recuperación de frases, la penalización de pares BPE
   y la compuerta, y los 483 valores de la compuerta (en config.json), ajustados por su autor.
   https://huggingface.co/calvoseko/minigolfo-frases-compuerta-s101
   (revisión 0e4ca9cbc8262019cdfe802761550058a1fb56ed)
3. moe128-memoria-conjunta, de pablosanchezcontento-afk (PR #267/#268): la memoria conjunta, su compuerta, sus tablas y
   su código, en los que se basan las dos anteriores.
4. moe128-sobre-alberti-v4, de Neorichi (PR #212), y alberti-v4, de Iznardo (PR #193), en los que se basa la red.
5. Baciyelmo y Baciyelmo v2, de fj-blanco (PR #253/#254 y #264/#265): ideas de interpolar los dos últimos cortes y de
   recuperar frases de entreno.

Qué se ha cambiado:
- modeling_w7ngj.py: el de frases-compuerta-s101 de ese corte, con un comentario acortado, dos líneas de _route_moe
  sustituidas para poder elegir la ruta de expertos y un bloque final nuevo que mezcla tres rutas.
- config.json: el de frases-compuerta-s101 de ese corte, con dos campos de procedencia y mezcla_rutas=true.
- model.safetensors: el de moe128g-ns5-memoria-conjunta-interp de ese corte, byte a byte.
"""


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sh(*cmd, **kw):
    log("$", " ".join(str(c) for c in cmd)[:300])
    env = {k: v for k, v in os.environ.items() if "TOKEN" not in k.upper() and k != "JOB_B64"}
    subprocess.run([str(c) for c in cmd], check=True, env=env, **kw)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def setup():
    W.mkdir(parents=True, exist_ok=True)
    if os.environ.get("NO_PIP", "0") != "1":
        sh(sys.executable, "-m", "pip", "install", "-q", "lm_eval[hf]==0.4.13", "transformers>=4.57,<5",
           "datasets<4.5", "safetensors", "pyarrow", "huggingface_hub", "numpy")
    repo = W / "repo"
    if not repo.exists():
        url = f"https://codeload.github.com/cervanteslabs/parametro-golfo/tar.gz/{REPO_SHA}"
        with urllib.request.urlopen(url) as r:
            tarfile.open(fileobj=io.BytesIO(r.read())).extractall(W / "_x")
        next((W / "_x").iterdir()).rename(repo)
    return repo


def get(src, name, kind="model"):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(src[0], name, revision=src[1], repo_type=kind, local_dir=W / "dl" / src[0].split("/")[1]))


def filas(n):
    """Las n primeras filas del dataset oficial (solo para una comprobación; se declaran)."""
    import numpy as np
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(get(DATA, "data/train-00000-of-00004.parquet", "dataset"))
    t = next(pf.iter_batches(batch_size=n, columns=["tokens"]))
    return np.asarray(t.to_pydict()["tokens"], dtype=np.int64)[:n]


def evaluate(repo, salida, cut):
    t0 = time.time()
    sh(sys.executable, repo / "evals/bpb_heldout/tools/evaluar_ejecucion.py", W / "run", "--salida", salida,
       "--cortes", cut, "--batch-size", "1", "--device", "cuda",
       "--model-args-extra", "dtype=float32,trust_remote_code=True", cwd=repo)
    out = {}
    for p in sorted((salida / cut).rglob("results_*.json")):
        full = json.load(open(p, encoding="utf-8"))
        log("FILTRADO", cut, json.dumps({k: full.get(k) for k in ("results", "versions", "n-samples",
                                                                  "lm_eval_version", "transformers_version")}))
        for task, v in full["results"].items():
            for lang in ("es", "ca", "gl", "eu"):
                if task.endswith("_" + lang):
                    out[lang] = next(val for k, val in v.items() if k.startswith("bits_per_byte"))
    if len(out) == 4:
        out["ponderado"] = 0.4 * out["es"] + 0.2 * (out["ca"] + out["gl"] + out["eu"])
    out["segundos"] = round(time.time() - t0)
    log("RESULTADO", cut, json.dumps(out))
    return out


def upload(out, salida, cut):
    from huggingface_hub import HfApi
    api = HfApi()
    for intento in range(3):
        try:
            t0 = time.time()
            if out is not None:
                api.upload_folder(folder_path=str(out), path_in_repo=cut, repo_id=UPLOAD, commit_message=f"Corte {cut}")
            elif (salida / cut).is_dir():
                api.upload_folder(folder_path=str(salida / cut), path_in_repo=f"eval/{cut}", repo_id=UPLOAD,
                                  commit_message=f"Evaluación de {cut}")
            log(f"SUBIDO {cut} en {time.time() - t0:.0f}s; revisión", api.model_info(UPLOAD).sha)
            return True
        except Exception as e:
            log("ERROR al subir, intento", intento + 1, repr(e)[:500])
            time.sleep(20)
    return False

def pack(cut):
    out = W / "run" / cut
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    code = get(FC, f"{cut}/modeling_w7ngj.py")
    assert sha(code) == FC_CODE_SHA[cut], "modeling_w7ngj.py distinto del revisado"
    txt, n = re.subn(r"(# Arm B) \([^)\n]*\)", r"\1", code.read_text(encoding="utf-8"))  # solo se acorta un comentario
    assert n == 1, n
    assert txt.count(L1) == 1 and txt.count(L2) == 1, (txt.count(L1), txt.count(L2))
    txt = txt.replace(L1, '        k = _RUTA["k"] or self.moe_topk\n').replace(L2, "        top_idx = _RUTA_PICK(sel_scores, k)\n")
    (out / "modeling_w7ngj.py").write_text(txt.rstrip("\n") + "\n" + ADDON, encoding="utf-8")
    cfgp = get(FC, f"{cut}/config.json")
    assert sha(cfgp) == FC_CFG_SHA[cut], "config.json distinto del revisado"
    cfg = json.loads(cfgp.read_text(encoding="utf-8"))
    p = get(RED, f"{cut}/model.safetensors")
    got = sha(p)
    assert got == RED_SHA[cut], (cut, got)
    cfg_red = json.loads(get(RED, f"{cut}/config.json").read_text(encoding="utf-8"))
    for k, v in cfg_red.items():  # la red es la misma arquitectura: todo lo que declara debe coincidir
        if k not in ("transformers_version", "interpolacion_cortes"):
            assert cfg.get(k) == v, (cut, k, cfg.get(k), v)
    cfg["mezcla_rutas"] = True
    cfg["mezcla_rutas_receta"] = "0,5 ruta normal + 0,25 sexto experto por el séptimo + 0,25 siete expertos"
    cfg["origen_red"] = {"repo": RED[0], "revision": RED[1], "sha256": got}
    cfg["origen_frases_compuerta"] = {"repo": FC[0], "revision": FC[1], "sha256_codigo": FC_CODE_SHA[cut],
                                      "sha256_config": FC_CFG_SHA[cut]}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.move(str(p), out / "model.safetensors")
    tok = get(RED, f"{cut}/tokenizer.json")
    assert sha(tok) == TOKEN_SHA
    shutil.copyfile(tok, out / "tokenizer.json")
    shutil.copyfile(get(RED, f"{cut}/tokenizer_config.json"), out / "tokenizer_config.json")
    extra = {"sha_red": got, "modo_compuerta": cfg.get("readout_mode"), "penalizacion_pares": cfg.get("pair_penalty"),
             "tensores_compuerta": sorted(cfg.get("readout_weights") or {})}
    log("  empaquetado", cut, json.dumps(extra))
    return out, extra


def check(out, x_train):
    """Carga estricta; normalización y causalidad con tokens aleatorios; el índice de frases reconoce filas vistas."""
    import torch
    from transformers import AutoModelForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, info = AutoModelForCausalLM.from_pretrained(str(out), local_files_only=True, trust_remote_code=True,
                                                   dtype=torch.float32, output_loading_info=True)
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert not info.get(k), (k, info.get(k))
    m = m.eval().to(dev)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(5, 16384, (1, 1000), generator=g)
    x[0, 0] = 1
    y = x.clone()
    y[0, 600:] = torch.randint(5, 16384, (400,), generator=g)
    res = {}
    with torch.no_grad():
        t0 = time.time()
        a = m(input_ids=x.to(dev)).logits.double()
        res["segundos_indice"] = round(time.time() - t0)
        b = m(input_ids=y.to(dev)).logits.double()
        res.update(
            forma=list(a.shape), finito=bool(torch.isfinite(a).all()),
            suma1=(a.exp().sum(-1) - 1).abs().max().item(),
            causal=(a[:, :600].exp() - b[:, :600].exp()).abs().max().item(),
            despues=(a[:, 600:].exp() - b[:, 600:].exp()).abs().max().item(),
        )
        del a, b
        nll = []
        for row in x_train:
            ids = torch.from_numpy(row[None, :1000]).to(dev)
            tgt = torch.from_numpy(row[None, 1:1001]).to(dev)
            lp = m(input_ids=ids).logits
            nll.append(-lp.gather(-1, tgt[..., None]).mean().item())
            m.config.mezcla_rutas = False
            una = m(input_ids=ids).logits
            m.config.mezcla_rutas = True
            res.setdefault("nll_una_ruta", []).append(-una.gather(-1, tgt[..., None]).mean().item())
            res["dif_mezcla"] = max(res.get("dif_mezcla", 0.0), (lp.exp() - una.exp()).abs().max().item())
            res["suma1_fila"] = max(res.get("suma1_fila", 0.0), (lp.double().exp().sum(-1) - 1).abs().max().item())
        res.update(nll_filas_vistas=nll)
    log("comprobaciones", json.dumps(res))
    assert res["forma"] == [1, 1000, 16384] and res["finito"], res
    assert 1e-6 < res["dif_mezcla"] < 1.0, res
    assert res["suma1"] < 1e-4 and res["suma1_fila"] < 1e-4 and res["causal"] < 1e-5 and res["despues"] > 1e-3, res
    if dev == "cuda":
        log("  VRAM máx GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    del m
    import gc
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    repo = setup()
    if UPLOAD:  # falla pronto si no se puede escribir
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(UPLOAD, repo_type="model", private=False, exist_ok=True)
        for name, txt in (("README.md", README), ("NOTICE", NOTICE)):
            for intento in range(4):
                try:
                    api.upload_file(path_or_fileobj=txt.encode("utf-8"), path_in_repo=name, repo_id=UPLOAD,
                                    commit_message="Documentación y atribución")
                    break
                except Exception as e:  # varios cortes en paralelo escriben lo mismo
                    log("aviso al subir", name, repr(e)[:200])
                    time.sleep(5 + 5 * intento)
        log("repo de destino listo:", UPLOAD)
    x_train = filas(2)
    assert x_train.shape == (2, 1001), x_train.shape
    resumen, fallos = {}, []
    salida = W / "eval"
    for cut in CUTS:
        out, extra = pack(cut)
        extra["comprobaciones"] = check(out, x_train)
        if UPLOAD and not upload(out, salida, cut):  # antes del examen, para no perder el corte si el examen falla
            fallos.append(cut)
        try:
            extra["examen"] = {"segundos": 0} if DRY else evaluate(repo, salida, cut)
        except Exception as e:
            extra["examen"] = {"error": repr(e)[:500]}
            fallos.append(cut + ":examen")
            log("ERROR en el examen de", cut, repr(e)[:500])
        resumen[cut] = extra
        log("RESUMEN_PARCIAL", json.dumps(resumen))
        if UPLOAD and (salida / cut).is_dir() and not upload(None, salida, cut):
            fallos.append(cut + ":eval")
        shutil.rmtree(out)
    log("RESUMEN_FINAL", json.dumps(resumen))
    assert not fallos, fallos


if __name__ == "__main__":
    main()
