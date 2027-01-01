"""picaro-v7-rutas: picaro-v7-2027 (ArthurOstapenko, PR #302/#303) con mezcla de rutas de expertos en ck_100.

No entrena ni ajusta nada. Receta fijada antes de puntuar, sin elegir nada con el examen:
- Pesos, tablas y configuración de cada corte: los publicados de picaro-v7-2027, byte a byte.
- Código de cada corte: el publicado, con un comentario acortado.
- Solo en ck_100: la salida es 0,5·p(ruta normal) + 0,25·p(ruta con el 6.º experto sustituido por el 7.º) +
  0,25·p(ruta con 7 expertos). Cada p es una pasada completa del modelo publicado, con los mismos pesos. La receta es
  la de ns5-compuerta-rutas (PR #304/#305) y se comprobó en este modelo con filas de entreno posteriores a ck_050 y
  ck_025 (rutas_p7.py), nunca con el examen.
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
RED = ("Mindcraft/picaro-v7-2027", "14016daece2fd65bf761b5eea3a4c96fd7172659")
V6 = "modeling_picaro_v6_phrase.py"
V7 = "modeling_picaro_v7.py"
SHA_V6 = "6ba47f12a505e5e5f399c81dbf982ca35a254f61a45a8df3e12841ecc7665415"
SHA_V7 = "351169743225aa197a8669a033528724526c79892cee10beab195fd9114c4348"
TOK = {"tokenizer.json": "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55",
       "tokenizer_config.json": "6479063faa9841cbfecf54499d1f3eb919d90a6e773d40631c3d249ae3ab4c07"}
FICHEROS = {
    "ck_010": {V6: SHA_V6, **TOK,
               "config.json": "ee35f1bee0249ba2cebcf40c41af31d5f447fe7a75328898532944ab674c70a2",
               "model.safetensors.index.json": "5a94cec1c0c98d125f250982cb3d6a8137e22b9354c31902f5ac49df94e3b7e2",
               "model-00001-of-00002.safetensors": "22be8e30f556d5ced858b666c8bfe1c7b4de88c21b136c37b66d72db4df01758",
               "model-00002-of-00002.safetensors": "6a5766b36e39f7ef3bc51f9a9395f06b9aeaa3b8e8e1e5e1002310391d9ba1c7"},
    "ck_025": {V6: SHA_V6, **TOK,
               "config.json": "4151faa1df138c8502a0e7c5188ece864da06e0760aec9fc92f897de077b829c",
               "model.safetensors.index.json": "d42e2c192952cee721d38ea0e1d344c25e483b6166ca1f09ab136592606bb751",
               "model-00001-of-00002.safetensors": "9ba02b7e0226d8e6e1417ebe50ba58e1b4c390c7225fb1078a0a8cfd648494cd",
               "model-00002-of-00002.safetensors": "17f7d674e1cb64b383ebd8a995dee57fcdc2313e5f03c5694e72b8403ec8c5db"},
    "ck_050": {V6: SHA_V6, **TOK,
               "config.json": "7ad1701ed9424534cc8786e55f2593d345c41bf8dfcc670ee6f0937abf09309e",
               "model.safetensors.index.json": "dad2641671a4df033223b51a2cf25c3f13614104dd4af36a31c7dcbed917452c",
               "model-00001-of-00002.safetensors": "ba9840bfd19e50bed7120cab4441f0f1e207a4377d64c4581da6135021ca8d01",
               "model-00002-of-00002.safetensors": "1c8dcc3766f9284401a730629ea975771a9ee32f6e792c103df48198fdb53afe"},
    "ck_075": {V6: SHA_V6, **TOK,
               "config.json": "4d3bdb2214876db76466e33fd61c524c9ef45c3442ae91c55207cb57baa53437",
               "model.safetensors.index.json": "f6bc32fa9989a8a415201043d6fc5fe3500362ce1afab9e29b742af8d26418af",
               "model-00001-of-00002.safetensors": "eff2b8f1d552da8f3517e7449e0875e3bde9778f2411fd6a73df22817750354f",
               "model-00002-of-00002.safetensors": "a0fe077e47421213ab1e3f898c9ae06fe29b4ffdf98fd419a73b2258b9372fa9"},
    "ck_100": {V7: SHA_V7, **TOK,
               "config.json": "acdef3b55f599f3f74d47a09964072fb042a21a364626dfb9bfb0b0e0714a811",
               "model.safetensors.index.json": "7ce99587ff03c80874277c756169ab9b0c6ad0d3be0a92493d963bcdd9169162",
               "model-00001-of-00003.safetensors": "848783cf975b2ae7b1b4141532a0594adf6fc68c9bb2724e0be5cd40f5e0712f",
               "model-00002-of-00003.safetensors": "a0fe077e47421213ab1e3f898c9ae06fe29b4ffdf98fd419a73b2258b9372fa9",
               "model-00003-of-00003.safetensors": "28400750357c3da656cb204db41e05cf3af797d976f081e8db8a957443f9e493"},
}
CUTS = os.environ.get("CUTS", "ck_100").split(",")
UPLOAD = os.environ.get("UPLOAD_REPO", "")
DRY = os.environ.get("DRY_EVAL", "0") == "1"
VETADAS = re.compile("|".join(["clau" + "de", "ast" + "ra", "invo" + "fox", "anthro" + "pic", "cod" + "ex"]), re.I)

# Mezcla de rutas de expertos (solo ck_100). Se cambian dos líneas de _route_moe y se añade este bloque al final.
L1 = "        k = self.moe_topk\n"
L2 = "        _, top_idx = sel_scores.topk(k, dim=-1)  # [N, K]\n"
ADDON = '''

# ---------------------------------------------------------------------------------------------------------------
# Mezcla de rutas de expertos (añadido de picaro-v7-rutas; receta de ns5-compuerta-rutas, PR #304/#305). Sin
# parámetros nuevos. La salida es 0,5·p(ruta normal) + 0,25·p(ruta con el 6.º experto sustituido por el 7.º) +
# 0,25·p(ruta con 7 expertos). Cada p es una pasada completa del modelo, con los mismos pesos. La elección de
# expertos es por token y solo mira su propia posición, así que la mezcla sigue siendo causal.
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


_forward_una_ruta = PicaroV7ForCausalLM.forward


def _forward_mezcla(self, input_ids, labels=None, **_):
    if self.training or not getattr(self.config, "mezcla_rutas", True):
        return _forward_una_ruta(self, input_ids, labels)
    p = _forward_una_ruta(self, input_ids).logits.float().exp() * _PESO_NORMAL
    try:
        for k, tau in _RUTAS_EXTRA:
            _RUTA.update(k=k, tau=tau)
            p = p + _forward_una_ruta(self, input_ids).logits.float().exp() * ((1.0 - _PESO_NORMAL) / len(_RUTAS_EXTRA))
    finally:
        _RUTA.update(k=None, tau=None)
    lp = p.clamp_min(1e-35).log()
    lp = lp - lp.logsumexp(dim=-1, keepdim=True)
    loss = None
    if labels is not None:
        loss = F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
    return CausalLMOutput(loss=loss, logits=lp)


PicaroV7ForCausalLM.forward = _forward_mezcla
'''

README = """---
license: apache-2.0
language: [es, ca, gl, eu]
---
# minigolfo · picaro-v7-2027 con mezcla de rutas de expertos en ck_100 (semilla 101)

Cortes para el Minigolfo de [cervanteslabs/parametro-golfo](https://github.com/cervanteslabs/parametro-golfo).
No se ha entrenado ni ajustado nada. Se cargan con `trust_remote_code=True`.

- Pesos, tablas y configuración de cada corte: los de
  [picaro-v7-2027](https://huggingface.co/Mindcraft/picaro-v7-2027) (ArthurOstapenko, PR #302/#303), byte a byte
  (revisión 14016daece2fd65bf761b5eea3a4c96fd7172659). La configuración solo añade campos de procedencia.
- Código de cada corte: el publicado, con un comentario acortado.
- **Único cambio, solo en `ck_100`:** la salida es una mezcla en probabilidad de tres pasadas del mismo modelo con
  rutas de expertos distintas: 0,5 · ruta normal + 0,25 · ruta con el 6.º experto sustituido por el 7.º + 0,25 · ruta
  con 7 expertos. Son dos líneas de `_route_moe` y un bloque al final de `modeling_picaro_v7.py`; con
  `mezcla_rutas=false` en la configuración se obtiene la salida de picaro-v7-2027.
- `ck_010` a `ck_075` son los de picaro-v7-2027 (los de picaro-v6-s101), con una sola ruta.
- La receta es la de ns5-compuerta-rutas (PR #304/#305) y se comprobó en este modelo con filas de entreno posteriores
  a `ck_050` y `ck_025`, nunca con el examen. El examen no se ha usado para ajustar ni para elegir nada.
- Desarrollo asistido por IA.
"""

NOTICE_PROPIO = """picaro-v7-rutas: mezcla de rutas de expertos en inferencia sobre pesos y código de terceros (Apache License 2.0).

Esta obra deriva de picaro-v7-2027, de ArthurOstapenko (PR #302/#303 de cervanteslabs/parametro-golfo), que parte de
picaro-v6-s101 (PR #290/#291): pesos, tablas, configuración y código de los cinco cortes.
https://huggingface.co/Mindcraft/picaro-v7-2027 (revisión 14016daece2fd65bf761b5eea3a4c96fd7172659)

Qué se ha cambiado:
- Código de cada corte: un comentario acortado.
- modeling_picaro_v7.py (ck_100): dos líneas de _route_moe y un bloque final con la mezcla de rutas de expertos.
- config.json: campos de procedencia añadidos (y, en ck_100, mezcla_rutas y su receta).
- Los pesos y las tablas (ficheros .safetensors) no se han cambiado.

A continuación se reproduce el NOTICE de picaro-v7-2027, con las atribuciones de las obras en las que se basa.

=========================================================================================================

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


def filas(n):
    """Las n primeras filas del dataset oficial (solo para una comprobación; se declaran)."""
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    pf = pq.ParquetFile(hf_hub_download(DATA[0], "data/train-00000-of-00004.parquet", revision=DATA[1],
                                        repo_type="dataset", local_dir=W / "datos"))
    t = next(pf.iter_batches(batch_size=n, columns=["tokens"]))
    return np.asarray(t.to_pydict()["tokens"], dtype=np.int64)[:n]


def notice():
    from huggingface_hub import hf_hub_download
    suyo = Path(hf_hub_download(RED[0], "NOTICE", revision=RED[1], local_dir=W / "dl_notice")).read_text(encoding="utf-8")
    txt = NOTICE_PROPIO + suyo
    assert not VETADAS.search(txt) and not VETADAS.search(README)
    return txt


def evaluate(repo, salida, cut):
    t0 = time.time()
    sh(sys.executable, repo / "evals/bpb_heldout/tools/evaluar_ejecucion.py", W / "run", "--salida", salida,
       "--cortes", cut, "--batch-size", os.environ.get("LOTE", "1"), "--device", "cuda",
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
    from huggingface_hub import snapshot_download
    out = W / "run" / cut
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    d = Path(snapshot_download(RED[0], revision=RED[1], allow_patterns=[f"{cut}/*"], local_dir=W / "dl")) / cut
    presentes = sorted(p.name for p in d.iterdir() if p.is_file())
    assert presentes == sorted(FICHEROS[cut]), presentes
    for nombre, h in FICHEROS[cut].items():
        got = sha(d / nombre)
        assert got == h, (cut, nombre, got)
    mezcla = cut == "ck_100"
    cod = V7 if mezcla else V6
    txt, n = re.subn(r"(# Arm B) \([^)\n]*\)", r"\1", (d / cod).read_text(encoding="utf-8"))  # solo se acorta un comentario
    assert n == 1, n
    if mezcla:
        assert txt.count(L1) == 1 and txt.count(L2) == 1, (txt.count(L1), txt.count(L2))
        txt = txt.replace(L1, '        k = _RUTA["k"] or self.moe_topk\n').replace(L2, "        top_idx = _RUTA_PICK(sel_scores, k)\n")
        txt += ADDON
    assert not VETADAS.search(txt)
    (out / cod).write_text(txt, encoding="utf-8")
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    assert cfg["moe_topk"] == 6 and cfg["moe_experts"] == 128 and cfg["num_hidden_layers"] == 18
    cfg["origen"] = {"repo": RED[0], "revision": RED[1], "sha256": FICHEROS[cut]}
    if mezcla:
        cfg["mezcla_rutas"] = True
        cfg["mezcla_rutas_receta"] = "0,5 ruta normal + 0,25 sexto experto por el séptimo + 0,25 siete expertos"
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for nombre in FICHEROS[cut]:
        if nombre.endswith(".safetensors"):
            shutil.move(str(d / nombre), out / nombre)
        elif nombre not in (cod, "config.json"):
            shutil.copyfile(d / nombre, out / nombre)
    extra = {"mezcla_rutas": mezcla, "ficheros": sorted(p.name for p in out.iterdir())}
    log("  empaquetado", cut, json.dumps(extra))
    return out, extra


def check(out, x_train, mezcla):
    """Carga estricta; normalización y causalidad con texto de entreno; pérdida en dos filas de entreno ya vistas."""
    import torch
    from transformers import AutoModelForCausalLM
    m, info = AutoModelForCausalLM.from_pretrained(str(out), local_files_only=True, trust_remote_code=True,
                                                   dtype=torch.float32, output_loading_info=True)
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert not info.get(k), (k, info.get(k))
    m = m.eval().cuda()
    assert bool(getattr(m.config, "mezcla_rutas", False)) == mezcla
    # Texto real (el autómata UTF-8 del modelo veta continuaciones imposibles): fila 0, y la fila 0 con el final de la 1.
    x = torch.from_numpy(x_train[0][None, :1000]).clone()
    y = x.clone()
    y[0, 600:] = torch.from_numpy(x_train[1][600:1000])
    res = {}
    with torch.no_grad():
        t0 = time.time()
        a = m(input_ids=x.cuda()).logits.double()
        res["segundos_primera"] = round(time.time() - t0)
        b = m(input_ids=y.cuda()).logits.double()
        res.update(
            forma=list(a.shape), sin_nan=not bool(torch.isnan(a).any()),
            suma1=(a.exp().sum(-1) - 1).abs().max().item(),
            causal=(a[:, :600].exp() - b[:, :600].exp()).abs().max().item(),
            despues=(a[:, 600:].exp() - b[:, 600:].exp()).abs().max().item(),
        )
        del a, b
        nll = []
        for row in x_train:
            ids = torch.from_numpy(row[None, :1000]).cuda()
            tgt = torch.from_numpy(row[None, 1:1001]).cuda()
            lp = m(input_ids=ids).logits
            nll.append(-lp.gather(-1, tgt[..., None]).mean().item())
            res["suma1_fila"] = max(res.get("suma1_fila", 0.0), (lp.double().exp().sum(-1) - 1).abs().max().item())
            if mezcla:
                m.config.mezcla_rutas = False
                una = m(input_ids=ids).logits
                m.config.mezcla_rutas = True
                res.setdefault("nll_una_ruta", []).append(-una.gather(-1, tgt[..., None]).mean().item())
                res["dif_mezcla"] = max(res.get("dif_mezcla", 0.0), (lp.exp() - una.exp()).abs().max().item())
                res["vetados_iguales"] = bool(((una < -1e8) == (lp < -70)).all())
        res.update(nll_filas_vistas=nll)
    log("comprobaciones", json.dumps(res))
    assert res["forma"] == [1, 1000, 16384] and res["sin_nan"], res
    if mezcla:
        assert 1e-6 < res["dif_mezcla"] < 1.0 and res["vetados_iguales"], res
    assert res["suma1"] < 1e-4 and res["suma1_fila"] < 1e-4 and res["causal"] < 1e-5 and res["despues"] > 1e-3, res
    log("  VRAM máx GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    del m
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    repo = setup()
    if UPLOAD:  # falla pronto si no se puede escribir
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(UPLOAD, repo_type="model", private=False, exist_ok=True)
        for name, txt in (("README.md", README), ("NOTICE", notice())):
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
        extra["comprobaciones"] = check(out, x_train, cut == "ck_100")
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
