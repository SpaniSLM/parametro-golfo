"""PILOTO de rutas de expertos (no es un envío). Usa el montaje de:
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
TOKEN_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
CUTS = os.environ.get("CUTS", "ck_100").split(",")
UPLOAD = os.environ.get("UPLOAD_REPO", "")
DRY = os.environ.get("DRY_EVAL", "0") == "1"

README = """---
license: apache-2.0
language: [es, ca, gl, eu]
---
# minigolfo · moe128g-ns5-memoria-conjunta-interp + frases, pares BPE y compuerta (semilla 101)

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
- El examen no se ha usado para ajustar ni para elegir nada.
- Desarrollo asistido por IA.
"""

NOTICE = """minigolfo-ns5-conjunta-compuerta: apilado sin entrenamiento sobre pesos y código de terceros (Apache License 2.0).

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
- modeling_w7ngj.py: el de frases-compuerta-s101 de ese corte, con un comentario acortado.
- config.json: el de frases-compuerta-s101 de ese corte, con dos campos añadidos de procedencia.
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
    (out / "modeling_w7ngj.py").write_text(txt, encoding="utf-8")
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


# ----------------------------------------------------------------------------------------------------------------
# Piloto: ¿mejora la nll promediar la predicción normal con otras que usan rutas de expertos distintas?
# Se mide SOLO en filas de entreno posteriores al corte (que ese corte no ha visto); nunca en el examen.
PANEL = {"ck_025": 192256, "ck_050": 383488}  # primera fila del panel de cada corte (tras los tramos de la PR #283)
N_FILAS = int(os.environ.get("N_FILAS", "96"))
VARIANTES = [("A", None, None), ("S67", None, float("inf")), ("S67t", None, 0.5), ("K7", 7, None), ("K8", 8, None),
             ("K5", 5, None)]


def filas_desde(ini, n):
    import numpy as np
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(get(DATA, "data/train-00000-of-00004.parquet", "dataset"))
    out, visto = [], 0
    for b in pf.iter_batches(batch_size=4000, columns=["tokens"]):
        m = len(b)
        if visto + m > ini:
            arr = b.column(0).flatten().to_numpy().reshape(m, 1001)
            lo = max(0, ini - visto)
            out.append(arr[lo:lo + (n - sum(len(x) for x in out))].astype(np.int64))
        visto += m
        if sum(len(x) for x in out) >= n:
            break
    x = np.concatenate(out)[:n]
    assert x.shape == (n, 1001), x.shape
    return x


def engancha(m, out):
    """Sustituye _route_moe por una copia con dos líneas cambiadas, para poder elegir k y permutar el 6.º y el 7.º."""
    import textwrap
    import torch
    bloques = [x for x in m.modules() if hasattr(x, "_route_moe")]
    assert len(bloques) == 18, len(bloques)
    cls = type(bloques[0])
    mod = sys.modules[cls.__module__]
    txt = (out / "modeling_w7ngj.py").read_text(encoding="utf-8")
    i = txt.index("    def _route_moe(")
    j = txt.index("\n    def ", i + 10)
    fn = textwrap.dedent(txt[i:j])
    l1, l2 = "k = self.moe_topk\n", "_, top_idx = sel_scores.topk(k, dim=-1)  # [N, K]\n"
    assert fn.count(l1) == 1 and fn.count(l2) == 1
    fn = fn.replace(l1, 'k = _RUTA["k"] or self.moe_topk\n').replace(l2, "top_idx = _RUTA_PICK(sel_scores, k)\n")
    ruta = {"k": None, "tau": None, "n": 0, "cambios": 0, "margen": []}

    def pick(sel, k):
        v, idx = sel.topk(k + 1, dim=-1)
        top = idx[:, :k]
        margen = v[:, k - 1] - v[:, k]
        if ruta["tau"] is None:
            if ruta["k"] is None and len(ruta["margen"]) < 400:
                ruta["margen"].append(margen.float().cpu())
            return top
        cambia = margen < ruta["tau"]
        ruta["n"] += cambia.numel()
        ruta["cambios"] += int(cambia.sum())
        top = top.clone()
        top[:, k - 1] = torch.where(cambia, idx[:, k], top[:, k - 1])
        return top

    mod.__dict__["_RUTA"] = ruta
    mod.__dict__["_RUTA_PICK"] = pick
    ns = {}
    exec(compile(fn, "<ruta>", "exec"), mod.__dict__, ns)
    cls._route_moe = ns["_route_moe"]
    return ruta


def piloto(cut):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    out, _ = pack(cut)
    x = filas_desde(PANEL[cut], N_FILAS)
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    nbytes = np.array([len(tok.decode(r[1:1001].tolist(), skip_special_tokens=False).encode("utf-8")) for r in x])
    log("panel", cut, "filas", PANEL[cut], "a", PANEL[cut] + N_FILAS - 1, "bytes", int(nbytes.sum()),
        "bytes/token", round(float(nbytes.sum()) / (N_FILAS * 1000), 3))
    m = AutoModelForCausalLM.from_pretrained(str(out), local_files_only=True, trust_remote_code=True,
                                             dtype=torch.float32).eval().cuda()
    with torch.no_grad():
        ids0 = torch.from_numpy(x[:1, :1000]).cuda()
        antes = m(input_ids=ids0).logits
        ruta = engancha(m, out)
        despues = m(input_ids=ids0).logits
        dif = (antes - despues).abs().max().item()
        log("enganche: diferencia máxima con el modelo sin tocar", dif)
        assert dif < 1e-4, dif
        ruta["margen"].clear()
        P = {}
        for nombre, k, tau in VARIANTES:
            ruta.update(k=k, tau=tau, n=0, cambios=0)
            t0 = time.time()
            ps = []
            for r in x:
                ids = torch.from_numpy(r[None, :1000]).cuda()
                tgt = torch.from_numpy(r[None, 1:1001]).cuda()
                lp = m(input_ids=ids).logits
                if not ps:
                    s = (lp.double().exp().sum(-1) - 1).abs().max().item()
                    assert s < 1e-4, (nombre, s)
                ps.append(lp.gather(-1, tgt[..., None])[0, :, 0].double().exp().cpu().numpy())
            P[nombre] = np.stack(ps)
            log("variante", nombre, "nll", round(float(-np.log(P[nombre]).mean()), 6), "seg", round(time.time() - t0),
                "fracción de rutas cambiadas", round(ruta["cambios"] / max(1, ruta["n"]), 4))
        mg = torch.cat(ruta["margen"]).numpy() if ruta["margen"] else np.zeros(1)
        log("margen 6.º-7.º: cuantiles 10/25/50/75/90", [round(float(q), 4) for q in np.quantile(mg, [.1, .25, .5, .75, .9])])
    ruta.update(k=None, tau=None)
    tot_bytes = float(nbytes.sum())

    def bpb(p):  # bits por byte del panel, sin ponderar por lengua
        return float(-np.log2(p).sum() / tot_bytes)

    base = bpb(P["A"])
    rng = np.random.default_rng(0)
    res = {"corte": cut, "filas": N_FILAS, "bpb_A": base, "solas": {k: bpb(v) - base for k, v in P.items()}, "mezclas": {}}
    combos = {k: [k] for k in P if k != "A"}
    combos.update({"K7+K8": ["K7", "K8"], "S67+K7": ["S67", "K7"], "K5+K7": ["K5", "K7"], "todas": [k for k in P if k != "A"]})
    for nombre, grupo in combos.items():
        otra = np.mean([P[g] for g in grupo], axis=0)
        for a in (0.1, 0.2, 0.3, 0.5):
            mezcla = (1 - a) * P["A"] + a * otra
            d_fila = (-np.log2(mezcla).sum(1) + np.log2(P["A"]).sum(1))  # bits por fila
            d = float(d_fila.sum() / tot_bytes)
            boot = []
            for _ in range(2000):
                ix = rng.integers(0, N_FILAS, N_FILAS)
                boot.append(d_fila[ix].sum() / nbytes[ix].sum())
            lo, hi = np.quantile(boot, [.025, .975])
            res["mezclas"][f"{nombre}@{a}"] = [round(d * 1000, 4), round(float(lo) * 1000, 4), round(float(hi) * 1000, 4)]
    log("PILOTO", json.dumps(res))
    mejores = sorted(res["mezclas"].items(), key=lambda kv: kv[1][0])[:8]
    for k, v in mejores:
        log(f"  mejor mezcla {k}: {v[0]:+.3f} mBPB  IC95 [{v[1]:+.3f}, {v[2]:+.3f}]")


def main():
    setup()
    for cut in CUTS:
        piloto(cut)


if __name__ == "__main__":
    main()
