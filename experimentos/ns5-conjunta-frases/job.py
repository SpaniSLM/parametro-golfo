"""Interpolación de cortes y memoria de frases sobre moe128g-ns5-memoria-conjunta (Neorichi, PR #285/#286).

No entrena ni ajusta nada. Receta fijada antes de puntuar, sin elegir nada con el examen:
- Red, compuerta y tablas de n-gramas de cada corte: las publicadas de moe128g-ns5-memoria-conjunta, sin cambios.
- Solo en ck_100: los parámetros entrenados (red y compuerta) pasan a ser 0,8·W(ck_100) + 0,2·W(ck_075)
  (interpolación de cortes de Baciyelmo, fj-blanco, PR #254; es lo mismo que hace la PR #287). Los búferes y las
  tablas son los de ck_100.
- En todos los cortes: a la salida se aplica la memoria de frases de Baciyelmo v2 (fj-blanco, PR #264/#265), con su
  índice publicado de ese corte y su código, sin cambios (corrección BPE, diccionario, filtro de frases y mezcla
  bayesiana).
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
CONJ = ("neorichi/minigolfo-moe128g-ns5-memoria-conjunta-s101", "44546f16ef2664582599a01b0c390b3bc9e58897")
CONJ_CODE_SHA = "9d2e1c4e34b3b51a3b02d75178c9ac00ad98a11e41899af65b1954c1b6bab2d3"
CONJ_SHA = {  # model.safetensors de los cortes que se usan con huella fijada (los demás se registran)
    "ck_100": "fbd4533b246701af304c4036802c524bb8e598e3444d513191b0f40a219ae2bc",
    "ck_075": "429f249eb6cb33f9651a45a758637cce11085d4a65aab6efbf51cb9d1130ad27",
    "ck_050": "407eceb65a1bc4a715fbbfc8673bd7bb091c31872f0abbb6d9d77e8ab049f581",
    "ck_025": "0dba956abf570803d204ded077424be0d546ab4c49a897dc9e924d102742db09",
    "ck_010": "2b266501499118085ac3c38d2425f8453705c41e04d95e8ffe9d6ba915f5c1b7",
}
BV2 = ("fj-blanco/baciyelmo-v2", "65001e7060dc4255c281f3dfadb1f6f6592c1c2c")
BV2_CODE_SHA = "9cffa14b14dbd00f9f1467a19425f8704700f24f438b550f0ddd213f94f806f1"
BV2_MEM = "model-00002-of-00002.safetensors"
BV2_MEM_SHA = {
    "ck_010": "e8f9f6dae0f96125cbae89cca51d85d7240ba92ddca0dca56e68c603b0f4bc01",
    "ck_025": "673fe20124ac1c94b3273e04184b8157d4ae33486485509cd9c07823b752f516",
    "ck_050": "5a94e824fda14be3ce68a5d071f8730dcecc0dfba3a8ad511bc05ec385683e51",
    "ck_075": "a0fe077e47421213ab1e3f898c9ae06fe29b4ffdf98fd419a73b2258b9372fa9",
    "ck_100": "a0fe077e47421213ab1e3f898c9ae06fe29b4ffdf98fd419a73b2258b9372fa9",
}
TOKEN_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
ALPHA = 0.8
NO_CFG = ("architectures", "auto_map", "model_type", "transformers_version", "dtype")
CUTS = os.environ.get("CUTS", "ck_100").split(",")
UPLOAD = os.environ.get("UPLOAD_REPO", "")
DRY = os.environ.get("DRY_EVAL", "0") == "1"
ONLY_CODE = os.environ.get("ONLY_CODE", "0") == "1"  # prueba local: solo monta y carga el código
DEADLINE = float(os.environ.get("DEADLINE_MIN", "55")) * 60

# Bloque propio que se añade al final del código: une la red con memoria conjunta y la memoria de frases.
ADDON = r'''

# =====================================================================================================
# Unión de moe128-memoria-conjunta (arriba, sin cambios) con la memoria de frases de Baciyelmo v2 (bloque
# anterior, copiado sin cambios de modeling_baciyelmo_real.py). Código nuevo: solo estas dos clases.
# La memoria de frases recibe la distribución que ya da el modelo de arriba y solo usa ids[..t].
# =====================================================================================================
class W7NGJFrasesConfig(Gen27W7NGJConfig):
    model_type = "gen27_w7_golfo_ngj_frases"

    def __init__(self, br_records: int = 0, br_edges: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.br_records = br_records
        self.br_edges = br_edges


class W7NGJFrasesForCausalLM(Gen27W7NGJForCausalLM):
    config_class = W7NGJFrasesConfig

    def __init__(self, config):
        super().__init__(config)
        v = config.vocab_size
        self.register_buffer("br_index", torch.empty(config.br_records, dtype=torch.int64))
        self.register_buffer("br_edges", torch.empty(config.br_edges, dtype=torch.int64))
        self.register_buffer("br_bpe", torch.empty((v, (v + 7) // 8), dtype=torch.uint8))
        self.register_buffer("br_flags", torch.empty((3, v), dtype=torch.uint8))
        self._readonly = None

    def memory(self):
        # Igual que BaciyelmoRealForCausalLM.memory: copias de constantes del checkpoint, nada del texto.
        if self._readonly is None or self._readonly[1][0].device != self.br_bpe.device:
            raw = np.unpackbits(self.br_bpe.cpu().numpy(), axis=1, count=self.config.vocab_size).view(np.bool_)
            safe = torch.from_numpy(raw).to(self.br_bpe.device)
            apo, letters, more = self.br_flags.cpu().numpy().astype(bool)
            lex = Continuations.__new__(Continuations)
            lex.letters, lex.more = letters, more
            lex.edges = self.br_edges.cpu().numpy()
            table = self.br_index.cpu().numpy().view(np.uint64)
            self._readonly = (table, (safe, apo, lex))
        return self._readonly

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, frases: bool = True, **_):
        lp = super().forward(input_ids).logits
        if frases:
            probs = real_probs(lp.exp(), input_ids, *self.memory())
            lp = probs.clamp_min(1e-30).log()
            lp = lp - lp.logsumexp(-1, keepdim=True)
        loss = None
        if labels is not None:
            loss = F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp)


W7NGJFrasesConfig.register_for_auto_class()
W7NGJFrasesForCausalLM.register_for_auto_class("AutoModelForCausalLM")
'''

README = """---
license: apache-2.0
language: [es, ca, gl, eu]
---
# minigolfo · moe128g-ns5-memoria-conjunta + interpolación de cortes + memoria de frases (semilla 101)

Cortes para el Minigolfo de [cervanteslabs/parametro-golfo](https://github.com/cervanteslabs/parametro-golfo).
No se ha entrenado ni ajustado nada. Se cargan con `trust_remote_code=True`.

- Red, compuerta y tablas de n-gramas: las de
  [moe128g-ns5-memoria-conjunta](https://huggingface.co/neorichi/minigolfo-moe128g-ns5-memoria-conjunta-s101)
  (Neorichi, PR #285/#286; memoria conjunta de pablosanchezcontento-afk, PR #267/#268), sin cambios.
- Solo en `ck_100`: los parámetros entrenados son 0,8·W(ck_100) + 0,2·W(ck_075) (idea de fj-blanco, PR #254;
  equivale a la PR #287 de Neorichi).
- Memoria de frases: índice y código de [Baciyelmo v2](https://huggingface.co/fj-blanco/baciyelmo-v2)
  (fj-blanco, PR #264/#265), sin cambios, aplicada a la salida.
- El examen no se ha usado para ajustar ni para elegir nada.
- Desarrollo asistido por IA.
"""

NOTICE = """minigolfo-ns5-conjunta-frases: apilado sin entrenamiento sobre pesos y código de terceros (Apache License 2.0).

Esta obra deriva de:
1. moe128g-ns5-memoria-conjunta, de Neorichi (PR #285/#286 de cervanteslabs/parametro-golfo): red entrenada desde
   cero junto a una memoria de conteos de n-gramas, con 5 iteraciones de Newton-Schulz en los expertos.
   Pesos: https://huggingface.co/neorichi/minigolfo-moe128g-ns5-memoria-conjunta-s101
   (revisión 44546f16ef2664582599a01b0c390b3bc9e58897)
2. moe128-memoria-conjunta, de pablosanchezcontento-afk (PR #267/#268): la memoria conjunta, su compuerta, sus
   tablas y su código. moe128-sobre-alberti-v4, de Neorichi (PR #212), y alberti-v4, de Iznardo (PR #193), en los que
   se basa la red.
3. Baciyelmo v2, de fj-blanco (PR #264/#265): índice de frases (tensores br_*) y código de la memoria de frases.
   Pesos: https://huggingface.co/fj-blanco/baciyelmo-v2 (revisión 65001e7060dc4255c281f3dfadb1f6f6592c1c2c)
4. Baciyelmo, de fj-blanco (PR #253/#254): idea de interpolar los dos últimos cortes.
5. Mega-Fusion NS5, de EduardGilM (PR #275/#276): primera combinación publicada de memoria de n-gramas, memoria de
   frases e interpolación de cortes (sobre otra red). La PR #287 de Neorichi interpola estos mismos cortes.

Qué se ha cambiado:
- modeling_w7ngjf.py = modeling_w7ngj.py de moe128-memoria-conjunta (el mismo fichero en la PR #285), sin cambios salvo un
  comentario acortado, + el bloque de la memoria de frases de
  modeling_baciyelmo_real.py de Baciyelmo v2, sin cambios + dos clases nuevas que los unen.
- model.safetensors = tensores de moe128g-ns5-memoria-conjunta (parámetros interpolados con ck_075 solo en ck_100)
  + tensores br_* de Baciyelmo v2 del mismo corte.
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


def build_code():
    """modeling_w7ngjf.py = código de #267 (verificado) + memoria de frases de Baciyelmo v2 (verificada) + ADDON."""
    base = get(CONJ, "ck_100/modeling_w7ngj.py")
    assert sha(base) == CONJ_CODE_SHA, "modeling_w7ngj.py distinto del revisado"
    bv2 = get(BV2, "ck_100/modeling_baciyelmo_real.py")
    assert sha(bv2) == BV2_CODE_SHA, "modeling_baciyelmo_real.py distinto del revisado"
    txt = bv2.read_text(encoding="utf-8")
    a = txt.index("\nVOCAB = 16384\n")
    b = txt.index("\nclass BaciyelmoRealForCausalLM(")
    frases = txt[a:b]
    for name in ("def marks(", "def match(", "def tracker(", "def bayes(", "class Continuations:", "def support_device(",
                 "def real_probs("):
        assert frases.count(name) == 1, name
    cab = ("\n\n# =====================================================================================================\n"
           "# Memoria de frases de Baciyelmo v2, de fj-blanco (PR #264/#265 de cervanteslabs/parametro-golfo, Apache-2.0).\n"
           "# Bloque copiado sin cambios de modeling_baciyelmo_real.py (SHA-256 " + BV2_CODE_SHA[:16] + "…).\n"
           "# =====================================================================================================\n"
           "import numpy as np\n")
    code = W / "code"
    code.mkdir(exist_ok=True)
    out = code / "modeling_w7ngjf.py"
    red, n = re.subn(r"(# Arm B) \([^)\n]*\)", r"\1", base.read_text(encoding="utf-8"))  # solo se acorta un comentario
    assert n == 1, n
    out.write_text(red + cab + frases + ADDON, encoding="utf-8")
    sys.path.insert(0, str(code))
    import modeling_w7ngjf
    log("código montado:", out.stat().st_size, "bytes, sha", sha(out)[:16])
    return modeling_w7ngjf, out


def param_names(M, cfg):
    """Nombres de los parámetros entrenados (sin búferes), sin reservar memoria."""
    import torch
    try:
        with torch.device("meta"):
            m = M.W7NGJFrasesForCausalLM(M.W7NGJFrasesConfig(**cfg))
    except Exception as e:  # si el constructor no admite tensores meta, se instancia de verdad en CPU
        log("  aviso: sin meta,", repr(e)[:200])
        m = M.W7NGJFrasesForCausalLM(M.W7NGJFrasesConfig(**cfg))
    return {k for k, _ in m.named_parameters()}, {k: (tuple(v.shape), v.dtype) for k, v in m.state_dict().items()}


def pack(M, modeling, cut):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    out = W / "run" / cut
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    p = get(CONJ, f"{cut}/model.safetensors")
    got = sha(p)
    assert CONJ_SHA.get(cut, got) == got, (cut, got)
    sd = load_file(str(p))
    p.unlink()
    cfg = json.loads(get(CONJ, f"{cut}/config.json").read_text(encoding="utf-8"))
    extra = {"sha_red": got}
    mem = get(BV2, f"{cut}/{BV2_MEM}")
    got_m = sha(mem)
    assert got_m == BV2_MEM_SHA[cut], (cut, got_m)
    br = load_file(str(mem))
    mem.unlink()
    assert sorted(br) == ["br_bpe", "br_edges", "br_flags", "br_index"], sorted(br)
    cfg.update(
        model_type="gen27_w7_golfo_ngj_frases",
        architectures=["W7NGJFrasesForCausalLM"],
        auto_map={"AutoConfig": "modeling_w7ngjf.W7NGJFrasesConfig",
                  "AutoModelForCausalLM": "modeling_w7ngjf.W7NGJFrasesForCausalLM"},
        br_records=int(br["br_index"].numel()), br_edges=int(br["br_edges"].numel()),
        origen_red={"repo": CONJ[0], "revision": CONJ[1], "sha256": got},
        origen_frases={"repo": BV2[0], "revision": BV2[1], "sha256": got_m},
    )
    params, forma = param_names(M, {k: v for k, v in cfg.items() if k not in NO_CFG})
    if cut == "ck_100":
        q = get(CONJ, "ck_075/model.safetensors")
        got_q = sha(q)
        assert got_q == CONJ_SHA["ck_075"], got_q
        n = 0
        with safe_open(str(q), "pt") as f:
            assert set(f.keys()) == set(sd), "ck_075 y ck_100 no tienen los mismos tensores"
            for k in sorted(params):
                t = f.get_tensor(k)
                assert t.dtype == torch.float32 and sd[k].dtype == torch.float32 and t.shape == sd[k].shape, k
                sd[k] = (ALPHA * sd[k].double() + (1 - ALPHA) * t.double()).float()
                n += t.numel()
        q.unlink()
        log(f"  interpolados {len(params)} tensores, {n} parámetros")
        cfg["interpolacion_cortes"] = {"ck_100": ALPHA, "ck_075": round(1 - ALPHA, 6)}
        extra.update(sha_red_075=got_q, parametros_interpolados=n)
    assert not set(sd) & set(br)
    sd.update(br)
    assert set(sd) == set(forma), (sorted(set(sd) ^ set(forma))[:10])
    for k, (shape, dtype) in forma.items():
        assert tuple(sd[k].shape) == shape and sd[k].dtype == dtype, (k, sd[k].shape, shape, sd[k].dtype, dtype)
    assert params <= set(sd)
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    extra.update(elementos=sum(v.numel() for v in sd.values()), parametros=sum(sd[k].numel() for k in params))
    del sd, br
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(modeling, out / "modeling_w7ngjf.py")
    tok = get(CONJ, f"{cut}/tokenizer.json")
    assert sha(tok) == TOKEN_SHA
    shutil.copyfile(tok, out / "tokenizer.json")
    shutil.copyfile(get(CONJ, f"{cut}/tokenizer_config.json"), out / "tokenizer_config.json")
    extra["sha_empaquetado"] = sha(out / "model.safetensors")
    log("  empaquetado", cut, json.dumps(extra))
    return out, extra


def filas(n):
    """Las n primeras filas del dataset oficial (solo para una comprobación; se declaran)."""
    import numpy as np
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(get(DATA, "data/train-00000-of-00004.parquet", "dataset"))
    t = next(pf.iter_batches(batch_size=n, columns=["tokens"]))
    return np.asarray(t.to_pydict()["tokens"], dtype=np.int64)[:n]


def check(out, x_train):
    """Carga estricta; normalización y causalidad con tokens aleatorios; la memoria de frases reconoce filas vistas."""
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
        a = m(input_ids=x.to(dev)).logits.double()
        b = m(input_ids=y.to(dev)).logits.double()
        res.update(
            forma=list(a.shape), finito=bool(torch.isfinite(a).all()),
            suma1=(a.exp().sum(-1) - 1).abs().max().item(),
            causal=(a[:, :600].exp() - b[:, :600].exp()).abs().max().item(),
            despues=(a[:, 600:].exp() - b[:, 600:].exp()).abs().max().item(),
        )
        del a, b
        nll = {True: [], False: []}
        for row in x_train:
            ids = torch.from_numpy(row[None, :1000]).to(dev)
            tgt = torch.from_numpy(row[None, 1:1001]).to(dev)
            for fr in (False, True):
                lp = m(input_ids=ids, frases=fr).logits
                nll[fr].append(-lp.gather(-1, tgt[..., None]).mean().item())
                res.setdefault("suma1_fila", 0.0)
                res["suma1_fila"] = max(res["suma1_fila"], (lp.double().exp().sum(-1) - 1).abs().max().item())
        res.update(nll_sin_frases=nll[False], nll_con_frases=nll[True])
    log("comprobaciones", json.dumps(res))
    assert res["forma"] == [1, 1000, 16384] and res["finito"], res
    assert res["suma1"] < 1e-4 and res["suma1_fila"] < 1e-4 and res["causal"] < 1e-5 and res["despues"] > 1e-3, res
    assert all(c < s for c, s in zip(nll[True], nll[False])), "la memoria de frases no mejora filas que ha visto"
    if dev == "cuda":
        log("  VRAM máx GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    del m
    if dev == "cuda":
        torch.cuda.empty_cache()
    return res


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


def main():
    repo = setup()
    M, modeling = build_code()
    if ONLY_CODE:
        cfg = json.loads(get(CONJ, "ck_100/config.json").read_text(encoding="utf-8"))
        cfg = {k: v for k, v in cfg.items() if k not in NO_CFG}
        params, forma = param_names(M, dict(cfg, br_records=10, br_edges=7))
        log("prueba local: parámetros", len(params), "tensores", len(forma),
            "ng_/br_ en parámetros:", sorted(k for k in params if k.startswith(("ng_", "br_"))),
            "búferes:", sorted(k for k in forma if k not in params and not k.startswith("ng_"))[:20])
        return
    if UPLOAD:  # falla pronto si no se puede escribir
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(UPLOAD, repo_type="model", private=True, exist_ok=True)
        for name, txt in (("README.md", README), ("NOTICE", NOTICE)):
            api.upload_file(path_or_fileobj=txt.encode("utf-8"), path_in_repo=name, repo_id=UPLOAD,
                            commit_message="Documentación y atribución")
        log("repo de destino listo:", UPLOAD)
    cfg0 = json.loads(get(CONJ, "ck_100/config.json").read_text(encoding="utf-8"))
    p0, f0 = param_names(M, dict({k: v for k, v in cfg0.items() if k not in NO_CFG}, br_records=10, br_edges=7))
    assert len(f0) == 492 and not [k for k in p0 if k.startswith("br_")], (len(p0), len(f0))
    log("constructor comprobado:", len(p0), "parámetros,", len(f0), "tensores")
    x_train = filas(2)
    assert x_train.shape == (2, 1001), x_train.shape
    resumen, fallos = {}, []
    salida = W / "eval"
    for cut in CUTS:
        if time.time() - T0 > DEADLINE - 25 * 60 and resumen:
            log("sin tiempo para", cut)
            break
        log("=====", cut)
        out, extra = pack(M, modeling, cut)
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
