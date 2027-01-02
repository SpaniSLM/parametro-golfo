"""Apilado sin entrenar sobre los pesos públicos de moe128g-ns5 (Neorichi, PR #251).

1. Memoria de conteos de n-gramas 3-7 de moe128-memoria (pablosanchezcontento-afk, PR #246): se reutilizan
   sus tablas (solo dependen de los datos) y se reajusta su compuerta de 4.744 parámetros sobre la red ns5,
   en las mismas filas de entreno que usó #246 (ninguna está en las tablas).
2. Posterior causal por ventana sobre seis escalas de la compuerta (idea de Baciyelmo, fj-blanco, PR #253/#254;
   implementación propia).
3. En ck_100, interpolación 0,8·W100 + 0,2·W75 de los parámetros de la red (idea de #254).

Reglas fijadas antes de mirar el examen, decididas solo con filas de entreno (499.200-499.999):
- la interpolación se usa si baja la nll de la red sola en esas filas;
- el posterior se usa si baja la nll de la mezcla en esas filas.
El examen solo se usa para puntuar la receta ya fijada. No necesita credenciales.
"""
import base64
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
DEADLINE = float(os.environ.get("DEADLINE_MIN", "70")) * 60
W = Path(os.environ.get("WORK", "/w"))
NS5 = ("neorichi/minigolfo-moe128g-ns5-s101", "699d9dd4a6699388df67ae36bd19115ffc4e64c7")
MEM = ("Pablosc528/minigolfo-moe128-memoria-s101", "e735b776d6123bafcce1345a527b55a61cc06d40")
DATA = ("rubenfb23/parametro-golfo-train", "afaac338583a34e7437504a26f2bfb12f7424285")
REPO_SHA = "b45d95879006522b8662e36d9284fd56b4f3bf5f"
ORDERS = [3, 4, 5, 6, 7]
ITERS = 250
BATCH = int(os.environ.get("ROW_BATCH", "4"))
CUTS = os.environ.get("CUTS", "ck_100,ck_075,ck_050,ck_025,ck_010").split(",")
MAX_FIT = int(os.environ.get("MAX_FIT_ROWS", "0"))
DRY = os.environ.get("DRY_EVAL", "0") == "1"
DEV = None
UPLOAD = os.environ.get("UPLOAD_REPO", "")          # repo de modelos de HF donde subir los cortes (vacío: no sube)
UPLOAD_DRY = os.environ.get("UPLOAD_DRY", "0") == "1"  # prueba: sube todo menos model.safetensors
FUSE = os.environ.get("FUSE", "")                    # "1"/"0": decisión de interpolar ya tomada; vacío: se mide
POSTERIOR = os.environ.get("POSTERIOR", "")          # "1"/"0": decisión ya tomada; vacío: se mide en ck_100
SHA_BASE = "0139150c95888328bb75e494a503aa5a561277b6416630e1d15834ce37a13c37"
SHA_ADDON = "1659006d78d144e43499faa99daf6092c9a829b08c86fa3fecc9c277f475d8d3"

POST = r'''

# =====================================================================================================
# Posterior causal por ventana sobre seis escalas de la compuerta de la memoria.
# Idea de Baciyelmo (fj-blanco, PR #253/#254 de cervanteslabs/parametro-golfo); implementación propia.
# Para cada escala r, q_r = (c·p_red + r·a) / (c + r·(1 - c)), con a la aportación de los conteos (suma 1 - c).
# El peso de cada escala en t solo depende de lo que cada una asignó a ids[1..t]. Se reinicia en cada ventana.
# =====================================================================================================
_NGP_ODDS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0)
_NGP_PRIOR = (0.1, 0.5, 0.1, 0.1, 0.1, 0.1)


def ngp_weights(ids, coef, pn, pc):
    """coef [b,t]; pn y pc [b,t-1]: probabilidad que la red y la memoria dieron a ids[:,1:]. Pesos red/memoria [b,t]."""
    c = coef.double().clamp(0, 1)[..., None]
    lv = c.new_tensor(_NGP_ODDS)
    den = (c + (1 - c) * lv).clamp_min(1e-100)
    a = c / den
    a[..., 0] = 1.0
    b = lv / den
    y = ids[:, 1:]
    sc = (a[:, :-1] * pn.double()[..., None] + b[:, :-1] * pc.double()[..., None]).clamp_min(1e-100).log()
    r = (sc - sc[..., 1:2]) * (y >= 2)[..., None]  # BOS y EOS no actualizan
    past = F.pad(r.cumsum(1), (0, 0, 1, 0))
    post = (c.new_tensor(_NGP_PRIOR).log() + past).softmax(-1)
    return (post * a).sum(-1).float(), (post * b).sum(-1).float()


def _ngram_mix_post(self, ids, logp, hs=None):
    b, t, V = logp.shape
    p = logp.exp()
    ctxs = self.ng_context(ids)
    ent = -(p * logp).sum(-1)
    lmax = logp.amax(-1)
    w = self.ng_weights(ctxs, ent, lmax, hs)
    coef = w[..., 0]
    for i, (h, f, B, S) in enumerate(ctxs):
        coef = coef + w[..., 1 + i] * (1.0 - S / B)
    add = torch.zeros_like(p)
    flat = add.view(b * t, V)
    for i, (o, (h, f, B, S)) in enumerate(zip(self.ng_orders, ctxs)):
        pk, pa = getattr(self, f"ng_pk{o}"), getattr(self, f"ng_pa{o}")
        lo = torch.searchsorted(pk, h)
        hi = torch.searchsorted(pk, h | _NG_LOW, right=True)
        n = torch.where(f, hi - lo, 0).flatten()
        tot = int(n.sum())
        if tot == 0:
            continue
        rows = torch.repeat_interleave(torch.arange(b * t, device=ids.device), n)
        start = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
        idx = lo.flatten()[rows] + (torch.arange(tot, device=ids.device) - start)
        tok = pk[idx] & _NG_LOW
        val = pa[idx].float() * (w[..., 1 + i] / B).flatten()[rows]
        flat.index_put_((rows, tok), val, accumulate=True)
    if getattr(self.config, "ng_posterior", False) and t > 1:
        y = ids[:, 1:, None]
        nw, mw = ngp_weights(ids, coef, p[:, :-1].gather(-1, y)[..., 0], add[:, :-1].gather(-1, y)[..., 0])
        out = p * nw[..., None] + add * mw[..., None]
    else:
        out = p * coef[..., None] + add
    return out.clamp_min(1e-30).log()


Gen27W7NGForCausalLM._ngram_mix = _ngram_mix_post
'''


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sh(*cmd, **kw):
    log("$", " ".join(str(c) for c in cmd)[:300])
    env = {k: v for k, v in os.environ.items() if "TOKEN" not in k.upper() and k not in ("JOB_B64", "GATES_IN_B64")}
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


def tokens():
    import numpy as np
    import pyarrow.parquet as pq
    out = W / "tokens.npy"
    if not out.exists():
        t = pq.read_table(get(DATA, "data/train-00000-of-00004.parquet", "dataset"), columns=["tokens"])
        a = t.column("tokens").combine_chunks().flatten().to_numpy().astype(np.uint16).reshape(-1, 1001)
        assert a.shape[0] >= 500_000, a.shape
        np.save(out, a[:500_000])
    return np.load(out, mmap_mode="r")


def ck_dir(src, cut, files):
    d = None
    for f in files:
        d = get(src, f"{cut}/{f}").parent
    return d


def build_code(ns5_ck, mem_ck):
    """modeling_w7ng.py = modeling_w7.py de ns5 (salvo un comentario) + memoria de #246 + posterior."""
    base = (ns5_ck / "modeling_w7.py").read_text(encoding="utf-8")
    ng = (mem_ck / "modeling_w7ng.py").read_text(encoding="utf-8")
    assert ng.startswith(base), "el modeling_w7.py de ns5 no es el prefijo del de #246"
    addon = ng[len(base):]
    assert hashlib.sha256(base.encode()).hexdigest() == SHA_BASE, "modeling_w7.py distinto del revisado"
    assert hashlib.sha256(addon.encode()).hexdigest() == SHA_ADDON, "memoria de #246 distinta de la revisada"
    log("código de terceros verificado por huella")
    code = W / "code"
    code.mkdir(exist_ok=True)
    base, n = re.subn(r"(# Arm B) \([^)\n]*\)", r"\1", base)  # solo se acorta un comentario de la red
    assert n == 1
    texto = base + addon + POST
    (code / "modeling_w7ng.py").write_text(texto, encoding="utf-8")
    sys.path.insert(0, str(code))
    import modeling_w7ng
    return modeling_w7ng, code / "modeling_w7ng.py"


def load_net(Wm, ck, sd=None):
    from safetensors.torch import load_file
    cfg = json.load(open(ck / "config.json", encoding="utf-8"))
    for k in ("auto_map", "architectures", "model_type", "transformers_version", "dtype"):
        cfg.pop(k, None)
    m = Wm.Gen27W7ForCausalLM(Wm.Gen27W7Config(**cfg))
    sd = sd if sd is not None else load_file(str(ck / "model.safetensors"))
    r = m.load_state_dict(sd, strict=False)
    assert not r.unexpected_keys, r.unexpected_keys
    falta = [k for k in r.missing_keys if k not in ("cos", "sin", "tri", "dist_buckets", "router_bias_init")]
    assert not falta, falta
    return m


def features(Wm, m, x):
    """Salidas de la red sin gradiente en filas de entreno: log p del objetivo, entropía, log p máximo y estado."""
    import torch
    m = m.to(DEV).eval()
    lp, ent, lmax, hs = [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, x.size(0), BATCH):
            ids = x[i:i + BATCH].to(DEV)
            lo, xf, mix = Wm.w7_dist_full(m, ids[:, :-1])
            if i == 0:
                ref = m(ids[:1, :-1]).logits
                log("  dif con forward original", float((ref - lo[:1]).abs().max()))
            lo = lo.float()
            lp.append(lo.gather(-1, ids[:, 1:, None])[..., 0])
            ent.append(-(lo.exp() * lo).sum(-1))
            lmax.append(lo.amax(-1))
            hs.append(torch.cat([Wm.rms_norm_ng(xf.float()), mix.float()], -1).half())
    f = dict(lp=torch.cat(lp), ent=torch.cat(ent), lmax=torch.cat(lmax), hs=torch.cat(hs))
    dt = time.time() - t0
    log(f"  red: {x.size(0)} filas en {dt:.0f}s ({x.size(0) * 1000 / dt:.0f} tok/s) nll {-f['lp'].mean().item():.5f}")
    m.cpu()
    torch.cuda.empty_cache()
    return f


def load_tables(path):
    from safetensors import safe_open
    bufs = {}
    with safe_open(str(path), framework="pt") as f:
        for k in f.keys():
            if k.startswith("ng_") and k[3:5] in ("ck", "cb", "cs", "pk", "pa"):
                bufs[k] = f.get_tensor(k)
    sizes = {str(o): [bufs[f"ng_ck{o}"].numel(), bufs[f"ng_pk{o}"].numel()] for o in ORDERS}
    return bufs, sizes


def make_gate(Wm, bufs, hdim):
    import torch

    class Gate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ng_orders = list(ORDERS)
            for k, v in bufs.items():
                self.register_buffer(k, v, persistent=False)
            self.ng_g1 = torch.nn.Linear(3 * len(ORDERS) + 3, 64)
            self.ng_g2 = torch.nn.Linear(64, 1 + len(ORDERS))
            self.ng_gh = torch.nn.Linear(hdim, 1 + len(ORDERS), bias=False)
            with torch.no_grad():
                self.ng_g2.weight.zero_()
                self.ng_g2.bias.fill_(-2.0)
                self.ng_g2.bias[0] = 2.0
                self.ng_gh.weight.zero_()

    Gate.ng_context = Wm.Gen27W7NGForCausalLM.ng_context
    Gate.ng_weights = Wm.Gen27W7NGForCausalLM.ng_weights
    torch.manual_seed(0)
    return Gate().to(DEV)


def fit_gate(Wm, bufs, x, f, prueba=False):
    """Ajusta la compuerta como ngram_empaqueta_w7.py de #246 (Adam 3e-3, lote completo), en GPU."""
    import torch
    g = make_gate(Wm, bufs, f["hs"].shape[-1])
    x = x.to(DEV)
    ids, y = x[:, :-1], x[:, 1:]
    n = x.size(0)
    with torch.no_grad():
        ctxs = g.ng_context(ids)
        qs = []
        for o, (h, fl, B, S) in zip(ORDERS, ctxs):
            pk, pa = getattr(g, f"ng_pk{o}"), getattr(g, f"ng_pa{o}")
            key = h | y
            i = torch.searchsorted(pk, key)
            ic = i.clamp_max(pk.numel() - 1)
            ok = (i < pk.numel()) & (pk[ic] == key) & fl
            qs.append(torch.where(ok, pa[ic].float() / B, torch.zeros_like(B)))
        q = torch.stack(qs, -1)
        miss = torch.stack([1.0 - S / B for h, fl, B, S in ctxs], -1)
        pnet = f["lp"].exp()

    def pesos(sl):
        return g.ng_weights([(h[sl], fl[sl], B[sl], S[sl]) for h, fl, B, S in ctxs], f["ent"][sl], f["lmax"][sl],
                            f["hs"][sl])

    def partes(sl):
        w = pesos(sl)
        return w[..., 0] + (w[..., 1:] * miss[sl]).sum(-1), (w[..., 1:] * q[sl]).sum(-1)

    def nll(sl):
        coef, pc = partes(sl)
        return -(pnet[sl] * coef + pc).clamp_min(1e-30).log().mean()

    params = list(g.ng_g1.parameters()) + list(g.ng_g2.parameters()) + list(g.ng_gh.parameters())
    init = [p.detach().clone() for p in params]
    res = {}
    cut = int(n * 0.75)
    for fase, sl in ((("prueba", slice(0, cut)),) if prueba else ()) + (("final", slice(0, n)),):
        with torch.no_grad():
            for p, p0 in zip(params, init):
                p.copy_(p0)
        opt = torch.optim.Adam(params, lr=3e-3)
        for _ in range(ITERS):
            opt.zero_grad()
            l = nll(sl)
            l.backward()
            opt.step()
        with torch.no_grad():
            if fase == "prueba":
                ho = slice(cut, n)
                coef, pc = partes(ho)
                nw, mw = Wm.ngp_weights(x[ho, :1000], coef, pnet[ho, :-1], pc[:, :-1])
                res["prueba_nll_red"] = -f["lp"][ho].mean().item()
                res["prueba_nll_mezcla"] = nll(ho).item()
                res["prueba_nll_posterior"] = -(pnet[ho] * nw + pc * mw).clamp_min(1e-30).log().mean().item()
    with torch.no_grad():
        coef, pc = partes(slice(0, n))
        nw, mw = Wm.ngp_weights(x[:, :1000], coef, pnet[:, :-1], pc[:, :-1])
        ppost = (pnet * nw + pc * mw).clamp_min(1e-30)
        res.update(nll_red=-f["lp"].mean().item(), nll_mezcla=nll(slice(0, n)).item(),
                   nll_posterior=-ppost.log().mean().item(), filas=int(n),
                   nll_posterior_fila=(-ppost.log().mean(-1))[:2].tolist(),
                   nll_mezcla_fila=(-(pnet * coef + pc).clamp_min(1e-30).log().mean(-1))[:2].tolist())
    gate = {k: v.detach().float().cpu().contiguous() for k, v in g.state_dict().items()}
    del g
    torch.cuda.empty_cache()
    return gate, res


def pack(out, ns5_ck, sd, bufs, sizes, gate, modeling, filas, posterior, extra):
    from safetensors.torch import save_file
    out.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(ns5_ck / name, out / name)
    shutil.copy2(modeling, out / "modeling_w7ng.py")
    full = dict(sd)
    full.update(bufs)
    full.update(gate)
    save_file({k: v.contiguous() for k, v in full.items()}, str(out / "model.safetensors"), metadata={"format": "pt"})
    cfg = json.load(open(ns5_ck / "config.json", encoding="utf-8"))
    cfg.update(ngram_cmin=3, ngram_cmax=7, ngram_sizes=sizes, ngram_gate_hidden=64, ngram_gate_state=True,
               ngram_filas_ajuste=filas, ng_posterior=bool(posterior), model_type="gen27_w7_golfo_ng",
               architectures=["Gen27W7NGForCausalLM"],
               auto_map={"AutoConfig": "modeling_w7ng.Gen27W7NGConfig",
                         "AutoModelForCausalLM": "modeling_w7ng.Gen27W7NGForCausalLM"}, **extra)
    json.dump(cfg, open(out / "config.json", "w", encoding="utf-8"), indent=2)


def check(out, x, res, posterior):
    """Paridad con la cuenta del ajuste (si se ajustó aquí), suma 1, lote y causalidad del checkpoint empaquetado."""
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(str(out), trust_remote_code=True, dtype=torch.float32).to(DEV).eval()
    ids = x[:2, :-1].to(DEV)
    y = x[:2, 1:].to(DEV)
    with torch.no_grad():
        a = m(ids[:1]).logits
        ab = m(ids).logits
        nl = [(-ab[i].gather(-1, y[i, :, None]).mean()).item() for i in range(2)]
        z = ids[:1].clone()
        z[0, 250] = (z[0, 250] + 7) % 16384
        c = m(z).logits
    # Las diferencias se miden en probabilidad: en log, las entradas pegadas al suelo de 1e-30 amplifican el ruido.
    pa, pab, pc = a[0].exp(), ab[0].exp(), c[0].exp()
    d = dict(nll_filas=nl, suma1=float(a.logsumexp(-1).abs().max()),
             lote=float((pab - pa).abs().max()), causal=float((pc[:250] - pa[:250]).abs().max()),
             despues=float((pc[250:] - pa[250:]).abs().max()),
             lote_log=float((ab[0] - a[0]).abs().max()), causal_log=float((c[0, :250] - a[0, :250]).abs().max()),
             lote_nll=abs(nl[0] - (-a[0].gather(-1, y[0, :, None]).mean()).item()))
    if res is not None:
        ref = res["nll_posterior_fila" if posterior else "nll_mezcla_fila"]
        d["paridad"] = max(abs(nl[i] - ref[i]) for i in range(2))
    log("  comprobaciones", json.dumps(d))
    if d["lote"] > 1e-3 or d["lote_nll"] > 1e-3:  # el examen usa lote 1: se avisa, no se aborta
        log("  AVISO: la salida depende del lote", d["lote"], d["lote_nll"])
    assert d.get("paridad", 0.0) < 2e-3 and d["suma1"] < 1e-4 and d["causal"] < 1e-5 and d["despues"] > 1e-3, d
    del m
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return d


README = """---
license: apache-2.0
language: [es, ca, gl, eu]
---
# minigolfo · ns5 + memoria de n-gramas + interpolación de cortes (semilla 101)

Cinco cortes (`ck_010` … `ck_100`) para el Minigolfo de [cervanteslabs/parametro-golfo](https://github.com/cervanteslabs/parametro-golfo).
No se ha entrenado ninguna red nueva. Se cargan con `trust_remote_code=True`.

- Red: pesos de [moe128g-ns5](https://huggingface.co/neorichi/minigolfo-moe128g-ns5-s101) (Neorichi, PR #251), sin tocar en
  `ck_010`–`ck_075`. En `ck_100` los parámetros aprendidos son 0,8·W(ck_100) + 0,2·W(ck_075) (idea de fj-blanco, PR #254).
- Memoria: tablas de conteos de n-gramas 3–7 de [moe128-memoria](https://huggingface.co/Pablosc528/minigolfo-moe128-memoria-s101)
  (pablosanchezcontento-afk, PR #246), sin cambios. Su compuerta de 4.744 parámetros se ha reajustado sobre esta red en las
  mismas filas de entreno que usó #246.
- El examen no se ha usado para ajustar ni para elegir nada.
- La misma combinación de red y memoria, sin la interpolación, la publicó antes Neorichi en la PR #255
  ([pesos](https://huggingface.co/neorichi/minigolfo-moe128g-ns5-memoria-s101)). Lo único que cambia aquí respecto a ella es `ck_100`.
- Código y registro de la ejecución: carpeta `experimentos/apilado-ns5/` de la PR de código enlazada en el envío.
- Desarrollo asistido por IA.
"""

NOTICE = """minigolfo-ns5-memoria: apilado sin entrenamiento sobre pesos y código de terceros (Apache License 2.0).

Esta obra deriva de:
1. moe128g-ns5, de Neorichi (PR #251 de cervanteslabs/parametro-golfo).
   Pesos: https://huggingface.co/neorichi/minigolfo-moe128g-ns5-s101 (revisión 699d9dd4a6699388df67ae36bd19115ffc4e64c7)
2. moe128-sobre-alberti-v4, de Neorichi (PR #212), y alberti-v4, de Iznardo (PR #193), en los que se basa ns5.
3. moe128-memoria, de pablosanchezcontento-afk (PR #246): tablas de conteos y código de la memoria.
   Pesos: https://huggingface.co/Pablosc528/minigolfo-moe128-memoria-s101 (revisión e735b776d6123bafcce1345a527b55a61cc06d40)
4. Baciyelmo, de fj-blanco (PR #253/#254): idea de interpolar los dos últimos cortes y del posterior por ventana.

Qué se ha cambiado:
- modeling_w7ng.py = modeling_w7.py de ns5 (idéntico salvo un comentario) + memoria de #246 byte a byte + un bloque final propio (posterior
  causal por ventana, desactivado en estos cortes con ng_posterior=false).
- model.safetensors = tensores de ns5 (interpolados con ck_075 solo en ck_100) + tablas de #246 + compuerta reajustada.
"""


def uploader():
    """Devuelve (subir(carpeta, corte) -> hilo, esperar(hilo)). Falla pronto si el repo no es escribible."""
    import threading
    if not UPLOAD:
        return (lambda out, cut: None), (lambda th: True), []
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(UPLOAD, repo_type="model", private=True, exist_ok=True)
    for name, txt in (("README.md", README), ("NOTICE", NOTICE)):
        api.upload_file(path_or_fileobj=txt.encode("utf-8"), path_in_repo=name, repo_id=UPLOAD, repo_type="model",
                        commit_message="Documentación y atribución")
    log("repo de destino listo:", UPLOAD)
    errores = []

    def subir(out, cut):
        def run():
            try:
                t0 = time.time()
                if not Path(out).is_dir():
                    log("  nada que subir en", out)
                    return
                api.upload_folder(folder_path=str(out), path_in_repo=cut, repo_id=UPLOAD, repo_type="model",
                                  commit_message=f"Corte {cut}",
                                  ignore_patterns=["model.safetensors"] if UPLOAD_DRY else None)
                log(f"  subido {cut} en {time.time() - t0:.0f}s")
            except Exception as e:
                errores.append((cut, repr(e)))
                log("ERROR al subir", cut, repr(e))
        th = threading.Thread(target=run, daemon=True)
        th.start()
        return th

    def esperar(th):
        if th is not None:
            th.join()
        return not errores

    return subir, esperar, errores


def evaluate(repo, run, salida, cut):
    t0 = time.time()
    sh(sys.executable, repo / "evals/bpb_heldout/tools/evaluar_ejecucion.py", run, "--salida", salida, "--cortes", cut,
       "--batch-size", "1", "--device", DEV, "--model-args-extra", "dtype=float32,trust_remote_code=True",
       *(["--dry-run"] if DRY else []), cwd=repo)
    out = {}
    if DRY:
        return {"segundos": 0}
    try:
        for p in sorted((salida / cut).rglob("results_*.json")):
            r = json.load(open(p, encoding="utf-8"))["results"]
            full = json.load(open(p, encoding="utf-8"))
            log("FILTRADO", cut, json.dumps({k: full.get(k) for k in ("results", "versions", "n-samples",
                                                                    "lm_eval_version", "transformers_version")}))
            for task, v in r.items():
                for lang in ("es", "ca", "gl", "eu"):
                    if task.endswith("_" + lang):
                        out[lang] = next(val for k, val in v.items() if k.startswith("bits_per_byte"))
        if len(out) == 4:
            out["ponderado"] = 0.4 * out["es"] + 0.2 * (out["ca"] + out["gl"] + out["eu"])
        for name in ("evolucion_bpb.json", "tabla_bpb.md"):
            if (salida / name).exists():
                log(name, (salida / name).read_text(encoding="utf-8")[:3000])
    except Exception as e:  # el resultado crudo ya está en el registro
        log("aviso: no se pudo resumir", repr(e))
    out["segundos"] = round(time.time() - t0)
    log("RESULTADO", run.name, cut, json.dumps(out))
    return out


def main():
    global DEV
    repo = setup()
    import numpy as np
    import torch
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    from safetensors.torch import load_file
    subir, esperar, errores = uploader()
    tok = tokens()
    summary = {"cortes": {}, "fuentes": {"ns5": NS5, "memoria": MEM, "datos": DATA, "repo": REPO_SHA}}
    if POSTERIOR:
        summary["posterior"] = POSTERIOR == "1"
    known = {}
    if os.environ.get("GATES_IN_B64"):
        z = np.load(io.BytesIO(base64.b64decode(os.environ["GATES_IN_B64"])))
        for name in z.files:
            c, k = name.split("/", 1)
            known.setdefault(c, {})[k] = torch.from_numpy(z[name])
        log("compuertas ya ajustadas:", sorted(known))
    gates = {}
    net_files = ("config.json", "modeling_w7.py", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
    mem_small = ("config.json", "modeling_w7ng.py")

    def rows(r0, r1):
        assert 0 <= r0 < r1 <= 500_000
        return torch.from_numpy(np.array(tok[r0:r1]).astype(np.int64))

    def vacia():
        if DEV == "cuda":
            torch.cuda.empty_cache()

    Wm, modeling = build_code(ck_dir(NS5, CUTS[0], net_files[:2]), ck_dir(MEM, CUTS[0], mem_small))
    tables_cache = {}
    per_cut = None
    for cut in CUTS:
        if per_cut and time.time() - T0 + per_cut > DEADLINE:
            log("Sin tiempo para", cut, "- se detiene aquí")
            break
        tc = time.time()
        log("=====", cut)
        ns5 = ck_dir(NS5, cut, net_files)
        memd = ck_dir(MEM, cut, mem_small)
        mcfg = json.load(open(memd / "config.json", encoding="utf-8"))
        r0, r1 = mcfg["ngram_filas_ajuste"]
        if MAX_FIT:
            r1 = min(r1, r0 + MAX_FIT)
        key = json.dumps(mcfg["ngram_sizes"], sort_keys=True)
        if key not in tables_cache:
            tables_cache.clear()
            tables_cache[key] = load_tables(get(MEM, f"{cut}/model.safetensors"))
        bufs, sizes = tables_cache[key]
        assert sizes == {k: list(v) for k, v in mcfg["ngram_sizes"].items()}, (sizes, mcfg["ngram_sizes"])
        x = rows(r0, r1)
        sd = load_file(str(ns5 / "model.safetensors"))
        info = {"filas_ajuste": [r0, r1], "sha_red": sha(ns5 / "model.safetensors")}
        hecho = cut in known  # compuerta ajustada y corte evaluado en una ejecución anterior
        extra, f, res = {}, None, None
        if cut == "ck_100":
            conocido = os.environ.get("NLL_RED_CK100")
            medir = FUSE == "" and not hecho
            assert not (hecho and FUSE == ""), "con la compuerta de ck_100 ya ajustada hay que fijar FUSE"
            if medir and not conocido:
                f = features(Wm, load_net(Wm, ns5, sd), x)
            usar = FUSE == "1"
            if FUSE != "0":
                ns5_75 = ck_dir(NS5, "ck_075", net_files)
                sd75 = load_file(str(ns5_75 / "model.safetensors"))
                names = {n for n, _ in load_net(Wm, ns5, sd).named_parameters()}
                fused = {k: (0.8 * v.float() + 0.2 * sd75[k].float()).to(v.dtype)
                         if k in names and v.is_floating_point() else v for k, v in sd.items()}
                del sd75
                if medir:
                    f2 = features(Wm, load_net(Wm, ns5, fused), x)
                    a = float(conocido) if conocido else -f["lp"].mean().item()
                    b = -f2["lp"].mean().item()
                    usar = b < a
                    log(f"interpolación 0,8/0,2: nll red {a:.5f} -> {b:.5f}; se usa: {usar}")
                    info.update(nll_red_sin_interpolar=a, nll_red_interpolada=b)
                    assert usar or f is not None, "sin interpolación hacen falta las salidas de la red original"
                    if usar:
                        f = f2
                    del f2
                if usar:
                    sd, extra = fused, {"interpolacion_cortes": {"ck_100": 0.8, "ck_075": 0.2}}
                del fused
            info["interpolacion"] = usar
        if hecho:
            gate = known[cut]
            posterior = summary.setdefault("posterior", False)
        else:
            if f is None:
                f = features(Wm, load_net(Wm, ns5, sd), x)
            gate, res = fit_gate(Wm, {k: v.to(DEV) for k, v in bufs.items()}, x, f, prueba=(cut == "ck_100"))
            del f
            vacia()
            if "posterior" not in summary:
                assert cut == "ck_100", "la decisión sobre el posterior se toma en ck_100 o se fija con POSTERIOR"
                summary["posterior"] = res["nll_posterior"] < res["nll_mezcla"]
                log(f"posterior: nll mezcla {res['nll_mezcla']:.5f} -> {res['nll_posterior']:.5f}; "
                    f"se usa: {summary['posterior']}")
            posterior = summary["posterior"]
            info["ajuste"] = res
            log("  ajuste", json.dumps({k: v for k, v in res.items() if not k.endswith("_fila")}))
        gates[cut] = gate
        buf = io.BytesIO()
        np.savez_compressed(buf, **{f"{cut}/{k}": v.numpy() for k, v in gate.items()})
        b64 = base64.b64encode(buf.getvalue()).decode()
        for i in range(0, len(b64), 4000):
            print("GATE_B64", cut, b64[i:i + 4000], flush=True)
        out = W / "run" / cut
        pack(out, ns5, sd, bufs, sizes, gate, modeling, [r0, r1], posterior, extra)
        del sd
        info["sha_empaquetado"] = sha(out / "model.safetensors")
        info["comprobaciones"] = check(out, x, res, posterior)
        th = subir(out, cut)
        n_err = len(errores)
        try:
            if not hecho:
                info["examen"] = evaluate(repo, W / "run", W / "eval", cut)
        finally:
            esperar(th)
        if not hecho:
            esperar(subir(W / "eval" / cut, f"eval/{cut}"))
        if len(errores) == n_err:  # si la subida falló se conserva el fichero y se sigue con el resto
            (out / "model.safetensors").unlink()
        info["subido"] = len(errores) == n_err
        summary["cortes"][cut] = info
        if not hecho:
            per_cut = time.time() - tc
        log("RESUMEN_PARCIAL", json.dumps(summary))
    buf = io.BytesIO()
    np.savez_compressed(buf, **{f"{c}/{k}": v.numpy() for c, g in gates.items() for k, v in g.items()})
    b64 = base64.b64encode(buf.getvalue()).decode()
    for i in range(0, len(b64), 4000):
        print("GATES_B64", b64[i:i + 4000], flush=True)
    log("RESUMEN_FINAL", json.dumps(summary))
    assert not errores, errores


if __name__ == "__main__":
    main()
