"""PILOTO de rutas de expertos sobre picaro-v7-2027 (ArthurOstapenko, PR #302/#303). No es un envío.

No entrena ni ajusta nada. Carga un corte intermedio publicado (ck_050 o ck_025, que son los de picaro-v6-s101) y mide,
SOLO en filas de entreno posteriores a ese corte (que ni la red ni sus tablas han visto) y nunca en el examen, si
promediar en probabilidad la salida normal con salidas que usan rutas de expertos distintas baja la pérdida.
"""
import hashlib
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

T0 = time.time()
W = Path(os.environ.get("WORK", "/w"))
DATA = ("rubenfb23/parametro-golfo-train", "afaac338583a34e7437504a26f2bfb12f7424285")
RED = ("Mindcraft/picaro-v7-2027", "14016daece2fd65bf761b5eea3a4c96fd7172659")
CODIGO = "modeling_picaro_v6_phrase.py"
CODIGO_SHA = "6ba47f12a505e5e5f399c81dbf982ca35a254f61a45a8df3e12841ecc7665415"
PESOS_SHA = {
    "ck_025": {"model-00001-of-00002.safetensors": "9ba02b7e0226d8e6e1417ebe50ba58e1b4c390c7225fb1078a0a8cfd648494cd",
               "model-00002-of-00002.safetensors": "17f7d674e1cb64b383ebd8a995dee57fcdc2313e5f03c5694e72b8403ec8c5db"},
    "ck_050": {"model-00001-of-00002.safetensors": "ba9840bfd19e50bed7120cab4441f0f1e207a4377d64c4581da6135021ca8d01",
               "model-00002-of-00002.safetensors": "1c8dcc3766f9284401a730629ea975771a9ee32f6e792c103df48198fdb53afe"},
}
# El corte ck_050 ha recorrido las filas [0, 379.200) y ck_025 las [0, 189.600) (campo br_prefix_rows de su config).
# El panel empieza 800 filas después del corte.
PREFIJO = {"ck_025": 189600, "ck_050": 379200}
PANEL = {"ck_025": 190400, "ck_050": 380000}
CUTS = os.environ.get("CUTS", "ck_050").split(",")
N_FILAS = int(os.environ.get("N_FILAS", "96"))
VARIANTES = [("A", None, None), ("S67", None, float("inf")), ("K7", 7, None), ("K8", 8, None), ("K5", 5, None),
             ("S67t", None, 0.5)]


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def setup():
    W.mkdir(parents=True, exist_ok=True)
    if os.environ.get("NO_PIP", "0") != "1":
        env = {k: v for k, v in os.environ.items() if "TOKEN" not in k.upper() and k != "JOB_B64"}
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.57,<5", "safetensors", "pyarrow",
                        "huggingface_hub", "numpy", "tokenizers"], check=True, env=env)


def baja(cut):
    from huggingface_hub import snapshot_download
    d = Path(snapshot_download(RED[0], revision=RED[1], allow_patterns=[f"{cut}/*"], local_dir=W / "red")) / cut
    assert sha(d / CODIGO) == CODIGO_SHA, "código distinto del revisado"
    for nombre, h in PESOS_SHA[cut].items():
        got = sha(d / nombre)
        assert got == h, (cut, nombre, got)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    assert cfg["br_prefix_rows"] == PREFIJO[cut], cfg["br_prefix_rows"]
    assert cfg["moe_topk"] == 6 and cfg["moe_experts"] == 128
    assert PANEL[cut] >= PREFIJO[cut]
    log("descargado y verificado", cut)
    return d


def filas_desde(ini, n):
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    pf = pq.ParquetFile(hf_hub_download(DATA[0], "data/train-00000-of-00004.parquet", revision=DATA[1],
                                        repo_type="dataset", local_dir=W / "datos"))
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


def engancha(m, d):
    """Sustituye _route_moe por una copia con dos líneas cambiadas, para elegir k y permutar el 6.º y el 7.º experto."""
    import torch
    bloques = [x for x in m.modules() if hasattr(x, "_route_moe")]
    assert len(bloques) == 18, len(bloques)
    cls = type(bloques[0])
    assert all(type(b) is cls for b in bloques)
    mod = sys.modules[cls.__module__]
    txt = (d / CODIGO).read_text(encoding="utf-8")
    assert txt.count("    def _route_moe(") == 1
    i = txt.index("    def _route_moe(")
    j = txt.index("\n    def ", i + 10)
    fn = textwrap.dedent(txt[i:j])
    l1, l2 = "k = self.moe_topk\n", "_, top_idx = sel_scores.topk(k, dim=-1)  # [N, K]\n"
    assert fn.count(l1) == 1 and fn.count(l2) == 1
    fn = fn.replace(l1, 'k = _RUTA["k"] or self.moe_topk\n').replace(l2, "top_idx = _RUTA_PICK(sel_scores, k)\n")
    ruta = {"k": None, "tau": None, "n": 0, "cambios": 0, "llamadas": 0}

    def pick(sel, k):
        ruta["llamadas"] += 1
        v, idx = sel.topk(k + 1, dim=-1)
        top = idx[:, :k]
        if ruta["tau"] is None:
            return top
        cambia = (v[:, k - 1] - v[:, k]) < ruta["tau"]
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
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM
    d = baja(cut)
    x = filas_desde(PANEL[cut], N_FILAS)
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    nbytes = np.array([len(tok.decode(r[1:1001].tolist(), skip_special_tokens=False).encode("utf-8")) for r in x])
    log("panel", cut, "filas", PANEL[cut], "a", PANEL[cut] + N_FILAS - 1, "bytes", int(nbytes.sum()),
        "bytes/token", round(float(nbytes.sum()) / (N_FILAS * 1000), 3))
    m = AutoModelForCausalLM.from_pretrained(str(d), local_files_only=True, trust_remote_code=True,
                                             dtype=torch.float32).eval().cuda()
    with torch.no_grad():
        ids0 = torch.from_numpy(x[:1, :1000]).cuda()
        antes = m(input_ids=ids0).logits
        ruta = engancha(m, d)
        despues = m(input_ids=ids0).logits
        assert ruta["llamadas"] == 18, ruta["llamadas"]  # el enganche se usa: una vez por capa
        vivo = antes > -1e8  # las entradas vetadas por el autómata UTF-8 valen -1e9
        dif = (antes - despues)[vivo].abs().max().item()
        log("enganche: diferencia máxima con el modelo sin tocar", dif, "VRAM GB",
            round(torch.cuda.max_memory_allocated() / 2**30, 2))
        assert dif < 1e-4 and bool(((despues > -1e8) == vivo).all()), dif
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
                ps.append(lp.gather(-1, tgt[..., None])[0, :, 0].double().exp().clamp_min(1e-30).cpu().numpy())
            P[nombre] = np.stack(ps)
            nll = float(-np.log(P[nombre]).mean())
            log("variante", nombre, "nll", round(nll, 6), "seg", round(time.time() - t0),
                "fracción de rutas cambiadas", round(ruta["cambios"] / max(1, ruta["n"]), 4))
            if nombre == "A":  # si las tablas hubieran visto el panel, la pérdida sería mucho menor
                assert 0.4 < nll < 4.5, nll
    ruta.update(k=None, tau=None)
    tot_bytes = float(nbytes.sum())

    def bpb(p):  # bits por byte del panel, sin ponderar por lengua
        return float(-np.log2(p).sum() / tot_bytes)

    base = bpb(P["A"])
    rng = np.random.default_rng(0)
    res = {"corte": cut, "filas": N_FILAS, "bpb_A": base, "solas_mbpb": {k: round((bpb(v) - base) * 1000, 4) for k, v in P.items()},
           "mezclas": {}}
    combos = {k: [k] for k in P if k != "A"}
    combos.update({"K7+K8": ["K7", "K8"], "S67+K7": ["S67", "K7"], "K5+K7": ["K5", "K7"], "todas": [k for k in P if k != "A"]})
    for nombre, grupo in combos.items():
        otra = np.mean([P[g] for g in grupo], axis=0)
        for a in (0.2, 0.3, 0.5):
            mezcla = (1 - a) * P["A"] + a * otra
            d_fila = (-np.log2(mezcla).sum(1) + np.log2(P["A"]).sum(1))  # bits por fila
            dd = float(d_fila.sum() / tot_bytes)
            boot = []
            for _ in range(2000):
                ix = rng.integers(0, N_FILAS, N_FILAS)
                boot.append(d_fila[ix].sum() / nbytes[ix].sum())
            lo, hi = np.quantile(boot, [.025, .975])
            res["mezclas"][f"{nombre}@{a}"] = [round(dd * 1000, 4), round(float(lo) * 1000, 4), round(float(hi) * 1000, 4)]
    log("PILOTO", json.dumps(res))
    for k, v in sorted(res["mezclas"].items(), key=lambda kv: kv[1][0])[:8]:
        log(f"  mejor mezcla {k}: {v[0]:+.3f} mBPB  IC95 [{v[1]:+.3f}, {v[2]:+.3f}]")
    log("  receta del envío #305 (S67+K7@0.5):", res["mezclas"]["S67+K7@0.5"])


def main():
    setup()
    for cut in CUTS:
        piloto(cut)


if __name__ == "__main__":
    main()
