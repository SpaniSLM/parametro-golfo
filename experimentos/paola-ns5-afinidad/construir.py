"""Build the five checkpoints from the immutable UltraGolfo-v9 release, without training.

No code from the upstream repository is executed. All 35 files are matched
to LFS SHA-256 or Git blob ids before any model code is patched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from safetensors import safe_open

from tema_orden import require, sha

HERE = Path(__file__).resolve().parent
REPO = "Iker/UltraGolfo-v9"
REV = "f003b871168cd37eb29661634ef011f84589d396"
BASE = "ad9a287fdbdb5d414207c46d7d5c4e07e7ea8b149e25487468c19b76f23b1772"
TOK = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
MODEL = "modeling_golfo_ultra.py"
CLASS = "GolfoUltraAfinidadLexica"
TENSOR = "model.safetensors"
SUPPORT = "soporte.safetensors"
CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
RECIPE = dict(routes="w_gain", early=True, coeff=[1.5, 1.5, 1.5])
RULE = "tema-ptv"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_index(path):
    fingerprint = read(HERE / "indices.json")
    with safe_open(path, framework="np") as file:
        require(set(file.keys()) == set(fingerprint) and file.metadata() == {"rows": "500000"}, "Index")
        for key, record in fingerprint.items():
            a = file.get_tensor(key)
            require(record["dtype"] == a.dtype.str and record["shape"] == list(a.shape)
                    and record["sha256"] == hashlib.sha256(np.ascontiguousarray(a)).hexdigest(),
                    "Index mismatch " + key)


def modify(s):
    def edit(old,new):
        nonlocal s
        require(s.count(old)==1,"Edit mismatch "+old)
        s=s.replace(old,new)
    # All pre-existing route names have exactly the original behavior.
    edit("    scores = logits.sigmoid()\n    selection = (logits if raw else scores) + bias",
         "    scores = logits.sigmoid()\n    selection = (logits if raw else scores) + bias\n"
         "    if isinstance(route, tuple):\n"
         "        count, gain = route[:2]\n"
         "        idx = selection.topk(count, dim=-1, sorted=False).indices\n"
         "        w = scores.gather(1,idx)\n"
         "        return scores,idx,(w/w.sum(-1,keepdim=True).clamp_min(1.e-6))*gain")
    for item in ("inject.to(h.dtype)","self.ple_up[l - 1](u.to(g.dtype) * g)",
                 "self.lex_mid_injection(h, lex_parts, drop).to(h.dtype)"):
        edit("h = h + "+item,"h = h + affinity_scale(2) * "+item)
    edit("y = y + s","y = y + affinity_scale(3) * s")
    edit("a = F.scaled_dot_product_attention(qh, kh.to(qh.dtype), vh.to(qh.dtype), attn_mask=mask)",
         "a = F.scaled_dot_product_attention(qh * affinity_scale(4), kh.to(qh.dtype), vh.to(qh.dtype), attn_mask=mask)")
    edit("h = h + a\n","h = h + affinity_scale(5) * a\n")
    edit("copy: torch.Tensor, lookup: tuple) -> torch.Tensor:",
         "copy: torch.Tensor, lookup: tuple, expose=False) -> torch.Tensor:")
    edit("return p.view_as(lp).clamp_min(1e-35).log()",
         "lp_ng=p.view_as(lp).clamp_min(1e-35).log()\n        return (lp_ng,net) if expose else lp_ng")
    edit("def forward(self, lp: torch.Tensor, pack: tuple) -> torch.Tensor:",
         "def forward(self, lp: torch.Tensor, pack: tuple, expose=False) -> torch.Tensor:")
    edit("return p.clamp_min(1e-35).log()",
         "safe=p.clamp_min(1e-35)\n        if expose:\n"
         "            return safe.log(),(1.-core*(1.-w)/safe).clamp_(0,1)\n"
         "        return safe.log()")
    additions = (HERE / "lectura.py").read_text(encoding="utf-8")
    header = ("# UltraGolfo-v9, ikergarcia1996 (Apache-2.0), see NOTICE.md.\n"
              "# Modified by FranciscoAndreo for ck_100 only. Exposes mixture shares,\n"
              "# adds five routing widths, causal calibration and lexical features.\n")
    code = header + s.strip() + "\n\n\n" + additions
    compile(code, MODEL, "exec")
    return code.encode("utf-8")


def configure(data):
    cfg = json.loads(data)
    require(cfg["eos_token_id"] == 1 and cfg["vocab_size"] == 16384
            and cfg["max_position_embeddings"] == 1000, "Incompatible configuration")
    cfg.update(architectures=[CLASS], affinity=RECIPE, lexical_rule=RULE)
    cfg["auto_map"]["AutoModelForCausalLM"] = "modeling_golfo_ultra." + CLASS
    return (json.dumps(cfg, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def fetch(path, record, local):
    if local is None:
        from huggingface_hub import hf_hub_download
        src = Path(hf_hub_download(REPO, path, revision=REV, token=False)).resolve(strict=True)
    else:
        src = local / path
        if not src.is_file() and path.endswith(".py"):
            src = local / (path + ".txt")
    n = record["bytes"]
    require(src.is_file() and src.stat().st_size == n, "Wrong size " + path)
    if record["sha256"]:
        require(sha(src) == record["sha256"], "LFS hash " + path)
    else:
        git = hashlib.sha1(f"blob {n}\0".encode() + src.read_bytes()).hexdigest()
        require(git == record["blob"], "Git hash " + path)
    return src


def transfer(src, dest, link):
    if link:
        try:
            os.link(src, dest)
            return
        except OSError:
            pass
    shutil.copyfile(src, dest)
    require(sha(src) == sha(dest), "Copy mismatch")


def build(out, support, local=None, link=False):
    origin = read(HERE / "base.json")
    require(origin["repo"] == REPO and origin["revision"] == REV, "Base revision")
    require(not out.exists(), "Use a fresh destination")
    check_index(support)
    names = {MODEL, "configuration_golfo_ultra.py", "config.json", TENSOR,
             "tokenizer.json", "special_tokens_map.json", "tokenizer_config.json"}
    files = origin["files"]
    require(set(files) == {cut + "/" + name for cut in CUTS for name in names}, "File list")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        for cut in CUTS:
            dest = stage / cut
            dest.mkdir()
            for name in sorted(names):
                key = cut + "/" + name
                src = fetch(key, files[key], local)
                if name == "tokenizer.json":
                    require(sha(src) == TOK, "Tokenizer mismatch")
                if cut == "ck_100" and name == MODEL:
                    require(sha(src) == BASE, "Wrong source")
                    data = modify(src.read_text(encoding="utf-8"))
                    (dest / name).write_bytes(data)
                elif cut == "ck_100" and name == "config.json":
                    (dest / name).write_bytes(configure(src.read_bytes()))
                else:
                    transfer(src, dest / name, link and name == TENSOR)
            if cut == "ck_100":
                transfer(support, dest / SUPPORT, link)
            print("Checked", cut, files[cut + "/" + TENSOR]["sha256"], flush=True)
        for doc in ("NOTICE.md", "LICENSE", "LICENSE.nanochat"):
            if (HERE / doc).is_file():
                shutil.copyfile(HERE / doc, stage / doc)
        stage.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--support", type=Path, required=True)
    p.add_argument("--local", type=Path, help="Pre-downloaded snapshot of the pinned revision")
    p.add_argument("--link", action="store_true", help="Hardlink immutable tensors on the same volume")
    args = p.parse_args()
    build(args.out, args.support, args.local, args.link)
