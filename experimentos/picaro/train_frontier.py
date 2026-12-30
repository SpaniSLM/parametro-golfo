"""Production Frontier Trainer (Minigolfo 3e17 & Golfo 1.2e18) with shared mmap cache & 75% cooldown branching."""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import shutil
import signal
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_frontier import GolfoFrontierConfig, GolfoFrontierLM
from optim_frontier import FrontierOptim, SoapFrontierOptim

DATA_REPO = "rubenfb23/parametro-golfo-train"
DATA_REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD_SHAS = {
    0: "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766",
    1: "5245348d055dec3adbf7cadacd0bdfcdd2fb10540199445fef756f55de42087a",
}
TOKENIZER_URL = (
    "https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/"
    "1dc2be8e9559c217e6f86f5cdc2208691b317ba5/tokenizer/spanislm-16k-baseline/tokenizer.json"
)
TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
T = 1000
TRACK_CAPS = {
    "minigolfo": 300_000_000_000_000_000,
    "golfo": 1_200_000_000_000_000_000,
}

LANG_Q = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
LANG_P = {"es": 0.70, "ca": 0.10, "gl": 0.10, "eu": 0.10}
LANG_R = {"es": 4.347, "ca": 3.452, "gl": 4.014, "eu": 3.567}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_tokenizer(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    lock_p = cache_dir / "tokenizer.lock"
    repo_tok = SCRIPT_DIR.parent.parent / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
    with open(lock_p, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if tok_path.is_file() and sha256_file(tok_path) == TOKENIZER_SHA256:
            return tok_path
        if repo_tok.is_file() and sha256_file(repo_tok) == TOKENIZER_SHA256:
            shutil.copyfile(repo_tok, tok_path)
            return tok_path
        tmp = tok_path.with_name("tokenizer.json.tmp")
        urllib.request.urlretrieve(TOKENIZER_URL, tmp)
        got = sha256_file(tmp)
        if got != TOKENIZER_SHA256:
            raise ValueError(f"Tokenizer SHA mismatch: {got}")
        os.replace(tmp, tok_path)
        return tok_path


def compute_token_byte_lengths(tok_path: Path) -> np.ndarray:
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab = raw["model"]["vocab"]
    lengths = np.ones(len(vocab), dtype=np.float32)
    for tok_str, tid in vocab.items():
        lengths[tid] = 4.0 if tid <= 1 else float(max(1, len(tok_str)))
    return lengths


class SharedMmapData:
    """Process-safe shared read-only mmap cache so 2-4 parallel workers share one OS page cache."""
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def ensure_shard(self, s: int) -> tuple[Path, Path, Path, int]:
        ready = self.cache_dir / f"shard_{s}.json"
        tok_f = self.cache_dir / f"shard_{s}_tokens.uint16"
        lang_f = self.cache_dir / f"shard_{s}_lang.int8"
        wiki_f = self.cache_dir / f"shard_{s}_wiki.uint8"
        if ready.is_file() and tok_f.is_file() and lang_f.is_file() and wiki_f.is_file():
            meta = json.loads(ready.read_text())
            return tok_f, lang_f, wiki_f, int(meta["num_rows"])

        lock_p = self.cache_dir / f"shard_{s}.lock"
        with open(lock_p, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            if ready.is_file():
                meta = json.loads(ready.read_text())
                return tok_f, lang_f, wiki_f, int(meta["num_rows"])
            fname = f"data/train-{s:05d}-of-00004.parquet"
            p = Path(hf_hub_download(DATA_REPO, fname, repo_type="dataset", revision=DATA_REV))
            if s in SHARD_SHAS and sha256_file(p) != SHARD_SHAS[s]:
                raise ValueError(f"Shard {s} SHA mismatch")
            avail = set(pq.ParquetFile(p).schema_arrow.names)
            cols = ["tokens"] + [c for c in ("lang", "source") if c in avail]
            tbl = pq.read_table(p, columns=cols)
            toks = tbl.column("tokens").combine_chunks().flatten().to_numpy().reshape(-1, T + 1).astype(np.uint16)
            n = toks.shape[0]
            lids = np.zeros(n, dtype=np.int8)
            is_w = np.zeros(n, dtype=np.uint8)
            lmap = {"es": 0, "ca": 1, "gl": 2, "eu": 3}
            if "lang" in cols:
                for idx, l in enumerate(tbl.column("lang").combine_chunks().to_pylist()):
                    lids[idx] = lmap.get(str(l).lower(), 0)
            if "source" in cols:
                for idx, src in enumerate(tbl.column("source").combine_chunks().to_pylist()):
                    if "wiki" in str(src).lower():
                        is_w[idx] = 1

            t_tmp, l_tmp, w_tmp = tok_f.with_suffix(".tmp"), lang_f.with_suffix(".tmp"), wiki_f.with_suffix(".tmp")
            toks.tofile(t_tmp)
            lids.tofile(l_tmp)
            is_w.tofile(w_tmp)
            os.replace(t_tmp, tok_f)
            os.replace(l_tmp, lang_f)
            os.replace(w_tmp, wiki_f)
            r_tmp = ready.with_suffix(".tmp")
            r_tmp.write_text(json.dumps({"shard": s, "num_rows": n}) + "\n")
            os.replace(r_tmp, ready)
            return tok_f, lang_f, wiki_f, n

    def open_prefix(self, max_rows: int) -> tuple[list[tuple[np.memmap, int, int]], np.ndarray, np.ndarray]:
        """Returns mmap segments [(tok_mm, global_start, local_len), ...], lids[max_rows], is_w[max_rows]."""
        n_shards = (max_rows + 499_999) // 500_000
        segs = []
        l_parts, w_parts = [], []
        rem = max_rows
        g_off = 0
        for s in range(n_shards):
            tok_f, lang_f, wiki_f, n = self.ensure_shard(s)
            take = min(n, rem)
            tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n, T + 1))
            l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n,))
            w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n,))
            segs.append((tok_mm, g_off, take))
            l_parts.append(np.array(l_mm[:take], dtype=np.int8))
            w_parts.append(np.array(w_mm[:take], dtype=np.bool_))
            g_off += take
            rem -= take
        return segs, np.concatenate(l_parts), np.concatenate(w_parts)

    def load_val_proxy(self, tok_path: Path, per_lang_wiki: int = 400, per_lang_web: int = 100) -> dict:
        """Zero-contamination stratified val proxy from LAST 100k rows of shard 3 (cached)."""
        vp = self.cache_dir / "val_proxy_v1.npz"
        if not vp.is_file():
            tok_f, lang_f, wiki_f, n = self.ensure_shard(3)
            lock_p = self.cache_dir / "val_proxy.lock"
            with open(lock_p, "w") as lf:
                fcntl.flock(lf, fcntl.LOCK_EX)
                if not vp.is_file():
                    tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n, T + 1))
                    l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n,))
                    w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n,))
                    start = max(0, n - 100_000)
                    counts = {(li, wi): 0 for li in range(4) for wi in (0, 1)}
                    limits = {1: per_lang_wiki, 0: per_lang_web}
                    picked = []
                    for idx in range(start, n):
                        li, wi = int(l_mm[idx]), int(w_mm[idx])
                        if counts[(li, wi)] < limits[wi]:
                            counts[(li, wi)] += 1
                            picked.append(idx)
                            if all(counts[(a, b)] >= limits[b] for a in range(4) for b in (0, 1)):
                                break
                    sel = np.array(picked, dtype=np.int64)
                    val_toks = np.array(tok_mm[sel], dtype=np.int32)
                    val_lids = np.array(l_mm[sel], dtype=np.int8)
                    val_is_w = np.array(w_mm[sel], dtype=np.int8)
                    raw = json.loads(tok_path.read_text(encoding="utf-8"))
                    vocab = raw["model"]["vocab"]
                    blen = np.zeros(len(vocab), dtype=np.float32)
                    for tok_str, tid in vocab.items():
                        blen[tid] = 0.0 if tid <= 1 else float(len(tok_str))
                    row_bytes = blen[val_toks[:, 1:]].sum(axis=1).astype(np.float64)
                    tmp = vp.with_name("val_proxy_v1.tmp.npz")
                    np.savez(tmp, tokens=val_toks, lids=val_lids, is_wiki=val_is_w, row_bytes=row_bytes)
                    os.replace(tmp, vp)
        z = np.load(vp)
        return {k: z[k] for k in ("tokens", "lids", "is_wiki", "row_bytes")}


def slice_mmap_rows(segs: list[tuple[np.memmap, int, int]], start: int, end: int) -> np.ndarray:
    """Zero-copy slice across 1 or 2 shard memmaps."""
    if len(segs) == 1:
        return np.asarray(segs[0][0][start:end], dtype=np.int64)
    out = []
    for mm, g0, length in segs:
        g1 = g0 + length
        a, b = max(start, g0), min(end, g1)
        if a < b:
            out.append(np.asarray(mm[a - g0 : b - g0], dtype=np.int64))
    return out[0] if len(out) == 1 else np.concatenate(out, axis=0)


def compute_row_weights_mmap(
    segs: list[tuple[np.memmap, int, int]],
    lids: np.ndarray,
    is_w: np.ndarray,
    lang_alpha: float,
    byte_lang_beta: float,
    wiki_boost: float,
    row_byte_norm: bool,
    byte_lut: np.ndarray | None,
) -> np.ndarray:
    idx_to_lang = ("es", "ca", "gl", "eu")
    lw_arr = np.array([
        ((LANG_Q[l] / LANG_P[l]) ** lang_alpha) * ((LANG_R["es"] / LANG_R[l]) ** byte_lang_beta)
        for l in idx_to_lang
    ], dtype=np.float32)
    rw = lw_arr[lids].copy()
    if wiki_boost != 1.0:
        rw *= np.where(is_w, np.float32(wiki_boost), np.float32(1.0))
    if row_byte_norm and byte_lut is not None:
        # Compute mean bytes per token chunkwise over mmap without copying all tokens
        chunk = 50_000
        total = len(rw)
        for pos in range(0, total, chunk):
            end = min(total, pos + chunk)
            t_blk = slice_mmap_rows(segs, pos, end)[:, 1:]
            mean_b = byte_lut[t_blk].mean(axis=1)
            rw[pos:end] *= np.clip(4.0 / np.maximum(mean_b, 1.0), 0.5, 2.0).astype(np.float32)
    rw /= max(1e-8, float(rw.mean()))
    return rw


@torch.no_grad()
def eval_val_proxy(net: GolfoFrontierLM, state_dict: dict, val_bundle: dict, device: str, batch_size: int = 32) -> dict:
    backup = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state_dict, strict=True)
    net.eval()
    toks, lids, is_w, row_bytes = val_bundle["tokens"], val_bundle["lids"], val_bundle["is_wiki"], val_bundle["row_bytes"]
    n = toks.shape[0]
    nll_sums = np.zeros(n, dtype=np.float64)
    for pos in range(0, n, batch_size):
        end = min(n, pos + batch_size)
        b_tok = torch.from_numpy(toks[pos:end]).to(device, dtype=torch.long)
        ids_in, y_tg = b_tok[:, :-1], b_tok[:, 1:]
        with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.enable_grad():
            _, tok_nll = net.objective(ids_in, y_tg)
        nll_sums[pos:end] = (tok_nll * (y_tg > 1).float()).sum(dim=-1).cpu().numpy().astype(np.float64)
    net.load_state_dict(backup, strict=True)
    net.train()

    ln2 = math.log(2.0)
    langs = ("es", "ca", "gl", "eu")
    out: dict = {"wiki": {}, "web": {}, "exam_mix": {}}
    for li, lang in enumerate(langs):
        for dom_name, dom_val in (("wiki", 1), ("web", 0)):
            m = (lids == li) & (is_w == dom_val)
            out[dom_name][lang] = round(float(nll_sums[m].sum()) / (ln2 * max(1.0, float(row_bytes[m].sum()))), 6)
        out["exam_mix"][lang] = round(0.824 * out["wiki"][lang] + 0.176 * out["web"][lang], 6)
    for grp in ("wiki", "web", "exam_mix"):
        dg = out[grp]
        out[f"weighted_{grp}"] = round(0.40 * dg["es"] + 0.20 * dg["ca"] + 0.20 * dg["gl"] + 0.20 * dg["eu"], 6)
    out["proxy_bpb_exam"] = out["weighted_exam_mix"]
    return out


def check_spark_thermal(threshold_c: float = 95.0):
    zones = sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp"))
    if not zones:
        return
    while True:
        max_c = 0.0
        for z in zones:
            try:
                val = int(z.read_text().strip()) / 1000.0
                if val > max_c:
                    max_c = val
            except OSError:
                pass
        if max_c < threshold_c:
            return
        print(f"Thermal guard pause: {max_c:.1f}C >= {threshold_c}C", flush=True)
        time.sleep(5.0)


def save_hf_checkpoint(net: GolfoFrontierLM, state_dict: dict, tok_path: Path, dst: Path):
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    net.save_pretrained(tmp, state_dict=state_dict, safe_serialization=True)
    shutil.copyfile(tok_path, tmp / "tokenizer.json")
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "clean_up_tokenization_spaces": False,
    }
    (tmp / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(SCRIPT_DIR / "model_frontier.py", tmp / "modeling_golfo_frontier.py")
    cfg_p = tmp / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["auto_map"] = {
        "AutoConfig": "modeling_golfo_frontier.GolfoFrontierConfig",
        "AutoModelForCausalLM": "modeling_golfo_frontier.GolfoFrontierLM",
    }
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)


def save_state_snapshot(dst_file: Path, step: int, elapsed_s: float, net: GolfoFrontierLM, ema: dict, opt, swa_n: int = 0):
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "swa_n": int(swa_n),
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "ema": {k: v.detach().cpu() for k, v in ema.items()},
    }
    if isinstance(opt, SoapFrontierOptim):
        payload["soap_opt"] = opt.state_dict()
    else:
        payload["adam"] = opt.adam.state_dict()
        payload["muon_bufs"] = [b.detach().cpu() for b in opt.buffers]
        payload["row_v"] = [b.detach().cpu() for b in opt.row_v]
    tmp = dst_file.with_name(dst_file.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst_file)


def load_state_snapshot(src_file: Path, net: GolfoFrontierLM, ema: dict, opt, device: str):
    payload = torch.load(src_file, map_location=device, weights_only=False)
    net.load_state_dict(payload["model"], strict=True)
    for k, v in payload["ema"].items():
        ema[k].copy_(v.to(device))
    if isinstance(opt, SoapFrontierOptim):
        opt.load_state_dict(payload["soap_opt"], device=device)
    else:
        opt.adam.load_state_dict(payload["adam"])
        for dst_b, src_b in zip(opt.buffers, payload["muon_bufs"], strict=True):
            dst_b.copy_(src_b.to(device))
        if opt.row_v and payload.get("row_v"):
            for dst_b, src_b in zip(opt.row_v, payload["row_v"], strict=True):
                dst_b.copy_(src_b.to(device))
    return int(payload["step"]), float(payload.get("elapsed_s", 0.0)), int(payload.get("swa_n", 0))


def compute_budget(net: GolfoFrontierLM, opt, batch: int, steps: int, seq_len: int, device: str) -> dict:
    c = net.config
    n_tot = sum(p.numel() for p in net.parameters())
    inactive = 0
    for layer in net.layers:
        if layer.is_moe:
            inactive += (layer.moe_experts - layer.moe_topk) * 2 * layer.expand[0].weight.numel()
    n_act = n_tot - inactive
    tokens = batch * seq_len * steps

    ids = torch.randint(0, c.vocab_size, (1, seq_len), device=device)
    y = torch.randint(0, c.vocab_size, (1, seq_len), device=device)
    net.zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.MATH):
        with FlopCounterMode(display=False) as fc:
            loss, _ = net.objective(ids, y)
            loss.backward()
    net.zero_grad(set_to_none=True)
    row_flops_math = int(fc.get_total_flops())
    n_full_att = c.num_hidden_layers - len(c.gla_layers)
    upper_tri_extra = 6 * (seq_len * c.hidden_size * n_full_att + seq_len * c.pointer) * seq_len
    row_flops_causal = max(0, row_flops_math - upper_tri_extra)

    if isinstance(opt, SoapFrontierOptim):
        opt_flops = opt.total_flops(steps)
        opt_key = "soap"
    else:
        opt_flops = opt.muon_flops_per_step() * steps
        opt_key = "muon"
    ema_flops = 3 * n_tot * steps
    idx_flops = 16 * tokens * ((2 if c.dual_bigrams else (1 if c.pairs else 0)) + (1 if c.trigrams else 0) + (1 if c.fourgrams else 0))
    total_flops_causal = row_flops_causal * batch * steps + opt_flops + ema_flops + idx_flops
    return dict(
        parametros=n_tot,
        activos=n_act,
        tokens=tokens,
        steps=steps,
        batch=batch,
        flops_6nd_active=6 * n_act * tokens,
        flops_measured=total_flops_causal,
        flops_measured_math_sdpa=row_flops_math * batch * steps + opt_flops + ema_flops + idx_flops,
        breakdown=dict(
            row_flops_causal=row_flops_causal,
            model_and_attn=row_flops_causal * batch * steps,
            **{opt_key: opt_flops},
            ema=ema_flops,
            indices=idx_flops,
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/pg_mmap_cache"))
    ap.add_argument("--track", choices=("minigolfo", "golfo"), default="minigolfo")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro", type=int, default=32)
    ap.add_argument("--max-rows", type=int, default=500_000)
    ap.add_argument("--stop", type=int, default=None)
    # Architecture
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=2688)
    ap.add_argument("--pairs", type=int, default=65536)
    ap.add_argument("--pair-dim", type=int, default=64)
    ap.add_argument("--dual-bigrams", action="store_true", help="Brétema v2.1 collision-free coprime dual bigram tables (65521 & 65519)")
    ap.add_argument("--trigrams", type=int, default=0)
    ap.add_argument("--fourgrams", type=int, default=0)
    ap.add_argument("--lag2", action="store_true")
    ap.add_argument("--canon-conv", action="store_true")
    ap.add_argument("--ffn-act", choices=("relu2", "swiglu", "xielu"), default="relu2")
    ap.add_argument("--mhc-streams", type=int, default=1)
    ap.add_argument("--gla-layers", type=str, default="")
    ap.add_argument("--pointer", type=int, default=64)
    ap.add_argument("--pointer-heads", type=int, default=1)
    ap.add_argument("--pointer-scale", type=float, default=1.65)
    ap.add_argument("--pointer-null-key", action="store_true")
    ap.add_argument("--pointer-suffix-feats", action="store_true")
    ap.add_argument("--suffix-branch", action="store_true")
    ap.add_argument("--unet-skips", action="store_true")
    ap.add_argument("--unet-per-channel", action="store_true")
    ap.add_argument("--intra-doc-mask", action="store_true")
    ap.add_argument("--value-residual", action="store_true")
    ap.add_argument("--moe-layers", type=str, default="")
    ap.add_argument("--moe-experts", type=int, default=8)
    ap.add_argument("--moe-topk", type=int, default=2)
    ap.add_argument("--moe-bias-balance", action="store_true")
    ap.add_argument("--z-loss", type=float, default=0.0)
    ap.add_argument("--logit-calib", action="store_true")
    # Optimizer & schedule
    ap.add_argument("--optim", choices=("frontier", "soap"), default="frontier")
    ap.add_argument("--lr-soap", type=float, default=0.0025)
    ap.add_argument("--wd-soap", type=float, default=0.1)
    ap.add_argument("--soap-freq", type=int, default=15)
    ap.add_argument("--soap-max-dim", type=int, default=4096)
    ap.add_argument("--no-soap-split-qkv", action="store_true")
    ap.add_argument("--soap-warm", type=int, default=0, help="Override warmup steps for SOAP (0 = auto 2% or batch-scaled)")
    ap.add_argument("--lr-muon", type=float, default=0.010)
    ap.add_argument("--lr-tokens", type=float, default=0.007)
    ap.add_argument("--lr-pairs", type=float, default=0.006)
    ap.add_argument("--lr-head", type=float, default=0.0014)
    ap.add_argument("--wd-muon", type=float, default=0.02)
    ap.add_argument("--wd-tokens", type=float, default=0.1)
    ap.add_argument("--wd-pairs", type=float, default=0.08)
    ap.add_argument("--ns-iters", type=int, default=5)
    ap.add_argument("--expert-ns-iters", type=int, default=3)
    ap.add_argument("--polar-express", action="store_true")
    ap.add_argument("--normuon", action="store_true")
    ap.add_argument("--normuon-v4", action="store_true")
    ap.add_argument("--normuon-power", type=float, default=0.25)
    ap.add_argument("--beta2-base", type=float, default=0.96)
    ap.add_argument("--beta2-ref-batch", type=float, default=100.0)
    ap.add_argument("--expert-opt", choices=("muon", "adamw"), default="adamw")
    ap.add_argument("--cautious-wd", action="store_true")
    ap.add_argument("--decay-frac", type=float, default=0.45)
    ap.add_argument("--decay-shape", choices=("linear", "sqrt", "cosine"), default="linear")
    ap.add_argument("--lr-floor", type=float, default=0.03)
    ap.add_argument("--ema-rate", type=float, default=0.005)
    ap.add_argument("--ema-mode", choices=("ema", "swa_tail"), default="ema")
    # Objective weighting
    ap.add_argument("--lang-alpha", type=float, default=0.0)
    ap.add_argument("--byte-lang-beta", type=float, default=0.0)
    ap.add_argument("--lang-ramp-frac", type=float, default=0.0, help="Progressive ramp 0->1 for row weights over first fraction of steps (Bretema PR #75)")
    ap.add_argument("--wiki-boost", type=float, default=1.0)
    ap.add_argument("--wiki-tail-boost", type=float, default=1.0)
    ap.add_argument("--tail-only-obj", action="store_true", help="Keep unweighted 1.0 during 0..decay_start, activate lang/wiki weights only in final cooldown!")
    ap.add_argument("--row-byte-norm", action="store_true")
    # Cooldown branching & runtime
    ap.add_argument("--save-branch-pct", type=int, default=0, help="Save reusable snapshot at e.g. 75%")
    ap.add_argument("--branch-from", type=Path, default=None, help="Load 75% plateau snapshot and run cooldown only")
    ap.add_argument("--cuts", type=str, default="100")
    ap.add_argument("--save-raw-ck100", action="store_true")
    ap.add_argument("--resume-every-min", type=float, default=10.0)
    ap.add_argument("--commit-trigger", type=Path, default=None, help="File touched after every durable write for Modal vol.commit()")
    ap.add_argument("--deadline-epoch", type=float, default=0.0, help="Gracefully checkpoint & exit before this unix timestamp")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--eval-proxy", action="store_true")
    ap.add_argument("--thermal-guard", action="store_true")
    ap.add_argument("--gpu-mem-frac", type=float, default=0.0)
    ap.add_argument("--allow-over-cap", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    return ap


def run_training(args: argparse.Namespace) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if args.gpu_mem_frac > 0.0:
            torch.cuda.set_per_process_memory_fraction(float(args.gpu_mem_frac), 0)
    args.out.mkdir(parents=True, exist_ok=True)
    moe_layers = tuple(int(x) for x in args.moe_layers.split(",") if x.strip())
    gla_layers = tuple(int(x) for x in args.gla_layers.split(",") if x.strip())
    cap_flops = TRACK_CAPS[args.track]

    if args.smoke:
        seq_len = 32
        steps = 8
        batch, micro = 4, 2
        cfg = GolfoFrontierConfig(
            vocab_size=256, hidden_size=128, num_hidden_layers=2,
            intermediate_size=288 if moe_layers else 256, head_dim=32, num_kv_heads=2,
            pointer=16, pointer_scale=args.pointer_scale,
            pointer_null_key=args.pointer_null_key, pointer_suffix_feats=args.pointer_suffix_feats,
            suffix_branch=args.suffix_branch, unet_skips=args.unet_skips,
            pairs=256, pair_dim=16, dual_bigrams=args.dual_bigrams, dual_pair_p1=251, dual_pair_p2=241,
            trigrams=256 if args.trigrams else 0, trigram_dim=16,
            fourgrams=256 if args.fourgrams else 0, fourgram_dim=16,
            lag2=args.lag2, canon_conv=args.canon_conv, ffn_act=args.ffn_act,
            mhc_streams=args.mhc_streams, gla_layers=(0,) if gla_layers else (),
            intra_doc_mask=args.intra_doc_mask, value_residual=args.value_residual,
            moe_layers=(1,) if moe_layers else (), moe_experts=4, moe_topk=2 if moe_layers else 1,
            moe_bias_balance=args.moe_bias_balance, z_loss_weight=args.z_loss, logit_calib=args.logit_calib,
            max_position_embeddings=seq_len,
        )
        rng = np.random.default_rng(args.seed)
        synth_toks = rng.integers(0, 256, size=(steps * batch, seq_len + 1), dtype=np.int64)
        segs = None
        row_weights = np.ones((steps * batch,), dtype=np.float32)
        lang_ids = (np.arange(steps * batch) % 4).astype(np.int8)
        is_wiki = ((np.arange(steps * batch) % 5) == 0)
        tok_path = None
        val_bundle = {
            "tokens": rng.integers(2, 256, size=(32, seq_len + 1), dtype=np.int32),
            "lids": (np.arange(32) % 4).astype(np.int8),
            "is_wiki": ((np.arange(32) // 4) % 2).astype(np.int8),
            "row_bytes": np.full((32,), float(seq_len * 3.8), dtype=np.float64),
        }
    else:
        seq_len = T
        batch = args.batch
        micro = min(args.micro, batch)
        while batch % micro != 0 and micro > 1:
            micro -= 1
        steps = args.max_rows // batch
        tok_path = ensure_tokenizer(args.cache_dir)
        mmap_data = SharedMmapData(args.cache_dir)
        segs, lang_ids, is_wiki = mmap_data.open_prefix(steps * batch)
        byte_lut = compute_token_byte_lengths(tok_path) if args.row_byte_norm else None
        row_weights = compute_row_weights_mmap(
            segs, lang_ids, is_wiki, args.lang_alpha, args.byte_lang_beta,
            args.wiki_boost, args.row_byte_norm, byte_lut,
        )
        val_bundle = mmap_data.load_val_proxy(tok_path) if args.eval_proxy else None
        synth_toks = None
        cfg = GolfoFrontierConfig(
            vocab_size=16384, hidden_size=args.d, num_hidden_layers=args.layers,
            intermediate_size=args.ffn, head_dim=64, num_kv_heads=args.kv_heads,
            pointer=args.pointer, pointer_scale=args.pointer_scale,
            pointer_null_key=args.pointer_null_key, pointer_suffix_feats=args.pointer_suffix_feats,
            suffix_branch=args.suffix_branch, unet_skips=args.unet_skips,
            pairs=args.pairs, pair_dim=args.pair_dim, dual_bigrams=args.dual_bigrams,
            trigrams=args.trigrams, fourgrams=args.fourgrams,
            lag2=args.lag2, canon_conv=args.canon_conv, ffn_act=args.ffn_act,
            mhc_streams=args.mhc_streams, gla_layers=gla_layers,
            intra_doc_mask=args.intra_doc_mask, value_residual=args.value_residual,
            moe_layers=moe_layers, moe_experts=args.moe_experts, moe_topk=args.moe_topk,
            moe_bias_balance=args.moe_bias_balance, z_loss_weight=args.z_loss, logit_calib=args.logit_calib,
            max_position_embeddings=T,
        )

    torch.manual_seed(args.seed)
    net = GolfoFrontierLM(cfg).to(device).train()
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    warmup = max(1, round(30 * (25.0 / batch))) if not args.smoke else 2
    ramp = max(1, round(1000 * (25.0 / batch))) if not args.smoke else 4
    if args.optim == "soap":
        soap_warm = args.soap_warm if args.soap_warm > 0 else (max(1, round(steps * 0.02)) if not args.smoke else 2)
        opt = SoapFrontierOptim(
            net,
            batch=batch,
            lr_soap=args.lr_soap,
            lr_tokens=args.lr_tokens,
            lr_pairs=args.lr_pairs,
            lr_head=args.lr_head,
            wd_soap=args.wd_soap,
            wd_tokens=args.wd_tokens,
            wd_pairs=args.wd_pairs,
            precondition_frequency=args.soap_freq,
            max_precond_dim=args.soap_max_dim,
            split_qkv=not args.no_soap_split_qkv,
            beta2_base=args.beta2_base,
            beta2_ref_batch=args.beta2_ref_batch,
            warmup=soap_warm,
            decay_frac=args.decay_frac,
            decay_shape=args.decay_shape,
            floor=args.lr_floor,
            expert_opt=args.expert_opt,
            cautious_wd=args.cautious_wd,
        )
    else:
        opt = FrontierOptim(
            net, batch=batch, lr_muon=args.lr_muon, lr_tokens=args.lr_tokens, lr_pairs=args.lr_pairs,
            lr_head=args.lr_head, wd_muon=args.wd_muon, wd_tokens=args.wd_tokens, wd_pairs=args.wd_pairs,
            ns_iters=args.ns_iters, expert_ns_iters=args.expert_ns_iters, polar_express=args.polar_express,
            normuon=args.normuon, normuon_v4=args.normuon_v4, normuon_power=args.normuon_power,
            beta2_base=args.beta2_base, beta2_ref_batch=args.beta2_ref_batch,
            warmup=warmup, ramp=ramp, decay_frac=args.decay_frac, decay_shape=args.decay_shape,
            floor=args.lr_floor, expert_opt=args.expert_opt, cautious_wd=args.cautious_wd,
        )

    budget = compute_budget(net, opt, batch, steps, seq_len, device)
    print("BUDGET:", json.dumps(budget), flush=True)
    if not args.smoke and not args.allow_over_cap and (
        budget["flops_measured"] > cap_flops or budget["flops_6nd_active"] > cap_flops
    ):
        raise ValueError(f"Over {args.track} cap: {budget['flops_measured']} / {budget['flops_6nd_active']} > {cap_flops}")

    # Load from local _resume/ first, else from --branch-from (75% plateau branch)
    start_step, elapsed_prev, swa_n = 0, 0.0, 0
    resume_file = args.out / "_resume" / "state.pt"
    if resume_file.is_file():
        start_step, elapsed_prev, swa_n = load_state_snapshot(resume_file, net, ema, opt, device)
        print(f"RESUMED {args.out.name} from step {start_step}/{steps}", flush=True)
    elif args.branch_from is not None and args.branch_from.is_file():
        start_step, _, _ = load_state_snapshot(args.branch_from, net, ema, opt, device)
        # On cooldown branch, reset EMA/SWA accumulator cleanly to branch point if swa_tail
        if args.ema_mode == "swa_tail":
            for k, v in net.state_dict().items():
                ema[k].copy_(v)
            swa_n = 1
        print(f"BRANCHED {args.out.name} from {args.branch_from} at step {start_step}/{steps}", flush=True)

    cut_pcts = [int(x) for x in args.cuts.split(",") if x.strip()]
    cuts = {max(1, steps * p // 100): p for p in cut_pcts}
    branch_step = max(1, steps * args.save_branch_pct // 100) if args.save_branch_pct > 0 else -1
    stop = args.stop if args.stop is not None else steps

    if not args.no_compile and device.startswith("cuda"):
        obj_fn = torch.compile(net.objective, dynamic=False)
    else:
        obj_fn = net.objective

    meta = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, budget=budget)
    if isinstance(opt, SoapFrontierOptim):
        meta["soap"] = dict(
            lr=opt.lr_soap,
            betas=list(opt.betas_soap),
            shampoo_beta=opt.shampoo_beta,
            weight_decay=opt.wd_soap,
            cautious_wd=opt.cautious_wd,
            precondition_frequency=opt.precondition_frequency,
            max_precond_dim=opt.max_precond_dim,
            split_qkv=opt.split_qkv,
            warmup=opt.warmup,
            decay_shape=opt.decay_shape,
            decay_frac=opt.decay_frac,
            floor=opt.floor,
            groups={f"{m}x{n}": len(items) for (m, n), items in sorted(opt.groups.items())},
        )
    tmp_r = args.out / "receta.json.tmp"
    tmp_r.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp_r, args.out / "receta.json")

    params = list(net.state_dict().values())
    ema_vals = list(ema.values())
    t0 = time.monotonic()
    last_therm = t0
    last_resume = t0
    resume_interval_s = max(0.0, float(args.resume_every_min) * 60.0)
    commit_trigger: Path | None = getattr(args, "commit_trigger", None)
    deadline_epoch = float(getattr(args, "deadline_epoch", 0.0))

    def _touch_commit():
        if commit_trigger is not None:
            try:
                commit_trigger.parent.mkdir(parents=True, exist_ok=True)
                commit_trigger.write_text(f"{time.time():.3f}\n", encoding="utf-8")
            except OSError:
                pass

    preempt_flag = [False]
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _on_preempt(signum, _frame):
        preempt_flag[0] = True
        print(f"PREEMPT SIGNAL {signum} received on {args.out.name}; will save _resume after current step", flush=True)

    signal.signal(signal.SIGTERM, _on_preempt)
    signal.signal(signal.SIGINT, _on_preempt)

    decay_start = int(steps * (1.0 - args.decay_frac))
    lang_sum = [0.0, 0.0, 0.0, 0.0]
    lang_cnt = [0, 0, 0, 0]
    preempted_at = None

    try:
        with (args.out / "log.jsonl").open("a" if start_step > 0 else "w", buffering=1) as stream:
            for i in range(start_step, stop):
                step = i + 1
                if args.thermal_guard and (time.monotonic() - last_therm) >= 1.0:
                    check_spark_thermal(95.0)
                    last_therm = time.monotonic()
                net.zero_grad(set_to_none=True)
                loss_acc = torch.zeros((), device=device)
                unw_acc = 0.0

                s_idx, e_idx = i * batch, step * batch
                tok_np = synth_toks[s_idx:e_idx] if synth_toks is not None else slice_mmap_rows(segs, s_idx, e_idx)
                if args.tail_only_obj and i < decay_start:
                    rw_np = np.ones((e_idx - s_idx,), dtype=np.float32)
                else:
                    rw_np = row_weights[s_idx:e_idx]
                    if args.lang_ramp_frac > 0.0 and not args.tail_only_obj:
                        # Progressive ramp 1.0 -> row_weights over first lang_ramp_frac of steps (Bretema PR #75)
                        ramp_p = min(1.0, (i + 1) / max(1.0, steps * args.lang_ramp_frac))
                        rw_np = (1.0 - ramp_p) + ramp_p * rw_np
                        rw_np = (rw_np / max(1e-6, float(rw_np.mean()))).astype(np.float32)
                if args.wiki_tail_boost != 1.0 and i >= decay_start:
                    wk_np = is_wiki[s_idx:e_idx]
                    rw_np = rw_np * np.where(wk_np, np.float32(args.wiki_tail_boost), np.float32(1.0))
                    rw_np = rw_np / max(1e-6, float(rw_np.mean()))
                lid_np = lang_ids[s_idx:e_idx]

                for m0 in range(0, batch, micro):
                    m1 = m0 + micro
                    b_tok = torch.from_numpy(tok_np[m0:m1]).to(device, dtype=torch.long, non_blocking=True)
                    b_rw = torch.from_numpy(rw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                    with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.enable_grad():
                        part, tok_nll = obj_fn(b_tok[:, :-1], b_tok[:, 1:], row_weights=b_rw)
                        scaled = part * (micro / batch)
                    scaled.backward()
                    loss_acc += scaled.detach()
                    rn = tok_nll.mean(dim=-1).cpu().numpy()
                    unw_acc += float(rn.mean()) * (micro / batch)
                    for lv, nv in zip(lid_np[m0:m1], rn):
                        lang_sum[int(lv)] += float(nv)
                        lang_cnt[int(lv)] += 1

                grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                lr = opt.step(i, steps)
                if i < int(steps * 0.90):
                    net.update_router_biases(0.001)

                if args.ema_mode == "swa_tail" and i >= decay_start:
                    swa_n += 1
                    alpha = 1.0 / swa_n
                else:
                    alpha = max(1.0 / step, args.ema_rate)
                torch._foreach_lerp_(ema_vals, params, alpha)

                if step == branch_step:
                    b_path = args.out / f"branch_{args.save_branch_pct}" / "state.pt"
                    save_state_snapshot(b_path, step, elapsed_prev + (time.monotonic() - t0), net, ema, opt, swa_n)
                    _touch_commit()
                    print(f"Saved cooldown branch snapshot at step {step}/{steps} -> {b_path}", flush=True)

                if step <= 3 or step % 100 == 0 or step in cuts or step == stop:
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    elapsed = elapsed_prev + (time.monotonic() - t0)
                    rec = dict(
                        step=step, tokens=step * batch * seq_len,
                        loss=round(float(loss_acc), 5), unw_nll=round(unw_acc, 5),
                        lang_nll={l: round(lang_sum[k] / max(1, lang_cnt[k]), 5) for k, l in enumerate(("es", "ca", "gl", "eu"))},
                        grad=round(float(grad), 4), lr=round(lr, 7), sec=round(elapsed, 2),
                        vram_gib=round((torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0, 2),
                    )
                    lang_sum, lang_cnt = [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]
                    line = json.dumps(rec)
                    print(line, file=stream)
                    print(line, flush=True)
                    if resume_interval_s > 0.0 and step < stop and (time.monotonic() - last_resume) >= resume_interval_s:
                        save_state_snapshot(resume_file, step, elapsed, net, ema, opt, swa_n)
                        _touch_commit()
                        last_resume = time.monotonic()

                if not args.smoke and step in cuts:
                    ck_name = f"ck_{cuts[step]:03d}"
                    save_hf_checkpoint(net, ema, tok_path, args.out / ck_name)
                    if args.save_raw_ck100 and cuts[step] == 100:
                        save_hf_checkpoint(net, net.state_dict(), tok_path, args.out / "ck_100_raw")
                    _touch_commit()
                    print(f"Saved HF checkpoint {ck_name}", flush=True)

                if step < stop and (preempt_flag[0] or (deadline_epoch > 0.0 and time.time() >= deadline_epoch)):
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    elapsed = elapsed_prev + (time.monotonic() - t0)
                    save_state_snapshot(resume_file, step, elapsed, net, ema, opt, swa_n)
                    stream.flush()
                    _touch_commit()
                    preempted_at = step
                    print(f"GRACEFUL PREEMPT/DEADLINE SAVE {args.out.name} at step {step}/{steps}", flush=True)
                    break
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    elapsed = elapsed_prev + (time.monotonic() - t0)
    if preempted_at is not None:
        del net, ema, opt
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        return dict(**meta, preempted=True, step=preempted_at, elapsed_s=round(elapsed, 2))
    proxy_res = None
    if val_bundle is not None and (args.eval_proxy or args.smoke):
        t_ev = time.monotonic()
        proxy_ema = eval_val_proxy(net, ema, val_bundle, device, batch_size=32 if not args.smoke else 8)
        proxy_res = {"ema": proxy_ema, "eval_s": round(time.monotonic() - t_ev, 2)}
        if args.save_raw_ck100:
            proxy_res["raw"] = eval_val_proxy(net, net.state_dict(), val_bundle, device, batch_size=32 if not args.smoke else 8)
        ptmp = args.out / "proxy_eval.json.tmp"
        ptmp.write_text(json.dumps(proxy_res, indent=2) + "\n")
        os.replace(ptmp, args.out / "proxy_eval.json")
        print("PROXY EVAL:", json.dumps(proxy_ema), flush=True)

    if stop == steps:
        rdir = args.out / "_resume"
        if rdir.exists():
            shutil.rmtree(rdir)
    else:
        save_state_snapshot(resume_file, stop, elapsed, net, ema, opt, swa_n)

    sha256_safetensors = {}
    for pct in cut_pcts:
        ck_name = f"ck_{pct:03d}"
        sf_path = args.out / ck_name / "model.safetensors"
        if sf_path.is_file():
            sha256_safetensors[ck_name] = sha256_file(sf_path)

    summary = dict(
        **meta,
        gpu=torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        torch=torch.__version__,
        codigo={
            fn: sha256_file(SCRIPT_DIR / fn)
            for fn in ("model_frontier.py", "optim_frontier.py", "train_frontier.py")
            if (SCRIPT_DIR / fn).is_file()
        },
        elapsed_s=round(elapsed, 2),
        horas_gpu=round(elapsed / 3600.0, 4),
        tok_per_s=round(((stop - start_step) * batch * seq_len) / max(1e-6, time.monotonic() - t0), 1),
        vram_max_gib=round((torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0, 2),
        sha256_safetensors=sha256_safetensors,
        proxy_eval=proxy_res,
    )
    stmp = args.out / "resumen.json.tmp"
    stmp.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(stmp, args.out / "resumen.json")
    _touch_commit()
    del net, ema, opt
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return summary


def main():
    args = build_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
