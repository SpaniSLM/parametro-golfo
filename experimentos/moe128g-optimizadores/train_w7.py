"""Self-contained Wave 7 trainer for the MoE-128g optimizer campaign (M0, M1, M2).

Extends `moe128g-sobre-alberti-v4/train_w7.py` (commit f8849b39 / alberti-v4 commit f2c477a,
Apache-2.0) with:
- `--opt-2d {normuon,soap}` and SOAP hyperparameters for M2 (Full Two-Sided SOAP on the
  72 2D attention + shared_ffn matrices only; 3D MoE experts stay on NorMuon NS-3;
  auxiliary parameters identical to M0).
- Explicit `manifest.json` (every parameter's group, LR, WD, moments, code SHA-256 hashes,
  FLOPs breakdown + omitted elementwise operations estimate).
- Per-layer router diagnostics (load CV, min/max load ratio, dead experts, bias span),
  per-group update/weight norm ratios, per-group gradient norms, and periodic FP32 logit
  diagnostics without altering `modeling_w7.py` or training RNG/dynamics.
- `checkpoints_hashes.json` (SHA-256 of every exported checkpoint's safetensors, config, and code).
- Optional `--stop-after-step` for exact-schedule smoke testing (e.g., 25 steps on a 11,953-step schedule).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_audit_w7 import MINIGOLFO_CAP, audit_flops_w7
from modeling_w7 import Gen27W7ForCausalLM, build_tokenizer_tables, make_w7_config
from optim_w7 import (
    HybridSOAPW7Optim,
    NorMuonW7Optim,
    compute_group_grad_norms,
    estimate_omitted_flops_w7,
)

DATA_REPO = "rubenfb23/parametro-golfo-train"
DATA_REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD_SHAS = {
    0: "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766",
}
TOKENIZER_URL = (
    "https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/"
    "1dc2be8e9559c217e6f86f5cdc2208691b317ba5/tokenizer/spanislm-16k-baseline/tokenizer.json"
)
TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
SEQ_LEN = 1000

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
    if tok_path.is_file() and sha256_file(tok_path) == TOKENIZER_SHA256:
        return tok_path
    local_repo_tok = REPO_ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
    if local_repo_tok.is_file() and sha256_file(local_repo_tok) == TOKENIZER_SHA256:
        shutil.copyfile(local_repo_tok, tok_path)
        return tok_path
    tmp = tok_path.with_name(f"tokenizer.{os.getpid()}.tmp")
    urllib.request.urlretrieve(TOKENIZER_URL, tmp)
    got = sha256_file(tmp)
    if got != TOKENIZER_SHA256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"Tokenizer SHA256 mismatch: {got}")
    os.replace(tmp, tok_path)
    return tok_path


def ensure_shard_cache(cache_dir: Path, shard: int = 0) -> tuple[Path, Path, Path, int]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    ready = cache_dir / f"shard_{shard}.json"
    tok_f = cache_dir / f"shard_{shard}_tokens.uint16"
    lang_f = cache_dir / f"shard_{shard}_lang.int8"
    wiki_f = cache_dir / f"shard_{shard}_wiki.uint8"
    if ready.is_file() and tok_f.is_file() and lang_f.is_file() and wiki_f.is_file():
        meta = json.loads(ready.read_text(encoding="utf-8"))
        return tok_f, lang_f, wiki_f, int(meta["num_rows"])

    fname = f"data/train-{shard:05d}-of-00004.parquet"
    p = Path(hf_hub_download(DATA_REPO, fname, repo_type="dataset", revision=DATA_REV))
    if shard in SHARD_SHAS and sha256_file(p) != SHARD_SHAS[shard]:
        raise ValueError(f"Shard {shard} SHA mismatch on {p}")

    avail = set(pq.ParquetFile(p).schema_arrow.names)
    cols = ["tokens"] + [c for c in ("lang", "source") if c in avail]
    tbl = pq.read_table(p, columns=cols)
    toks = tbl.column("tokens").combine_chunks().flatten().to_numpy().reshape(-1, SEQ_LEN + 1).astype(np.uint16)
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

    pid = os.getpid()
    for arr, dst in ((toks, tok_f), (lids, lang_f), (is_w, wiki_f)):
        tmp = dst.with_name(dst.name + f".{pid}.tmp")
        arr.tofile(tmp)
        os.replace(tmp, dst)
    r_tmp = ready.with_name(ready.name + f".{pid}.tmp")
    r_tmp.write_text(json.dumps({"shard": shard, "num_rows": n}) + "\n", encoding="utf-8")
    os.replace(r_tmp, ready)
    return tok_f, lang_f, wiki_f, n


def open_shard0_prefix(cache_dir: Path, distinct_rows: int):
    assert distinct_rows <= 500_000, f"Strict Minigolfo rule forbids distinct_rows={distinct_rows} > 500000!"
    tok_f, lang_f, wiki_f, n = ensure_shard_cache(cache_dir, shard=0)
    assert distinct_rows <= n
    tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n, SEQ_LEN + 1))
    l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n,))
    w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n,))
    return tok_mm, np.array(l_mm[:distinct_rows], dtype=np.int8), np.array(w_mm[:distinct_rows], dtype=np.uint8)


def slice_wrap_2d(mm: np.memmap, start: int, end: int, wrap_rows: int) -> np.ndarray:
    s0 = start % wrap_rows
    e0 = s0 + (end - start)
    if e0 <= wrap_rows:
        return np.asarray(mm[s0:e0], dtype=np.int64)
    parts = [np.asarray(mm[s0:wrap_rows], dtype=np.int64)]
    rem = e0 - wrap_rows
    while rem > 0:
        take = min(wrap_rows, rem)
        parts.append(np.asarray(mm[0:take], dtype=np.int64))
        rem -= take
    return np.concatenate(parts, axis=0)


def slice_wrap_1d(arr: np.ndarray, start: int, end: int, wrap_rows: int) -> np.ndarray:
    s0 = start % wrap_rows
    e0 = s0 + (end - start)
    if e0 <= wrap_rows:
        return arr[s0:e0]
    parts = [arr[s0:wrap_rows]]
    rem = e0 - wrap_rows
    while rem > 0:
        take = min(wrap_rows, rem)
        parts.append(arr[0:take])
        rem -= take
    return np.concatenate(parts, axis=0)


def compute_row_weights(lids: np.ndarray, is_w: np.ndarray, lang_alpha: float, byte_lang_beta: float, wiki_boost: float) -> np.ndarray:
    idx_to_lang = ("es", "ca", "gl", "eu")
    lw_arr = np.array(
        [
            ((LANG_Q[l] / LANG_P[l]) ** lang_alpha) * ((LANG_R["es"] / LANG_R[l]) ** byte_lang_beta)
            for l in idx_to_lang
        ],
        dtype=np.float32,
    )
    rw = lw_arr[lids].copy()
    if wiki_boost != 1.0:
        rw *= np.where(is_w.astype(bool), np.float32(wiki_boost), np.float32(1.0))
    rw /= max(1e-8, float(rw.mean()))
    return rw


@torch.no_grad()
def compute_router_diagnostics(net: Gen27W7ForCausalLM, bal_loads_acc: torch.Tensor) -> dict:
    """Per-layer MoE router diagnostics: load CV, min/max ratio, dead experts, bias span."""
    loads = bal_loads_acc.detach().float().cpu()  # [L, E]
    per_layer = []
    cvs = []
    spans = []
    dead_total = 0
    for li, layer in enumerate(net.layers):
        l_vec = loads[li]
        mean_l = float(l_vec.mean().item())
        std_l = float(l_vec.std(unbiased=False).item())
        cv = std_l / max(mean_l, 1e-12)
        min_r = float(l_vec.min().item()) / max(mean_l, 1e-12)
        max_r = float(l_vec.max().item()) / max(mean_l, 1e-12)
        dead = int((l_vec <= 0.0).sum().item())
        rb = layer.router_bias.detach().float()
        b_span = float((rb.max() - rb.min()).item())
        cvs.append(cv)
        spans.append(b_span)
        dead_total += dead
        per_layer.append(
            {
                "l": li,
                "cv": round(cv, 4),
                "min_r": round(min_r, 4),
                "max_r": round(max_r, 4),
                "dead": dead,
                "bias_span": round(b_span, 4),
            }
        )
    return {
        "mean_cv": round(sum(cvs) / max(1, len(cvs)), 4),
        "max_cv": round(max(cvs), 4),
        "mean_bias_span": round(sum(spans) / max(1, len(spans)), 4),
        "max_bias_span": round(max(spans), 4),
        "total_dead_experts": dead_total,
        "layers": per_layer,
    }


@torch.no_grad()
def probe_logits_fp32(net: Gen27W7ForCausalLM, ids_probe: torch.Tensor) -> dict:
    """Side-effect-free FP32 logit/logsumexp probe (does not alter training RNG or model state)."""
    was_training = net.training
    net.eval()
    try:
        out_pkg = net.distributions(ids_probe, aux=False, use_grouped_mm=False)
        x_final, w_lm, mos_h, w_mos, mos_pi = out_pkg[:5]
        l1, lz1, l2, lz2 = net._compute_gen_logprobs_chunk(x_final, w_lm, mos_h, w_mos, mos_pi)
        finite = bool(
            torch.isfinite(l1).all().item()
            and torch.isfinite(l2).all().item()
            and torch.isfinite(lz1).all().item()
        )
        return {
            "finite": finite,
            "l1_max_abs": round(float(l1.abs().max().item()), 4),
            "l1_std": round(float(l1.std().item()), 4),
            "lse1_mean": round(float(lz1.mean().item()), 4),
            "lse1_max": round(float(lz1.max().item()), 4),
            "l2_max_abs": round(float(l2.abs().max().item()), 4),
            "lse2_mean": round(float(lz2.mean().item()), 4),
        }
    finally:
        if was_training:
            net.train()


def save_hf_checkpoint_w7(net: Gen27W7ForCausalLM, state_dict: dict, tok_path: Path, dst: Path) -> dict:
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
    shutil.copyfile(SCRIPT_DIR / "modeling_w7.py", tmp / "modeling_w7.py")
    cfg_p = tmp / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["auto_map"] = {
        "AutoConfig": "modeling_w7.Gen27W7Config",
        "AutoModelForCausalLM": "modeling_w7.Gen27W7ForCausalLM",
    }
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)
    return {
        "model_safetensors_sha256": sha256_file(dst / "model.safetensors"),
        "config_json_sha256": sha256_file(dst / "config.json"),
        "modeling_w7_sha256": sha256_file(dst / "modeling_w7.py"),
        "tokenizer_json_sha256": sha256_file(dst / "tokenizer.json"),
    }


def save_snapshot(dst_file: Path, step: int, elapsed_s: float, net: Gen27W7ForCausalLM, ema: dict | None, opt):
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "ema": ({k: v.detach().cpu() for k, v in ema.items()} if ema is not None else None),
        "opt": opt.state_dict(),
    }
    tmp = dst_file.with_name(dst_file.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst_file)


def load_snapshot(src_file: Path, net: Gen27W7ForCausalLM, ema: dict | None, opt, device: str):
    payload = torch.load(src_file, map_location=device, weights_only=False)
    net.load_state_dict(payload["model"], strict=True)
    if ema is not None and payload.get("ema") is not None:
        for k, v in payload["ema"].items():
            ema[k].copy_(v.to(device))
    opt.load_state_dict(payload["opt"], device)
    return int(payload["step"]), float(payload.get("elapsed_s", 0.0))


def dropout_schedule(frac: float, enabled: bool = True) -> tuple[float, float, float, float]:
    """Epoch-coupled dropout schedule: (lex_drop, engram_drop, resid_drop, routed_drop)."""
    if not enabled:
        return 0.0, 0.0, 0.0, 0.0
    if frac < 0.58:
        return 0.08, 0.08, 0.02, 0.02
    if frac < 0.88:
        return 0.12, 0.12, 0.03, 0.04
    p = min(1.0, max(0.0, (frac - 0.88) / 0.12))
    lex_d = 0.12 * (1.0 - p) + 0.03 * p
    eng_d = 0.12 * (1.0 - p) + 0.03 * p
    res_d = 0.03 * (1.0 - p)
    rt_d = 0.04 * (1.0 - p)
    return lex_d, eng_d, res_d, rt_d


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train Wave 7 MoE-128g optimizer campaign (M0/M1/M2)")
    ap.add_argument("--preset", choices=("alberti_v4_a", "alberti_v4_b", "alberti_v4_b_moe128g"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/vol/cache"))
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-rows", type=int, default=765_000, help="Total training rows (765000 = 11953 steps @ B=64)")
    ap.add_argument("--wrap-rows", type=int, default=500_000, help="Distinct sequential rows cap (<= 500000)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--micro", type=int, default=32)
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    ap.add_argument("--opt-2d", choices=("normuon", "soap"), default="normuon")
    ap.add_argument("--ademamix", action="store_true", help="Enable Safe Dense-Only AdEMAMix (alpha=3.0, beta3=0.995)")
    ap.add_argument("--ademamix-alpha", type=float, default=3.0)
    ap.add_argument("--ademamix-beta3", type=float, default=0.995)
    # Native matrix/aux hyperparameters
    ap.add_argument("--lr-matrix", type=float, default=None)
    ap.add_argument("--lr-tokens", type=float, default=0.008)
    ap.add_argument("--lr-pairs", type=float, default=0.008)
    ap.add_argument("--lr-head", type=float, default=0.0016)
    ap.add_argument("--lr-scalar", type=float, default=0.006)
    ap.add_argument("--wd-matrix", type=float, default=0.025)
    ap.add_argument("--wd-tokens", type=float, default=0.0)
    ap.add_argument("--wd-pairs", type=float, default=0.03)
    ap.add_argument("--wd-head", type=float, default=0.015)
    # SOAP 2D hyperparameters (used only when --opt-2d soap)
    ap.add_argument("--lr-soap", type=float, default=0.0014)
    ap.add_argument("--wd-soap", type=float, default=0.025)
    ap.add_argument("--soap-beta1", type=float, default=0.95)
    ap.add_argument("--soap-beta2", type=float, default=0.95)
    ap.add_argument("--soap-shampoo-beta", type=float, default=0.95)
    ap.add_argument("--soap-freq", type=int, default=20)
    ap.add_argument("--soap-max-dim", type=int, default=4096)
    # Schedule / EMA / router / diagnostics
    ap.add_argument("--decay-frac", type=float, default=0.40)
    ap.add_argument("--lr-floor", type=float, default=0.005)
    ap.add_argument("--ema-rate", type=float, default=0.0020)
    ap.add_argument("--router-gamma", type=float, default=0.005)
    ap.add_argument("--router-freeze-frac", type=float, default=0.90)
    ap.add_argument("--no-dropout", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--save-raw-ck100", action="store_true")
    ap.add_argument("--logit-probe-every", type=int, default=500, help="Interval (steps) for FP32 logit probe (0=off)")
    ap.add_argument("--stop-after-step", type=int, default=None, help="Early stop after N steps (for exact-schedule smoke tests)")
    return ap


def build_optimizer_w7(net: Gen27W7ForCausalLM, args: argparse.Namespace, batch: int):
    def_lr_m = 0.0135 if batch >= 72 else 0.0125
    lr_m = args.lr_matrix if args.lr_matrix is not None else def_lr_m
    warmup = max(1, round(30 * (64.0 / batch)))
    ramp = max(1, round(600 * (64.0 / batch)))

    if args.opt_2d == "soap":
        return HybridSOAPW7Optim(
            net,
            batch=batch,
            lr_soap=args.lr_soap,
            wd_soap=args.wd_soap,
            soap_betas=(args.soap_beta1, args.soap_beta2),
            soap_shampoo_beta=args.soap_shampoo_beta,
            soap_precond_freq=args.soap_freq,
            soap_max_precond_dim=args.soap_max_dim,
            lr_matrix=lr_m,
            wd_matrix=args.wd_matrix,
            expert_ns_iters=3,
            lr_tokens=args.lr_tokens,
            lr_pairs=args.lr_pairs,
            lr_head=args.lr_head,
            lr_scalar=args.lr_scalar,
            wd_tokens=args.wd_tokens,
            wd_pairs=args.wd_pairs,
            wd_head=args.wd_head,
            warmup=warmup,
            ramp=ramp,
            decay_frac=args.decay_frac,
            decay_shape="sqrt",
            floor=args.lr_floor,
            cautious_wd=True,
            use_ademamix=args.ademamix,
            ademamix_alpha=args.ademamix_alpha,
            ademamix_beta3=args.ademamix_beta3,
        )

    return NorMuonW7Optim(
        net,
        batch=batch,
        lr_matrix=lr_m,
        lr_tokens=args.lr_tokens,
        lr_pairs=args.lr_pairs,
        lr_head=args.lr_head,
        lr_scalar=args.lr_scalar,
        wd_matrix=args.wd_matrix,
        wd_tokens=args.wd_tokens,
        wd_pairs=args.wd_pairs,
        wd_head=args.wd_head,
        ns_iters=5,
        expert_ns_iters=3,
        warmup=warmup,
        ramp=ramp,
        decay_frac=args.decay_frac,
        decay_shape="sqrt",
        floor=args.lr_floor,
        cautious_wd=True,
        use_ademamix=args.ademamix,
        ademamix_alpha=args.ademamix_alpha,
        ademamix_beta3=args.ademamix_beta3,
    )


def run_training(args: argparse.Namespace) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    args.out.mkdir(parents=True, exist_ok=True)
    batch = args.batch
    micro = min(args.micro, batch)
    while batch % micro != 0 and micro > 1:
        micro -= 1
    steps = args.max_rows // batch
    total_rows = steps * batch
    wrap_rows = int(args.wrap_rows)
    assert 0 < wrap_rows <= 500_000, f"wrap_rows must be in (0, 500000], got {wrap_rows}"
    distinct_rows = min(total_rows, wrap_rows)
    filas_repetidas = max(0, total_rows - distinct_rows)

    tok_path = ensure_tokenizer(args.cache_dir)
    vocab = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
    tok_tables = build_tokenizer_tables(vocab)

    tok_mm, lids, is_wiki = open_shard0_prefix(args.cache_dir, distinct_rows)

    rw_p1 = compute_row_weights(lids, is_wiki, lang_alpha=0.60, byte_lang_beta=0.50, wiki_boost=1.60)
    rw_p2 = compute_row_weights(lids, is_wiki, lang_alpha=0.90, byte_lang_beta=0.78, wiki_boost=4.50)
    rw_p3 = compute_row_weights(lids, is_wiki, lang_alpha=0.98, byte_lang_beta=0.90, wiki_boost=6.20)
    rbw_all = compute_row_weights(lids, is_wiki, lang_alpha=1.0, byte_lang_beta=0.70, wiki_boost=1.0)

    torch.manual_seed(args.seed)
    cfg = make_w7_config(
        args.preset,
        morph_vocab_size=int(tok_tables["morph_vocab_size"]),
        morph_nnz=int(tok_tables["morph_nnz"]),
    )
    net = Gen27W7ForCausalLM(cfg).to(device).train()
    net.load_tokenizer_tables(tok_tables)

    opt = build_optimizer_w7(net, args, batch)

    ema_rate = float(args.ema_rate)
    use_ema = ema_rate > 0.0
    ema = {k: v.clone() for k, v in net.state_dict().items()} if use_ema else None

    # 100% honest FLOPs audit BEFORE training starts!
    budget_run = audit_flops_w7(net, opt, batch, micro, steps, SEQ_LEN, device, use_ema=use_ema)
    omitted_audit = estimate_omitted_flops_w7(net, opt, batch, steps, SEQ_LEN)
    print("BUDGET_W7_RUN:", json.dumps(budget_run), flush=True)
    print("OMITTED_OPS_AUDIT:", json.dumps(omitted_audit), flush=True)
    if not budget_run["within_minigolfo_cap"]:
        raise ValueError(
            f"Wave 7 preset {args.preset} exceeds Minigolfo 3e17 FLOPs cap: "
            f"{budget_run['flops_reported']} > {MINIGOLFO_CAP}"
        )

    start_step, elapsed_prev = 0, 0.0
    resume_file = args.out / "_resume" / "state.pt"
    if resume_file.is_file():
        start_step, elapsed_prev = load_snapshot(resume_file, net, ema, opt, device)
        print(f"RESUMED from step {start_step}/{steps}", flush=True)

    cut_pcts = [int(x) for x in args.cuts.split(",") if x.strip()]
    cuts = {max(1, steps * p // 100): p for p in cut_pcts}
    run_steps = min(steps, args.stop_after_step) if args.stop_after_step is not None else steps

    use_compile = (not args.no_compile) and device.startswith("cuda")
    obj_fn = torch.compile(net.objective, dynamic=False) if use_compile else net.objective

    code_hashes = {
        fname: sha256_file(SCRIPT_DIR / fname)
        for fname in ("modeling_w7.py", "optim_w7.py", "flops_audit_w7.py", "train_w7.py")
        if (SCRIPT_DIR / fname).is_file()
    }
    opt_label = (
        ("hybrid_soap_2d+normuon_3d+safe_ademamix" if args.ademamix else "hybrid_soap_2d+normuon_3d")
        if args.opt_2d == "soap"
        else ("normuon_w7+safe_ademamix" if args.ademamix else "normuon_w7")
    )

    meta = {
        "preset": args.preset,
        "opt_2d": args.opt_2d,
        "optimizer": opt_label,
        "use_ademamix": bool(args.ademamix),
        "use_ema": use_ema,
        "ema_rate": ema_rate,
        "seed": args.seed,
        "batch": batch,
        "micro": micro,
        "steps": steps,
        "run_steps": run_steps,
        "tokens": total_rows * SEQ_LEN,
        "distinct_rows": distinct_rows,
        "filas_repetidas": filas_repetidas,
        "wrap_rows": wrap_rows,
        "epochs": round(total_rows / float(distinct_rows), 4),
        "dropout_enabled": not args.no_dropout,
        "data_repo": DATA_REPO,
        "data_revision": DATA_REV,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "code_sha256": code_hashes,
        "budget_run": budget_run,
        "omitted_ops_audit": omitted_audit,
        "config": cfg.to_dict(),
    }
    receta_txt = json.dumps(meta, indent=2) + "\n"
    (args.out / "receta.json").write_text(receta_txt, encoding="utf-8")
    meta["receta_sha256"] = hashlib.sha256(receta_txt.encode("utf-8")).hexdigest()

    manifest = opt.param_manifest(net)
    manifest["code_sha256"] = code_hashes
    manifest["receta_sha256"] = meta["receta_sha256"]
    manifest["budget_run"] = budget_run
    manifest["omitted_ops_audit"] = omitted_audit
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    sd_ref = net.state_dict()
    float_keys = [k for k, v in sd_ref.items() if v.is_floating_point()]
    params = [sd_ref[k] for k in float_keys]
    ema_vals = [ema[k] for k in float_keys] if ema is not None else None
    t0 = time.monotonic()
    last_save = t0
    last_log_t = t0
    last_log_step = start_step

    z_scale_t = torch.tensor(1.0, device=device, dtype=torch.float32)
    lex_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    eng_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    res_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    rt_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)

    lang_sum = [0.0, 0.0, 0.0, 0.0]
    lang_cnt = [0, 0, 0, 0]
    ck_hashes_path = args.out / "checkpoints_hashes.json"
    ck_hashes: dict[str, dict] = (
        json.loads(ck_hashes_path.read_text(encoding="utf-8")) if ck_hashes_path.is_file() else {}
    )

    with (args.out / "log.jsonl").open("a" if start_step > 0 else "w", buffering=1, encoding="utf-8") as stream:
        for i in range(start_step, run_steps):
            step = i + 1
            frac = step / max(1.0, float(steps))
            do_log = step <= 3 or step % 100 == 0 or step in cuts or step == run_steps
            do_logit_probe = (
                args.logit_probe_every > 0
                and (step == 1 or step % args.logit_probe_every == 0 or step in cuts or step == run_steps)
            )

            net.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), device=device)
            bal_loads_acc = torch.zeros((cfg.num_hidden_layers, cfg.moe_experts), device=device, dtype=torch.float32)
            unw_acc = 0.0

            s_idx, e_idx = i * batch, step * batch
            tok_np = slice_wrap_2d(tok_mm, s_idx, e_idx, wrap_rows=distinct_rows)
            lid_np = slice_wrap_1d(lids, s_idx, e_idx, wrap_rows=distinct_rows)
            rbw_np = slice_wrap_1d(rbw_all, s_idx, e_idx, wrap_rows=distinct_rows)

            if frac <= 0.60:
                p = frac / 0.60
                w1 = slice_wrap_1d(rw_p1, s_idx, e_idx, wrap_rows=distinct_rows)
                rw_np = ((1.0 - p) + p * w1).astype(np.float32)
            elif frac <= 0.85:
                p = (frac - 0.60) / 0.25
                w1 = slice_wrap_1d(rw_p1, s_idx, e_idx, wrap_rows=distinct_rows)
                w2 = slice_wrap_1d(rw_p2, s_idx, e_idx, wrap_rows=distinct_rows)
                rw_np = ((1.0 - p) * w1 + p * w2).astype(np.float32)
            else:
                p = min(1.0, (frac - 0.85) / 0.15)
                w2 = slice_wrap_1d(rw_p2, s_idx, e_idx, wrap_rows=distinct_rows)
                w3 = slice_wrap_1d(rw_p3, s_idx, e_idx, wrap_rows=distinct_rows)
                rw_np = ((1.0 - p) * w2 + p * w3).astype(np.float32)

            z_scale = 1.0 - 0.5 * max(0.0, (frac - 0.60) / 0.40)
            ld, ed, rd, rtd = dropout_schedule(frac, enabled=not args.no_dropout)
            z_scale_t.fill_(z_scale)
            lex_drop_t.fill_(ld)
            eng_drop_t.fill_(ed)
            res_drop_t.fill_(rd)
            rt_drop_t.fill_(rtd)

            for m0 in range(0, batch, micro):
                m1 = m0 + micro
                b_tok = torch.from_numpy(tok_np[m0:m1]).to(device, dtype=torch.long, non_blocking=True)
                b_rw = torch.from_numpy(rw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                b_rbw = torch.from_numpy(rbw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.enable_grad():
                    part, tok_nll, b_loads = obj_fn(
                        b_tok[:, :-1],
                        b_tok[:, 1:],
                        row_weights=b_rw,
                        global_rw_norm=True,
                        z_loss_scale=z_scale_t,
                        router_row_weights=b_rbw,
                        lex_drop=lex_drop_t,
                        engram_drop=eng_drop_t,
                        resid_drop=res_drop_t,
                        routed_drop=rt_drop_t,
                        use_grouped_mm=True,
                    )
                    scaled = part * (micro / batch)
                scaled.backward()
                loss_acc += scaled.detach()
                bal_loads_acc += b_loads
                rn = tok_nll.mean(dim=-1).cpu().numpy()
                unw_acc += float(rn.mean()) * (micro / batch)
                for lv, nv in zip(lid_np[m0:m1], rn):
                    lang_sum[int(lv)] += float(nv)
                    lang_cnt[int(lv)] += 1

            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            grad_by_group = compute_group_grad_norms(opt) if do_log else None
            lr = opt.step(i, steps, track_ratios=do_log)

            f_end = args.router_freeze_frac
            f_start = max(0.0, f_end - 0.05)
            f_i = i / max(1, steps - 1)
            if f_i < f_start:
                gamma = args.router_gamma
            elif f_i < f_end:
                gamma = args.router_gamma * (f_end - f_i) / max(1e-6, f_end - f_start)
            else:
                gamma = 0.0
            net.apply_router_bias_update(bal_loads_acc, gamma)

            if ema_vals is not None:
                alpha = max(1.0 / step, ema_rate)
                torch._foreach_lerp_(ema_vals, params, alpha)

            if do_log:
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                now = time.monotonic()
                elapsed = elapsed_prev + (now - t0)
                dt_win = max(1e-6, now - last_log_t)
                dsteps_win = max(1, step - last_log_step)
                tok_s_inst = (dsteps_win * batch * SEQ_LEN) / dt_win
                tok_s_avg = (step * batch * SEQ_LEN) / max(1e-6, elapsed)
                last_log_t = now
                last_log_step = step

                loss_val = float(loss_acc)
                if not math.isfinite(loss_val):
                    raise RuntimeError(f"Non-finite loss detected at step {step}: {loss_val}")

                router_diag = compute_router_diagnostics(net, bal_loads_acc)
                logit_diag = None
                if do_logit_probe:
                    ids_probe = torch.from_numpy(tok_np[:2, :-1]).to(device, dtype=torch.long)
                    logit_diag = probe_logits_fp32(net, ids_probe)
                    if not logit_diag["finite"]:
                        raise RuntimeError(f"Non-finite logits detected at step {step}: {logit_diag}")

                rec = {
                    "step": step,
                    "tokens": step * batch * SEQ_LEN,
                    "loss": round(loss_val, 5),
                    "unw_nll": round(unw_acc, 5),
                    "lang_nll": {
                        l: round(lang_sum[k] / max(1, lang_cnt[k]), 5)
                        for k, l in enumerate(("es", "ca", "gl", "eu"))
                    },
                    "grad": round(float(grad), 4),
                    "grad_groups": grad_by_group,
                    "lr": round(lr, 7),
                    "lr_2d": round(opt.lr_2d_at(i, steps), 7),
                    "lr_3d": round(opt.lr_3d_at(i, steps), 7),
                    "drops": [round(ld, 3), round(ed, 3), round(rd, 3), round(rtd, 3)],
                    "sec": round(elapsed, 2),
                    "tok_s_inst": round(tok_s_inst, 1),
                    "tok_s_avg": round(tok_s_avg, 1),
                    "vram_gib": round(
                        (torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0,
                        2,
                    ),
                    "upd_weight_ratios": opt.last_diag,
                    "router_diag": router_diag,
                }
                if logit_diag is not None:
                    rec["logit_diag"] = logit_diag

                lang_sum, lang_cnt = [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]
                line = json.dumps(rec)
                print(line, file=stream)
                # Compact stdout line so terminal stays readable while log.jsonl keeps full per-layer JSON
                print(
                    f"step={step}/{run_steps} tok={rec['tokens']/1e6:.2f}M loss={rec['loss']:.4f} "
                    f"unw={rec['unw_nll']:.4f} grad={rec['grad']:.3f} lr2d={rec['lr_2d']:.6f} "
                    f"r_cv={router_diag['mean_cv']:.3f} bspan={router_diag['mean_bias_span']:.3f} "
                    f"tok/s={rec['tok_s_inst']:.0f} vram={rec['vram_gib']:.2f}GiB sec={rec['sec']:.1f}",
                    flush=True,
                )
                if step < run_steps and (time.monotonic() - last_save) >= 600.0:
                    save_snapshot(resume_file, step, elapsed, net, ema, opt)
                    last_save = time.monotonic()

            if step in cuts:
                ck_name = f"ck_{cuts[step]:03d}"
                export_sd = ema if ema is not None else net.state_dict()
                ck_hashes[ck_name] = save_hf_checkpoint_w7(net, export_sd, tok_path, args.out / ck_name)
                if args.save_raw_ck100 and cuts[step] == 100 and ema is not None:
                    ck_hashes["ck_100_raw"] = save_hf_checkpoint_w7(net, net.state_dict(), tok_path, args.out / "ck_100_raw")
                ck_hashes_path.write_text(json.dumps(ck_hashes, indent=2) + "\n", encoding="utf-8")
                print(f"Saved HF checkpoint {ck_name}", flush=True)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    total_sec = elapsed_prev + (time.monotonic() - t0)

    if resume_file.is_file() and run_steps == steps:
        shutil.rmtree(resume_file.parent, ignore_errors=True)

    tokens_done = run_steps * batch * SEQ_LEN
    resumen = {
        "preset": args.preset,
        "opt_2d": args.opt_2d,
        "optimizer": meta["optimizer"],
        "use_ademamix": bool(args.ademamix),
        "seed": args.seed,
        "steps_planned": steps,
        "steps_executed": run_steps,
        "tokens": tokens_done,
        "distinct_rows": min(run_steps * batch, wrap_rows),
        "filas_repetidas": max(0, run_steps * batch - wrap_rows),
        "epochs": round((run_steps * batch) / float(min(run_steps * batch, wrap_rows)), 4),
        "horas_gpu": round(total_sec / 3600.0, 4),
        "tokens_por_s": round(tokens_done / max(1e-6, total_sec), 1),
        "vram_max_gb": round((torch.cuda.max_memory_allocated() / 1e9) if device.startswith("cuda") else 0.0, 2),
        "vram_max_gib": round((torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0, 2),
        "code_sha256": code_hashes,
        "receta_sha256": meta["receta_sha256"],
        "checkpoints_hashes": ck_hashes,
        "budget_run": budget_run,
        "omitted_ops_audit": omitted_audit,
    }
    (args.out / "resumen.json").write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    print("RESUMEN_W7:", json.dumps(resumen), flush=True)
    gc.collect()
    return resumen


def main():
    args = build_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
