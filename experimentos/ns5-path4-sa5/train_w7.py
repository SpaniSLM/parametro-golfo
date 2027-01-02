# Modificación local de NS5 (2027-01-01). PathMoE, NorMuon espectral y ejecución con memoria acotada. Ver NOTICE.
"""Self-contained Wave 7 trainer (`alberti-v4`) for Parametro Minigolfo strict <=500k rule.

Key Wave 7 features:
- Strict sequential prefix over rows[0..wrap_rows-1] (`--wrap-rows 500000`, zero shuffling,
  never touches rows >= wrap_rows) with exact `filas_repetidas` accounting.
- 3-phase Domain Annealing calibrated for 1.5-1.6 epochs:
    0% -> 60%:  1.0 -> (0.60, 0.50, 1.60)
    60% -> 85%:     -> (0.90, 0.78, 4.50)
    85% -> 100%:    -> (0.98, 0.90, 6.20)
- Constant metric-aligned `wRouter` (lang_alpha=1.0, byte_beta=0.70, wiki_boost=1.0) from step 0.
- Epoch-coupled 0-D tensor dropout schedule (ZERO `torch.compile` recompiles!):
    0% -> 58%  (fresh):  lex/engram=0.08, resid=0.02, routed=0.02
    58% -> 88% (epoch2): lex/engram=0.12, resid=0.03, routed=0.04
    88% -> 100% (polish): linear anneal -> lex/engram=0.03, resid=0.00, routed=0.00
- WSD 1-sqrt 40% cooldown (`floor=0.005`), `EMA=0.0025`, `z_loss: 1e-4 -> 5e-5`.
- 100% honest FLOPs audit (`use_grouped_mm=False` in `FlopCounterMode`) verified before step 1!
- Exports self-contained HF checkpoints (`ck_010..ck_100` + optional `ck_100_raw`) with `modeling_w7.py`.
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
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_audit_w7 import MINIGOLFO_CAP, audit_flops_w7
from modeling_w7 import Gen27W7ForCausalLM, build_tokenizer_tables, make_w7_config
from optim_w7 import NorMuonW7Optim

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


    cache_dir.mkdir(parents=True, exist_ok=True)
    ready = cache_dir / f"shard_{shard}.json"
    tok_f = cache_dir / f"shard_{shard}_tokens.uint16"
    lang_f = cache_dir / f"shard_{shard}_lang.int8"
    wiki_f = cache_dir / f"shard_{shard}_wiki.uint8"
    if ready.is_file() and tok_f.is_file() and lang_f.is_file() and wiki_f.is_file():
        meta = json.loads(ready.read_text(encoding="utf-8"))
        return tok_f, lang_f, wiki_f, int(meta["num_rows"])

    fname = f"data/train-{shard:05d}-of-00004.parquet"
    p = Path(os.environ.get("MINIGOLFO_DATOS", "datos")) / fname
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


def load_val_proxy_if_exists(cache_dir: Path) -> dict | None:
    vp = cache_dir / "val_proxy_v1.npz"
    if not vp.is_file():
        return None
    z = np.load(vp)
    return {k: z[k] for k in ("tokens", "lids", "is_wiki", "row_bytes")}


@torch.no_grad()
def eval_val_proxy_w7(net: Gen27W7ForCausalLM, state_dict: dict, val_bundle: dict, device: str, batch_size: int = 16) -> dict:
    backup = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state_dict, strict=True)
    net.eval()
    toks, lids, is_w, row_bytes = (
        val_bundle["tokens"],
        val_bundle["lids"],
        val_bundle["is_wiki"],
        val_bundle["row_bytes"],
    )
    n = toks.shape[0]
    nll_sums = np.zeros(n, dtype=np.float64)
    for pos in range(0, n, batch_size):
        end = min(n, pos + batch_size)
        b_tok = torch.from_numpy(toks[pos:end]).to(device, dtype=torch.long)
        ids_in, y_tg = b_tok[:, :-1], b_tok[:, 1:]
        with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.no_grad():
            _, tok_nll, _ = net.objective(ids_in, y_tg, use_grouped_mm=True)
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


def save_hf_checkpoint_w7(net: Gen27W7ForCausalLM, state_dict: dict, tok_path: Path, dst: Path):
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    net.save_pretrained(tmp, state_dict=state_dict, safe_serialization=True, max_shard_size="400MB")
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


def save_snapshot(dst_file: Path, step: int, elapsed_s: float, net: Gen27W7ForCausalLM, ema: dict | None, opt):
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "model": {k: v.detach() for k, v in net.state_dict().items()},
        "ema": ({k: v.detach() for k, v in ema.items()} if ema is not None else None),
        "opt": opt.state_dict(),
        "rng": torch.get_rng_state(),
        "gpu_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }
    tmp = dst_file.with_name(dst_file.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst_file)


def load_snapshot(src_file: Path, net: Gen27W7ForCausalLM, ema: dict | None, opt, device: str):
    payload = torch.load(src_file, map_location="cpu", mmap=True, weights_only=True)
    net.load_state_dict(payload["model"], strict=True)
    if ema is not None and payload.get("ema") is not None:
        for k, v in payload["ema"].items():
            ema[k].copy_(v)
    opt.load_state_dict(payload["opt"], device)
    torch.set_rng_state(payload["rng"])
    if payload["gpu_rng"] is not None:
        torch.cuda.set_rng_state(payload["gpu_rng"])
    return int(payload["step"]), float(payload.get("elapsed_s", 0.0))


_CFG_PROHIBIDAS = {"attn_dim", "head_dim", "num_kv_heads", "num_attention_heads", "num_key_value_heads",
                  "vocab_size", "max_position_embeddings", "morph_vocab_size", "morph_nnz"}


def apply_cfg_overrides(cfg, items: list[str]) -> dict:
    """CervantesLabs --cfg CLAVE=VALOR: cambia un campo escalar de la config del preset antes de construir el modelo.

    Solo campos que ya existen, del mismo tipo (int/float/bool), y nunca los fijos o derivados de _CFG_PROHIBIDAS.
    El config.json del checkpoint HF se guarda desde net.config, así que la evaluación ve los mismos valores.
    """
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"--cfg necesita CLAVE=VALOR: {it!r}")
        k, v = (x.strip() for x in it.split("=", 1))
        if k in _CFG_PROHIBIDAS or not hasattr(cfg, k):
            raise ValueError(f"--cfg: campo no permitido o inexistente: {k!r}")
        old = getattr(cfg, k)
        if isinstance(old, bool):
            if v.lower() not in ("true", "false", "1", "0"):
                raise ValueError(f"--cfg {k}: se esperaba bool, no {v!r}")
            new = v.lower() in ("true", "1")
        elif isinstance(old, int):
            new = int(v)
        elif isinstance(old, float):
            new = float(v)
        else:
            raise ValueError(f"--cfg {k}: solo campos int/float/bool (es {type(old).__name__})")
        setattr(cfg, k, new)
        out[k] = new
    return out


def dropout_schedule(frac: float, enabled: bool = True, hold_final: bool = False) -> tuple[float, float, float, float]:
    """Epoch-coupled dropout schedule: (lex_drop, engram_drop, resid_drop, routed_drop).

    hold_final=True (CervantesLabs, --dropout-final hold) keeps the 58-88 % values until 100 %
    instead of the linear decay over the last 12 %; it changes nothing before frac 0.88.
    """
    if not enabled:
        return 0.0, 0.0, 0.0, 0.0
    if frac < 0.58:
        return 0.08, 0.08, 0.02, 0.02
    if frac < 0.88 or hold_final:
        return 0.12, 0.12, 0.03, 0.04
    p = min(1.0, max(0.0, (frac - 0.88) / 0.12))
    lex_d = 0.12 * (1.0 - p) + 0.03 * p
    eng_d = 0.12 * (1.0 - p) + 0.03 * p
    res_d = 0.03 * (1.0 - p)
    rt_d = 0.04 * (1.0 - p)
    return lex_d, eng_d, res_d, rt_d


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train Wave 7 alberti-v4 Minigolfo contenders")
    ap.add_argument("--preset", choices=("alberti_v4_a", "alberti_v4_b", "alberti_v4_b_moe128g"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("resultados/ns5-path4-cache"))
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-rows", type=int, default=800_000, help="Total training rows (e.g. 800000 = 1.60 ep)")
    ap.add_argument("--wrap-rows", type=int, default=500_000, help="Distinct sequential rows cap (<= 500000)")
    ap.add_argument("--batch", type=int, default=80)
    ap.add_argument("--micro", type=int, default=40)
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    ap.add_argument("--ademamix", action="store_true", help="Enable Safe Dense-Only AdEMAMix (alpha=3.0, beta3=0.995)")
    ap.add_argument("--ademamix-alpha", type=float, default=3.0)
    ap.add_argument("--ademamix-beta3", type=float, default=0.995)
    ap.add_argument("--lr-matrix", type=float, default=None)
    ap.add_argument("--lr-tokens", type=float, default=0.008)
    ap.add_argument("--lr-pairs", type=float, default=0.008)
    ap.add_argument("--lr-head", type=float, default=0.0016)
    ap.add_argument("--lr-scalar", type=float, default=0.006)
    ap.add_argument("--wd-matrix", type=float, default=0.025)
    ap.add_argument("--wd-tokens", type=float, default=0.0)
    ap.add_argument("--wd-pairs", type=float, default=0.03)
    ap.add_argument("--wd-head", type=float, default=0.015)
    ap.add_argument("--decay-frac", type=float, default=0.40)
    ap.add_argument("--lr-floor", type=float, default=0.005)
    ap.add_argument("--ema-rate", type=float, default=0.0025)
    ap.add_argument("--router-gamma", type=float, default=0.005)
    ap.add_argument("--router-freeze-frac", type=float, default=0.90)
    ap.add_argument("--no-dropout", action="store_true")
    ap.add_argument("--eval-proxy", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--save-raw-ck100", action="store_true")
    # CervantesLabs: ramas que solo cambian el final del entrenamiento (prefijo común + colas).
    ap.add_argument("--stop-at-step", type=int, default=0,
                    help="Si >0: al acabar ese paso guarda out/_rama/state_<paso>.pt y termina (prefijo para colas)")
    ap.add_argument("--dropout-final", choices=("decay", "hold"), default="decay",
                    help="decay (alberti-v4): baja el dropout en el 12 %% final; hold: mantiene los valores del 58-88 %%")
    ap.add_argument("--fast-ops", action="store_true")
    ap.add_argument("--audit-only", action="store_true", help="Contar FLOPs y salir antes de entrenar")
    ap.add_argument("--micro-after", type=int, default=0, help="steps completed with micro=1 before switching")
    ap.add_argument("--micro16-until", type=int, default=0,
                    help="last step at micro=16 before switching to the requested final microbatch")
    ap.add_argument("--cuda-gib", type=int, default=16)
    ap.add_argument("--require-resume", action="store_true")
    ap.add_argument("--sa-gamma", type=float, default=1.0)
    ap.add_argument("--cfg", action="append", default=[], metavar="CLAVE=VALOR",
                    help="Cambia un campo int/float/bool de la config del preset (repetible), p. ej. lex_buckets=131072")
    ap.add_argument("--expert-ns-iters", type=int, default=3,
                    help="Iteraciones de Newton-Schulz en los expertos 3D (alberti-v4: 3; con >=5 la última es de pulido)")
    ap.add_argument("--da-fase3", choices=("on", "off"), default="on",
                    help="on (alberti-v4): 3.ª fase de Domain Annealing (85-100 %%); off: mantiene los pesos de la fase 2")
    return ap


def include_prefix_cost(budget, prefix, micro16_until=0):
    """Fixed MorphEmbed cost is paid once per microbatch, including the initial segment."""
    b, m = budget["batch"], budget["micro"]
    schedule = [[1, prefix, 1]]
    if micro16_until:
        if not prefix < micro16_until < budget["steps"] or b % 16:
            raise ValueError("Invalid intermediate microbatch schedule")
        schedule.append([prefix + 1, micro16_until, 16])
    schedule.append([(micro16_until or prefix) + 1, budget["steps"], m])
    extra = budget["breakdown"]["micro_fixed_morph"] * sum(
        (b // size - b // m) * (last - first + 1) for first, last, size in schedule
    )
    budget["breakdown"]["model_and_attn"] += extra
    budget["micro_schedule"] = schedule
    budget["prefix_extra_in_model_and_attn"] = extra
    budget["flops_extended_causal"] += extra
    reported = max(budget["flops_6nd_active"], budget["flops_extended_causal"])
    budget["flops_reported"] = reported
    budget["within_minigolfo_cap"] = reported <= MINIGOLFO_CAP
    budget["margin_pct"] = round(100 * (1 - reported / MINIGOLFO_CAP), 3)


def run_training(args: argparse.Namespace) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.cuda_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    args.out.mkdir(parents=True, exist_ok=True)
    batch = args.batch
    micro = min(args.micro, batch)
    while batch % micro != 0 and micro > 1:
        micro -= 1
    steps = args.max_rows // batch
    if not 0 <= args.micro_after < steps:
        raise ValueError("Invalid change point")
    if args.micro16_until and not (0 < args.micro_after < args.micro16_until < steps and batch % 16 == 0):
        raise ValueError("Invalid second change point")
    if args.micro_after and (micro != args.micro or micro < 2):
        raise ValueError("Expected a microbatch divisor > 1")
    total_rows = steps * batch
    wrap_rows = int(args.wrap_rows)
    assert 0 < wrap_rows <= 500_000, f"wrap_rows must be in (0, 500000], got {wrap_rows}"
    distinct_rows = min(total_rows, wrap_rows)
    filas_repetidas = max(0, total_rows - distinct_rows)

    tok_path = ensure_tokenizer(args.cache_dir)
    vocab = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
    tok_tables = build_tokenizer_tables(vocab)

    tok_mm, lids, is_wiki = open_shard0_prefix(args.cache_dir, distinct_rows)

    # 3-phase Domain Annealing targets:
    # Phase 1 (0 -> 60%):  1.0 -> (0.60, 0.50, 1.60)
    # Phase 2 (60 -> 85%):     -> (0.90, 0.78, 4.50)
    # Phase 3 (85 -> 100%):    -> (0.98, 0.90, 6.20)
    rw_p1 = compute_row_weights(lids, is_wiki, lang_alpha=0.60, byte_lang_beta=0.50, wiki_boost=1.60)
    rw_p2 = compute_row_weights(lids, is_wiki, lang_alpha=0.90, byte_lang_beta=0.78, wiki_boost=4.50)
    rw_p3 = compute_row_weights(lids, is_wiki, lang_alpha=0.98, byte_lang_beta=0.90, wiki_boost=6.20)
    # Constant wRouter weights from step 0 (40/20/20/20 x byte^0.70, no wiki distortion)
    rbw_all = compute_row_weights(lids, is_wiki, lang_alpha=1.0, byte_lang_beta=0.70, wiki_boost=1.0)

    val_bundle = load_val_proxy_if_exists(args.cache_dir) if args.eval_proxy else None

    torch.manual_seed(args.seed)
    cfg = make_w7_config(
        args.preset,
        morph_vocab_size=int(tok_tables["morph_vocab_size"]),
        morph_nnz=int(tok_tables["morph_nnz"]),
    )
    cfg_overrides = apply_cfg_overrides(cfg, args.cfg)
    if cfg_overrides:
        print(f"CFG_OVERRIDES {cfg_overrides}", flush=True)
    net = Gen27W7ForCausalLM(cfg).to(device).train()
    net.load_tokenizer_tables(tok_tables)

    # Batch-scaled default LR for NorMuon
    def_lr_m = 0.0135 if batch >= 72 else 0.0125
    lr_m = args.lr_matrix if args.lr_matrix is not None else def_lr_m
    opt = NorMuonW7Optim(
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
        expert_ns_iters=int(args.expert_ns_iters),
        warmup=max(1, round(30 * (64.0 / batch))),
        ramp=max(1, round(600 * (64.0 / batch))),
        decay_frac=args.decay_frac,
        decay_shape="sqrt",
        floor=args.lr_floor,
        cautious_wd=True,
        use_ademamix=args.ademamix,
        ademamix_alpha=args.ademamix_alpha,
        ademamix_beta3=args.ademamix_beta3,
    )

    opt.sa_max = args.sa_gamma
    ema_rate = float(args.ema_rate)
    use_ema = ema_rate > 0.0


    # 100% honest FLOPs audit BEFORE training starts!
    budget_run = audit_flops_w7(net, opt, batch, micro, steps, SEQ_LEN, device, use_ema=use_ema)
    if args.micro_after:
        for layer in net.layers:
            layer.balance_per_row = True
        include_prefix_cost(budget_run, args.micro_after, args.micro16_until)
    print("BUDGET_W7_RUN:", json.dumps(budget_run), flush=True)
    if not budget_run["within_minigolfo_cap"]:
        raise ValueError(
            f"Wave 7 preset {args.preset} exceeds Minigolfo 3e17 FLOPs cap: "
            f"{budget_run['flops_reported']} > {MINIGOLFO_CAP}"
        )

    if args.audit_only:
        return budget_run

    start_step, elapsed_prev = 0, 0.0
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    # Install only in this process after the audit. HF export uses the original forward.
    import modeling_w7
    from compact import CompactSpline
    modeling_w7.apply_spline_kan7 = CompactSpline.apply
    if args.fast_ops and (not args.micro_after or args.require_resume):
        from fast_ops import install
        install()
    ema = {k: v.clone() for k, v in net.state_dict().items()} if use_ema else None
    resume_file = args.out / "_resume" / "state.pt"
    if args.require_resume and not resume_file.is_file():
        raise FileNotFoundError(resume_file)
    if resume_file.is_file():
        start_step, elapsed_prev = load_snapshot(resume_file, net, ema, opt, device)
        print(f"RESUMED from step {start_step}/{steps}", flush=True)

    if args.require_resume:
        previous = json.loads((args.out / "receta.json").read_text())
        for key, value in (("seed", args.seed), ("steps", steps), ("batch", batch),
                           ("expert_ns_iters", args.expert_ns_iters), ("sa_max", args.sa_gamma),
                           ("cfg_overrides", cfg_overrides), ("ema_rate", ema_rate)):
            if previous[key] != value:
                raise ValueError(f"Different {key} in snapshot recipe")
        last = json.loads((args.out / "log.jsonl").read_text().splitlines()[-1])
        if last["step"] != start_step or start_step < args.micro_after:
            raise ValueError("Resume step differs from last logged step or precedes switch")
        if args.micro16_until:
            if start_step < args.micro16_until or previous["micro_after"] != args.micro_after:
                raise ValueError("Snapshot does not match the first switch")
            for line in (args.out / "log.jsonl").read_text().splitlines():
                r = json.loads(line)
                expected = 1 if r["step"] <= args.micro_after else (16 if r["step"] <= args.micro16_until else micro)
                if r.get("micro", 1) != expected:
                    raise ValueError(f"Different microbatch at step {r['step']}")
        if opt.ademamix is not None and opt.ademamix.step_count != start_step:
            raise ValueError("Optimizer step mismatch")
    cut_pcts = [int(x) for x in args.cuts.split(",") if x.strip()]
    cuts = {max(1, steps * p // 100): p for p in cut_pcts}

    use_compile = (not args.no_compile) and device.startswith("cuda")
    obj_fn = torch.compile(net.objective, dynamic=False) if use_compile else net.objective

    meta = {
        "preset": args.preset,
        "sa_max": args.sa_gamma,
        "optimizer": "normuon_w7+safe_ademamix" if args.ademamix else "normuon_w7",
        "use_ema": use_ema,
        "ema_rate": ema_rate,
        "seed": args.seed,
        "batch": batch,
        "micro": micro,
        "micro_after": args.micro_after,
        "micro16_until": args.micro16_until,
        "balance_per_row": bool(args.micro_after),
        "fast_ops": args.fast_ops,
        "steps": steps,
        "tokens": total_rows * SEQ_LEN,
        "distinct_rows": distinct_rows,
        "filas_repetidas": filas_repetidas,
        "wrap_rows": wrap_rows,
        "epochs": round(total_rows / float(distinct_rows), 4),
        "dropout_enabled": not args.no_dropout,
        "cfg_overrides": cfg_overrides,
        "dropout_final": args.dropout_final,
        "da_fase3": args.da_fase3,
        "stop_at_step": int(args.stop_at_step),
        "expert_ns_iters": int(args.expert_ns_iters),
        "reanudado_desde_paso": int(start_step),
        "budget_run": budget_run,
        "config": cfg.to_dict(),
    }
    recipe_tmp = args.out / "receta.json.tmp"
    recipe_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    recipe_tmp.replace(args.out / "receta.json")

    sd_ref = net.state_dict()
    float_keys = [k for k, v in sd_ref.items() if v.is_floating_point()]
    params = [sd_ref[k] for k in float_keys]
    ema_vals = [ema[k] for k in float_keys] if ema is not None else None
    t0 = time.monotonic()
    last_save = t0

    # Pre-allocated 0-D schedule tensors (mutated via .fill_ -> ZERO torch.compile recompiles!)
    z_scale_t = torch.tensor(1.0, device=device, dtype=torch.float32)
    lex_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    eng_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    res_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    rt_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)

    lang_sum = [0.0, 0.0, 0.0, 0.0]
    lang_cnt = [0, 0, 0, 0]

    with (args.out / "log.jsonl").open("a" if start_step > 0 else "w", buffering=1, encoding="utf-8") as stream:
        for i in range(start_step, steps):
            step = i + 1
            micro = 1 if i < args.micro_after else meta["micro"]
            if args.micro_after <= i < args.micro16_until:
                micro = 16
            if args.fast_ops and args.micro_after and i == args.micro_after and not args.require_resume:
                from fast_ops import install
                install()
            frac = step / max(1.0, float(steps))
            net.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), device=device)
            bal_loads_acc = torch.zeros((cfg.num_hidden_layers, cfg.moe_experts), device=device, dtype=torch.float32)
            unw_acc = 0.0

            s_idx, e_idx = i * batch, step * batch
            tok_np = slice_wrap_2d(tok_mm, s_idx, e_idx, wrap_rows=distinct_rows)
            lid_np = slice_wrap_1d(lids, s_idx, e_idx, wrap_rows=distinct_rows)
            rbw_np = slice_wrap_1d(rbw_all, s_idx, e_idx, wrap_rows=distinct_rows)

            # 3-phase Domain Annealing
            if frac <= 0.60:
                p = frac / 0.60
                w1 = slice_wrap_1d(rw_p1, s_idx, e_idx, wrap_rows=distinct_rows)
                rw_np = ((1.0 - p) + p * w1).astype(np.float32)
            elif frac <= 0.85:
                p = (frac - 0.60) / 0.25
                w1 = slice_wrap_1d(rw_p1, s_idx, e_idx, wrap_rows=distinct_rows)
                w2 = slice_wrap_1d(rw_p2, s_idx, e_idx, wrap_rows=distinct_rows)
                rw_np = ((1.0 - p) * w1 + p * w2).astype(np.float32)
            elif args.da_fase3 == "off":
                # CervantesLabs --da-fase3 off: se quedan los pesos de fila de la fase 2 hasta el final.
                rw_np = slice_wrap_1d(rw_p2, s_idx, e_idx, wrap_rows=distinct_rows).astype(np.float32)
            else:
                p = min(1.0, (frac - 0.85) / 0.15)
                w2 = slice_wrap_1d(rw_p2, s_idx, e_idx, wrap_rows=distinct_rows)
                w3 = slice_wrap_1d(rw_p3, s_idx, e_idx, wrap_rows=distinct_rows)
                rw_np = ((1.0 - p) * w2 + p * w3).astype(np.float32)

            z_scale = 1.0 - 0.5 * max(0.0, (frac - 0.60) / 0.40)
            ld, ed, rd, rtd = dropout_schedule(frac, enabled=not args.no_dropout,
                                               hold_final=(args.dropout_final == "hold"))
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
            lr = opt.step(i, steps)
            net.zero_grad(set_to_none=True)

            # Aux-loss-free router bias update (linearly decays 85%->90%, frozen >=90%)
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

            if step <= start_step + 3 or step % 10 == 0 or step in cuts or step == steps:
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                elapsed = elapsed_prev + (time.monotonic() - t0)
                rec = {
                    "step": step,
                    "micro": micro,
                    "segment_step": step-start_step,
                    "segment_seconds": round(elapsed-elapsed_prev, 3),
                    "tokens": step * batch * SEQ_LEN,
                    "loss": round(float(loss_acc), 5),
                    "timestamp": int(time.time() * 1000),
                    "gamma": opt.sa_gamma,
                    "experts_unused": int((bal_loads_acc == 0).sum()),
                    "load_entropy": float(torch.special.entr(
                        torch.nn.functional.normalize(bal_loads_acc, p=1, dim=-1)).sum(-1).mean()),
                    "unw_nll": round(unw_acc, 5),
                    "lang_nll": {
                        l: round(lang_sum[k] / max(1, lang_cnt[k]), 5)
                        for k, l in enumerate(("es", "ca", "gl", "eu"))
                    },
                    "grad": round(float(grad), 4),
                    "lr": round(lr, 7),
                    "drops": [round(ld, 3), round(ed, 3), round(rd, 3), round(rtd, 3)],
                    "sec": round(elapsed, 2),
                    "vram_gib": round(
                        (torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0,
                        2,
                    ),
                }
                lang_sum, lang_cnt = [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]
                line = json.dumps(rec)
                print(line, file=stream)
                print(line, flush=True)
                if step < steps and (time.monotonic() - last_save) >= 1800.0:
                    save_snapshot(resume_file, step, elapsed, net, ema, opt)
                    last_save = time.monotonic()

            if step in cuts:
                ck_name = f"ck_{cuts[step]:03d}"
                export_sd = ema if ema is not None else net.state_dict()
                save_hf_checkpoint_w7(net, export_sd, tok_path, args.out / ck_name)
                if args.save_raw_ck100 and cuts[step] == 100 and ema is not None:
                    save_hf_checkpoint_w7(net, net.state_dict(), tok_path, args.out / "ck_100_raw")
                print(f"Saved HF checkpoint {ck_name}", flush=True)

            if args.stop_at_step > 0 and step == args.stop_at_step and step < steps:
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                elapsed_rama = elapsed_prev + (time.monotonic() - t0)
                rama_file = args.out / "_rama" / f"state_{step}.pt"
                save_snapshot(rama_file, step, elapsed_rama, net, ema, opt)
                print(f"RAMA_GUARDADA paso={step} fichero={rama_file} sec={elapsed_rama:.1f}", flush=True)
                return {"rama": step, "fichero": str(rama_file), "elapsed_s": elapsed_rama}

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    total_sec = elapsed_prev + (time.monotonic() - t0)

    proxy_res = None
    if val_bundle is not None:
        proxy_res = {"main": eval_val_proxy_w7(net, ema if ema is not None else net.state_dict(), val_bundle, device)}
        if ema is not None:
            proxy_res["raw"] = eval_val_proxy_w7(net, net.state_dict(), val_bundle, device)
        print("PROXY_EVAL:", json.dumps(proxy_res), flush=True)

    if resume_file.is_file():
        shutil.rmtree(resume_file.parent, ignore_errors=True)

    resumen = {
        "preset": args.preset,
        "sa_max": args.sa_gamma,
        "optimizer": meta["optimizer"],
        "tokens": total_rows * SEQ_LEN,
        "distinct_rows": distinct_rows,
        "filas_repetidas": filas_repetidas,
        "epochs": meta["epochs"],
        "horas_gpu": round(total_sec / 3600.0, 4),
        "tokens_por_s": round((total_rows * SEQ_LEN) / max(1e-6, total_sec), 1),
        "vram_max_gb": round((torch.cuda.max_memory_allocated() / 1e9) if device.startswith("cuda") else 0.0, 2),
        "budget_run": budget_run,
        "proxy_eval": proxy_res,
        "cfg_overrides": cfg_overrides,
        "expert_ns_iters": int(args.expert_ns_iters),
        "dropout_final": args.dropout_final,
        "da_fase3": args.da_fase3,
        "reanudado_desde_paso": int(start_step),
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
