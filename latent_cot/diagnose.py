#!/usr/bin/env python3
"""Mechanistic & Test-Time Compute diagnostics for a trained LatentCoTGPT v2 checkpoint.

Runs AFTER official Minigolfo training and lm_eval on ck_100 in matching FP32 precision:
1. Held-out exam BPB sweeps (exact prefix_token_id=1 rolling windows on bpb_{lang}.jsonl):
   - normal (default adaptive routing, capturing exact active masks)
   - k0_disabled (Pass 0 only)
   - k1_only (at most 1 latent thought step)
   - no_cross_pos_kv_same_masks (replays identical captured routing masks with cross-pos latent KV off)
   - matched_random_same_weights (random routing calibrated to realized exam rates on same weights)
   - Test-time scaling: standardized tau_offset in [+0.4, -0.2, -0.4] (cap relaxed) & force_all
2. Per-depth breakdown (0 vs 1 vs 2 latent steps):
   - Pass-0 entropy, Pass-0 NLL, Final NLL, actual thinking gain Delta_NLL
   - Concrete ES/CA/GL/EU token traces showing what tokens opened/closed latent CoT!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
EXAM_DIR = ROOT / "evals/bpb_heldout/data"


def load_exam_docs() -> dict[str, list[dict]]:
    docs = {}
    for lang in ("es", "ca", "gl", "eu"):
        p = EXAM_DIR / f"bpb_{lang}.jsonl"
        if not p.is_file():
            raise FileNotFoundError(f"Expected heldout exam file {p}")
        docs[lang] = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return docs


@torch.no_grad()
def score_docs_bpb(
    model,
    tok,
    docs_by_lang: dict[str, list[dict]],
    capture_masks: bool = False,
    replay_masks: dict[tuple[str, int, int], list[torch.Tensor]] | None = None,
    **overrides,
) -> dict:
    """Exact prefix_token_id=1 rolling window BPB in FP32 (matching official lm_eval precision)."""
    model.eval()
    device = next(model.parameters()).device
    cfg = model.config
    orig = (
        cfg.eval_max_latent_steps,
        cfg.eval_tau_offset,
        cfg.eval_force_all_latent,
        cfg.eval_disable_cross_pos_latent_kv,
        cfg.eval_disable_capacity_cap,
        cfg.router_mode,
        cfg.eval_random_seed,
        list(cfg.target_latent_rates),
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)

    ctx = cfg.max_position_embeddings
    prefix_id = 1
    k_max = cfg.max_latent_steps
    lang_res = {}
    total_step_counts = [0] * k_max
    total_scored_toks = 0
    captured: dict[tuple[str, int, int], list[torch.Tensor]] = {}
    global_win_idx = 0

    for lang, docs in docs_by_lang.items():
        total_nll_nats = 0.0
        total_bytes = 0
        lang_toks = 0
        lang_step_counts = [0] * k_max
        for doc_idx, doc in enumerate(docs):
            text = doc["text"]
            total_bytes += len(text.encode("utf-8"))
            ids = tok.encode(text, add_special_tokens=False)
            if not ids:
                continue
            seq = [prefix_id] + ids
            n_targets = len(ids)
            pos = 0
            win_idx = 0
            while pos < n_targets:
                if pos + ctx <= n_targets:
                    win_start = pos
                    score_from = 0
                    win_end = pos + ctx
                else:
                    win_end = n_targets
                    win_start = max(0, win_end - ctx)
                    score_from = pos - win_start
                inp = torch.tensor([seq[win_start:win_end]], dtype=torch.long, device=device)
                tgt = torch.tensor([seq[win_start + 1 : win_end + 1]], dtype=torch.long, device=device)
                key = (lang, doc_idx, win_idx)
                forced = replay_masks[key] if replay_masks is not None else None
                out = model(
                    inp,
                    return_latent_stats=True,
                    forced_active_masks=forced,
                    row_offset=global_win_idx,
                )
                logits = out.logits[:, score_from:, :]
                tgt_s = tgt[:, score_from:]
                nll = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    tgt_s.reshape(-1),
                    reduction="sum",
                )
                total_nll_nats += float(nll.item())
                n_sc = tgt_s.numel()
                lang_toks += n_sc
                total_scored_toks += n_sc
                steps_taken = model._last_stats["steps_taken"]
                st_s = steps_taken[:, score_from:]
                for k_i in range(k_max):
                    c = int((st_s >= (k_i + 1)).sum().item())
                    lang_step_counts[k_i] += c
                    total_step_counts[k_i] += c
                if capture_masks:
                    captured[key] = [m.cpu() for m in model._last_stats.get("active_masks", [])]
                pos = win_end
                win_idx += 1
                global_win_idx += 1
        bpb = (total_nll_nats / math.log(2.0)) / total_bytes
        lang_res[lang] = {
            "bpb": round(bpb, 5),
            "rates": [round(c / max(lang_toks, 1), 4) for c in lang_step_counts],
            "mean_steps": round(sum(lang_step_counts) / max(lang_toks, 1), 4),
        }

    pesos = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
    weighted = sum(pesos[l] * lang_res[l]["bpb"] for l in pesos)
    (
        cfg.eval_max_latent_steps,
        cfg.eval_tau_offset,
        cfg.eval_force_all_latent,
        cfg.eval_disable_cross_pos_latent_kv,
        cfg.eval_disable_capacity_cap,
        cfg.router_mode,
        cfg.eval_random_seed,
        cfg.target_latent_rates,
    ) = orig
    res = {
        "weighted_bpb": round(weighted, 5),
        "per_lang": lang_res,
        "overall_rates": [round(c / max(total_scored_toks, 1), 4) for c in total_step_counts],
        "overall_mean_steps": round(sum(total_step_counts) / max(total_scored_toks, 1), 4),
    }
    if capture_masks:
        res["_masks"] = captured
    return res


@torch.no_grad()
def analyze_token_routing(model, tok, docs_by_lang: dict[str, list[dict]]) -> dict:
    """Measure Pass-0 entropy, Pass-0 NLL, Final NLL, and concrete token examples per latent depth."""
    model.eval()
    device = next(model.parameters()).device
    k_max = model.config.max_latent_steps
    by_depth = {
        k: {"count": 0, "nll_k0": 0.0, "nll_final": 0.0, "ent_k0": 0.0}
        for k in range(k_max + 1)
    }
    examples = {}

    for lang in ("es", "ca", "gl", "eu"):
        for d_idx, doc in enumerate(docs_by_lang[lang][:25]):
            max_len = 220 if d_idx == 0 else 512
            ids = tok.encode(doc["text"], add_special_tokens=False)[:max_len]
            if len(ids) < 10:
                continue
            seq = [1] + ids
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor([seq[1:]], dtype=torch.long, device=device)

            model.config.eval_max_latent_steps = 0
            logits0 = model(inp).logits.float()
            model.config.eval_max_latent_steps = None
            logits_f = model(inp, return_latent_stats=True).logits.float()
            steps_taken = model._last_stats["steps_taken"][0].cpu().tolist()

            p0 = F.softmax(logits0[0], dim=-1)
            ent0 = (-(p0 * torch.log(p0.clamp_min(1e-9))).sum(dim=-1)).cpu().tolist()
            nll0 = F.cross_entropy(logits0[0], tgt[0], reduction="none").cpu().tolist()
            nllf = F.cross_entropy(logits_f[0], tgt[0], reduction="none").cpu().tolist()

            tok_trace = []
            for i, st in enumerate(steps_taken):
                d_ent = by_depth[st]
                d_ent["count"] += 1
                d_ent["nll_k0"] += nll0[i]
                d_ent["nll_final"] += nllf[i]
                d_ent["ent_k0"] += ent0[i]
                if d_idx == 0 and i < 80:
                    tok_trace.append({
                        "pos": i,
                        "input_tok": tok.decode([seq[i]]),
                        "target_tok": tok.decode([seq[i + 1]]),
                        "latent_steps": st,
                        "ent_k0": round(ent0[i], 3),
                        "nll_k0": round(nll0[i], 3),
                        "nll_final": round(nllf[i], 3),
                        "gain": round(nll0[i] - nllf[i], 3),
                    })
            if d_idx == 0:
                examples[lang] = tok_trace

    depth_summary = {}
    for k, v in by_depth.items():
        c = max(v["count"], 1)
        depth_summary[f"depth_{k}"] = {
            "count": v["count"],
            "mean_ent_k0": round(v["ent_k0"] / c, 4),
            "mean_nll_k0": round(v["nll_k0"] / c, 4),
            "mean_nll_final": round(v["nll_final"] / c, 4),
            "mean_thinking_gain_nats": round((v["nll_k0"] - v["nll_final"]) / c, 5),
        }
    return {"by_depth": depth_summary, "examples": examples}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("highest")
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, trust_remote_code=True).to(device).eval()
    docs = load_exam_docs()
    k_max = model.config.max_latent_steps

    sweeps = {}
    normal_full = score_docs_bpb(model, tok, docs, capture_masks=(k_max > 0))
    masks = normal_full.pop("_masks", None)
    sweeps["normal"] = normal_full
    if k_max > 0:
        sweeps["k0_disabled"] = score_docs_bpb(model, tok, docs, eval_max_latent_steps=0)
        if k_max >= 2:
            sweeps["k1_only"] = score_docs_bpb(model, tok, docs, eval_max_latent_steps=1)
        sweeps["no_cross_pos_kv_same_masks"] = score_docs_bpb(
            model,
            tok,
            docs,
            eval_disable_cross_pos_latent_kv=True,
            replay_masks=masks,
        )
        if model.config.router_mode != "random":
            matched_rates = [max(r, 1e-4) for r in normal_full["overall_rates"]]
            for i in range(1, len(matched_rates)):
                matched_rates[i] = min(matched_rates[i], matched_rates[i - 1])
            sweeps["matched_random_same_weights"] = score_docs_bpb(
                model,
                tok,
                docs,
                router_mode="random",
                target_latent_rates=matched_rates,
                eval_random_seed=101,
            )
            sweeps["ttc_tau_p04_uncapped"] = score_docs_bpb(
                model, tok, docs, eval_tau_offset=0.4, eval_disable_capacity_cap=True
            )
            sweeps["ttc_tau_m02_uncapped"] = score_docs_bpb(
                model, tok, docs, eval_tau_offset=-0.2, eval_disable_capacity_cap=True
            )
            sweeps["ttc_tau_m04_uncapped"] = score_docs_bpb(
                model, tok, docs, eval_tau_offset=-0.4, eval_disable_capacity_cap=True
            )
            sweeps["ttc_force_all"] = score_docs_bpb(
                model, tok, docs, eval_force_all_latent=True, eval_disable_capacity_cap=True
            )

    routing = analyze_token_routing(model, tok, docs) if k_max > 0 else {}
    report = {
        "checkpoint": str(args.checkpoint),
        "precision": "fp32",
        "max_latent_steps": k_max,
        "router_mode": model.config.router_mode,
        "layers_layout": [
            model.config.num_prelude_layers,
            model.config.num_core_layers,
            model.config.num_coda_layers,
        ],
        "target_latent_rates": list(model.config.target_latent_rates),
        "tau": [round(v, 4) for v in model.tau.detach().cpu().tolist()],
        "score_std": [round(v, 4) for v in model.score_std.detach().cpu().tolist()],
        "bpb_sweeps": sweeps,
        "routing_analysis": routing,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("=== DIAGNOSTICS SUMMARY ===", flush=True)
    for k, v in sweeps.items():
        print(
            f"  {k:28s}: weighted_bpb={v['weighted_bpb']:.5f} | mean_steps={v['overall_mean_steps']:.4f} | rates={v['overall_rates']}",
            flush=True,
        )
    if routing:
        print("  by_depth:", json.dumps(routing["by_depth"]), flush=True)


if __name__ == "__main__":
    main()
