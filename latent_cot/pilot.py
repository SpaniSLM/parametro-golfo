#!/usr/bin/env python3
"""Lean, high-signal H200 Pilot v3 (57.6M tokens = 1,800 steps at batch=32).

Compares TWO clean iso-FLOP candidates:
1. `v3_dense_12L_muon`: matched modern dense Transformer control (12L, 79.84M unique/exec)
2. `v3_adaptive_gain`: 2 Prelude + 4 Shared Adaptive Horizontal-Latent Core + 2 Dense Coda
   (57.45M unique / 77.78M worst-case exec; 62% / 12% adaptive rates; detached coda-probe gain router)

Evaluates on disjoint unseen tail slices (`tail_256`, `calib_256`, `tail_512`) with:
- Paired bootstrap 95% CIs on L0-L_normal, L0-L1, L1-L2, horizontal KV (replaying exact masks),
  learned vs calibrated matched-rate random routing, AND learned vs frozen-init router direction!
- Gain & active coverage by router-score decile
- Uncapped test-time compute scaling sweep (+0.4, 0.0, -0.2, -0.4, force_all)
- FP32 confirmation of all decisive interventions on `tail_512` (matching official lm_eval precision!)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .train import BATCH, ROOT, load_minigolfo_rows, train_run

DEFAULT_PILOT_RECIPES = [
    "v3_dense_12L_muon",
    "v3_adaptive_gain",
]

ARCHIVED_BASELINE_256_NLL = 5.23332


def paired_bootstrap_ci(
    a_rows: np.ndarray, b_rows: np.ndarray, n_boot: int = 2000, seed: int = 101
) -> dict:
    diff = a_rows - b_rows
    mean = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    samples = diff[idx].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"mean": round(mean, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)]}


@torch.no_grad()
def eval_rows_detailed(
    net,
    eval_rows: np.ndarray,
    microbatch: int = 32,
    use_bf16: bool = True,
    collect_tok_nll: bool = False,
    collect_router_scores: bool = False,
    capture_masks: bool = False,
    replay_masks: list[list[torch.Tensor]] | None = None,
    base_row_offset: int = 0,
    **eval_overrides,
) -> dict:
    net.eval()
    cfg = net.config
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
    for k, v in eval_overrides.items():
        setattr(cfg, k, v)

    k_max = cfg.max_latent_steps
    row_nlls: list[float] = []
    step_valid = [0] * k_max
    step_padded = [0] * k_max
    total_toks = 0
    all_scores_k1: list[np.ndarray] = []
    all_active_k1: list[np.ndarray] = []
    all_tok_nll: list[np.ndarray] = []
    captured_masks: list[list[torch.Tensor]] = []

    prev_prec = torch.get_float32_matmul_precision()
    if not use_bf16:
        torch.set_float32_matmul_precision("highest")
    try:
        need_stats = collect_router_scores or capture_masks
        chunk_idx = 0
        for start in range(0, len(eval_rows), microbatch):
            chunk = torch.from_numpy(eval_rows[start : start + microbatch].astype(np.int64)).cuda()
            x_in, y_tgt = chunk[:, :-1], chunk[:, 1:]
            forced = replay_masks[chunk_idx] if replay_masks is not None else None
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = net(
                    x_in,
                    return_latent_stats=need_stats,
                    forced_active_masks=forced,
                    row_offset=base_row_offset + start,
                ).logits
            tok_nll = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), y_tgt.reshape(-1), reduction="none"
            ).view_as(y_tgt)
            row_nlls.extend(tok_nll.mean(dim=1).cpu().tolist())
            total_toks += y_tgt.numel()
            st = net._last_stats
            for k_i, c in enumerate(st["step_counts"]):
                step_valid[k_i] += c
            for k_i, pc in enumerate(st["step_padded_counts"]):
                step_padded[k_i] += pc
            if collect_tok_nll:
                all_tok_nll.append(tok_nll.float().cpu().numpy().reshape(-1))
            if collect_router_scores and k_max > 0 and st.get("router_scores"):
                all_scores_k1.append(st["router_scores"][0].float().cpu().numpy().reshape(-1))
                if st.get("active_masks"):
                    all_active_k1.append(st["active_masks"][0].cpu().numpy().reshape(-1))
            if capture_masks:
                captured_masks.append([m.cpu() for m in st.get("active_masks", [])])
            chunk_idx += 1
    finally:
        if not use_bf16:
            torch.set_float32_matmul_precision(prev_prec)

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

    arr = np.array(row_nlls, dtype=np.float64)
    v_rates = [round(c / float(max(total_toks, 1)), 5) for c in step_valid]
    p_rates = [round(c / float(max(total_toks, 1)), 5) for c in step_padded]
    res = {
        "nll": round(float(arr.mean()), 5),
        "valid_rates": v_rates,
        "padded_rates": p_rates,
        "mean_latent_steps": round(sum(v_rates), 5),
        "_row_nlls": arr,
    }
    if collect_tok_nll and all_tok_nll:
        res["_tok_nll"] = np.concatenate(all_tok_nll)
    if collect_router_scores and all_scores_k1:
        res["_scores_k1"] = np.concatenate(all_scores_k1)
        if all_active_k1:
            res["_active_k1"] = np.concatenate(all_active_k1)
    if capture_masks:
        res["_masks"] = captured_masks
    return res


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


@torch.no_grad()
def _eval_frozen_init_router(
    net,
    eval_rows: np.ndarray,
    calib_rows: np.ndarray,
    target_rates: list[float],
    microbatch: int,
    use_bf16: bool,
    base_row_offset: int,
) -> dict:
    """Evaluate exact same trained backbone weights with the frozen initial random router direction
    (calibrated on calib_rows to match realized learned rates!)."""
    orig_w = [p.detach().clone() for p in net.router_parameters()]
    orig_tau = net.tau.detach().clone()
    orig_std = net.score_std.detach().clone()

    # Reconstruct exact initial router weights from deterministic init seed 1337
    gen = torch.Generator(device="cpu").manual_seed(1337)
    _ = torch.empty_like(net.thought_emb, device="cpu").normal_(0.0, net.config.thought_emb_init_std, generator=gen)
    for proj in net.router_proj:
        proj.weight.copy_(
            torch.empty_like(proj.weight, device="cpu").normal_(0.0, net.config.router_init_std, generator=gen).to(proj.weight.device)
        )

    # Calibrate tau for frozen init router on calib_rows to match target_rates
    prev_r = 1.0
    for k_i, r_tgt in enumerate(target_rates):
        cond_r = min(max(r_tgt / max(prev_r, 1e-6), 1e-4), 1.0)
        scores_buf = []
        for start in range(0, len(calib_rows), microbatch):
            chunk = torch.from_numpy(calib_rows[start : start + microbatch].astype(np.int64)).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                net(chunk[:, :-1], return_latent_stats=True)
            st = net._last_stats
            if k_i == 0:
                scores_buf.append(st["router_scores"][0].float().reshape(-1))
            elif k_i < len(st["router_scores"]) and len(st["active_masks"]) >= k_i:
                m_el = st["active_masks"][k_i - 1]
                if m_el.any():
                    scores_buf.append(st["router_scores"][k_i][m_el].float())
        if scores_buf:
            s_all = torch.cat(scores_buf)
            net.tau[k_i] = float(torch.quantile(s_all, 1.0 - cond_r).item())
            net.score_std[k_i] = max(float(s_all.std(unbiased=False).item()), 0.05)
        prev_r = max(r_tgt, 1e-6)

    ev_frozen = eval_rows_detailed(
        net, eval_rows, microbatch=microbatch, use_bf16=use_bf16, base_row_offset=base_row_offset
    )

    # Restore trained router weights & thresholds
    for p, w in zip(net.router_parameters(), orig_w):
        p.copy_(w)
    net.tau.copy_(orig_tau)
    net.score_std.copy_(orig_std)
    return ev_frozen


def run_ablation_suite(
    net,
    eval_rows: np.ndarray,
    calib_rows: np.ndarray,
    microbatch: int = 32,
    use_bf16: bool = True,
    base_row_offset: int = 0,
    include_ttc_and_deciles: bool = True,
) -> dict:
    k_max = net.config.max_latent_steps
    is_random = net.config.router_mode == "random"

    if k_max == 0:
        ev = eval_rows_detailed(
            net, eval_rows, microbatch=microbatch, use_bf16=use_bf16, base_row_offset=base_row_offset
        )
        return {"normal": _clean(ev)}

    if is_random:
        seed_runs = [
            eval_rows_detailed(
                net,
                eval_rows,
                microbatch=microbatch,
                use_bf16=use_bf16,
                capture_masks=(s == 101),
                eval_random_seed=s,
                base_row_offset=base_row_offset,
            )
            for s in (101, 202, 303)
        ]
        normal_arr = np.mean([r["_row_nlls"] for r in seed_runs], axis=0)
        normal = {
            "nll": round(float(normal_arr.mean()), 5),
            "valid_rates": [round(float(np.mean([r["valid_rates"][i] for r in seed_runs])), 5) for i in range(k_max)],
            "padded_rates": [round(float(np.mean([r["padded_rates"][i] for r in seed_runs])), 5) for i in range(k_max)],
            "mean_latent_steps": round(float(np.mean([r["mean_latent_steps"] for r in seed_runs])), 5),
        }
        ev_normal_s101 = seed_runs[0]
    else:
        ev_normal_s101 = eval_rows_detailed(
            net,
            eval_rows,
            microbatch=microbatch,
            use_bf16=use_bf16,
            collect_tok_nll=include_ttc_and_deciles,
            collect_router_scores=include_ttc_and_deciles,
            capture_masks=True,
            base_row_offset=base_row_offset,
        )
        normal_arr = ev_normal_s101["_row_nlls"]
        normal = _clean(ev_normal_s101)

    ev_k0 = eval_rows_detailed(
        net,
        eval_rows,
        microbatch=microbatch,
        use_bf16=use_bf16,
        eval_max_latent_steps=0,
        collect_tok_nll=(not is_random and include_ttc_and_deciles),
        base_row_offset=base_row_offset,
    )
    ev_k1 = eval_rows_detailed(
        net,
        eval_rows,
        microbatch=microbatch,
        use_bf16=use_bf16,
        eval_max_latent_steps=1,
        base_row_offset=base_row_offset,
    )
    ev_no_cross = eval_rows_detailed(
        net,
        eval_rows,
        microbatch=microbatch,
        use_bf16=use_bf16,
        eval_disable_cross_pos_latent_kv=True,
        replay_masks=ev_normal_s101["_masks"],
        base_row_offset=base_row_offset,
    )

    out = {
        "precision": "bf16" if use_bf16 else "fp32",
        "normal": normal,
        "k0_disabled": _clean(ev_k0),
        "k1_only": _clean(ev_k1),
        "no_cross_pos_kv_same_masks": _clean(ev_no_cross),
        "ci_latent_gain_vs_k0": paired_bootstrap_ci(ev_k0["_row_nlls"], normal_arr),
        "ci_step1_gain": paired_bootstrap_ci(ev_k0["_row_nlls"], ev_k1["_row_nlls"]),
        "ci_step2_marginal_gain": paired_bootstrap_ci(ev_k1["_row_nlls"], ev_normal_s101["_row_nlls"]),
        "ci_cross_pos_kv_gain": paired_bootstrap_ci(ev_no_cross["_row_nlls"], ev_normal_s101["_row_nlls"]),
    }

    if not is_random:
        # Calibrate matched-rate random routing on SEPARATE calibration slice
        ev_calib = eval_rows_detailed(
            net, calib_rows, microbatch=microbatch, use_bf16=use_bf16, base_row_offset=900_000
        )
        calib_rates = [max(r, 1e-4) for r in ev_calib["valid_rates"]]
        for i in range(1, len(calib_rates)):
            calib_rates[i] = min(calib_rates[i], calib_rates[i - 1])

        rand_runs = [
            eval_rows_detailed(
                net,
                eval_rows,
                microbatch=microbatch,
                use_bf16=use_bf16,
                router_mode="random",
                target_latent_rates=calib_rates,
                eval_random_seed=s,
                base_row_offset=base_row_offset,
            )
            for s in (101, 202, 303)
        ]
        rand_arr = np.mean([r["_row_nlls"] for r in rand_runs], axis=0)
        out["matched_random_on_same_weights"] = {
            "nll": round(float(rand_arr.mean()), 5),
            "calibrated_target_rates": [round(r, 5) for r in calib_rates],
            "valid_rates": [round(float(np.mean([r["valid_rates"][i] for r in rand_runs])), 5) for i in range(k_max)],
            "padded_rates": [round(float(np.mean([r["padded_rates"][i] for r in rand_runs])), 5) for i in range(k_max)],
            "mean_latent_steps": round(float(np.mean([r["mean_latent_steps"] for r in rand_runs])), 5),
        }
        out["ci_learned_vs_random_same_weights"] = paired_bootstrap_ci(rand_arr, normal_arr)

        # Frozen initial random router control on same trained backbone weights
        ev_frozen = _eval_frozen_init_router(
            net, eval_rows, calib_rows, calib_rates, microbatch, use_bf16, base_row_offset
        )
        out["frozen_init_router_same_weights"] = _clean(ev_frozen)
        out["ci_learned_vs_frozen_init_router"] = paired_bootstrap_ci(ev_frozen["_row_nlls"], normal_arr)

        if include_ttc_and_deciles and "_scores_k1" in ev_normal_s101 and "_tok_nll" in ev_k0:
            scores = ev_normal_s101["_scores_k1"]
            active = ev_normal_s101.get("_active_k1")
            gain_tok = ev_k0["_tok_nll"] - ev_normal_s101["_tok_nll"]
            edges = np.quantile(scores, np.linspace(0.0, 1.0, 11))
            deciles = []
            for d_i in range(10):
                lo, hi = edges[d_i], edges[d_i + 1]
                m = (scores >= lo) & (scores <= hi if d_i == 9 else scores < hi)
                cov = float(active[m].mean()) if (active is not None and m.any()) else 0.0
                m_act = m & active if (active is not None) else m
                deciles.append({
                    "decile": d_i,
                    "score_range": [round(float(lo), 3), round(float(hi), 3)],
                    "active_frac": round(cov, 4),
                    "mean_gain_all_nats": round(float(gain_tok[m].mean()), 5) if m.any() else 0.0,
                    "mean_gain_active_nats": round(float(gain_tok[m_act].mean()), 5) if m_act.any() else 0.0,
                })
            out["gain_by_router_decile"] = deciles

            ttc = {}
            for off, label in [(0.4, "tau_p04"), (0.0, "tau_00"), (-0.2, "tau_m02"), (-0.4, "tau_m04")]:
                ev_t = eval_rows_detailed(
                    net,
                    eval_rows,
                    microbatch=microbatch,
                    use_bf16=use_bf16,
                    eval_tau_offset=off,
                    eval_disable_capacity_cap=True,
                    base_row_offset=base_row_offset,
                )
                ttc[label] = _clean(ev_t)
            ev_all = eval_rows_detailed(
                net,
                eval_rows,
                microbatch=microbatch,
                use_bf16=use_bf16,
                eval_force_all_latent=True,
                eval_disable_capacity_cap=True,
                base_row_offset=base_row_offset,
            )
            ttc["force_all_k2"] = _clean(ev_all)
            out["ttc_sweep_uncapped"] = ttc

    return out


def main():
    # Default 1,800 steps at batch=32 == 57,600,000 tokens (exact match to 450 steps at batch=128!)
    steps = int(os.environ.get("PILOT_STEPS", "1800"))
    if steps <= 0:
        raise ValueError(f"PILOT_STEPS must be positive, got {steps}")
    raw = os.environ.get("PILOT_RECIPES", "").strip()
    recipes = [r.strip() for r in raw.split(",") if r.strip()] if raw else DEFAULT_PILOT_RECIPES
    microbatch = int(os.environ.get("PILOT_MICROBATCH", "32"))
    out_root = ROOT / "resultados/latent_cot/pilot"
    out_root.mkdir(parents=True, exist_ok=True)

    print(
        f"=== LATENT-COT PILOT V3: steps={steps} (tokens={steps * BATCH * 1000:,}), microbatch={microbatch}, recipes={recipes} ===",
        flush=True,
    )
    rows = load_minigolfo_rows()
    assert steps * BATCH < 480_000
    tail_256 = rows[490_000:490_256]
    calib_256 = rows[490_512:490_768]
    tail_512 = rows[491_000:491_512]

    # 5-second CUDA/BF16/compile preflight on a latent recipe before spending GPU minutes
    preflight_name = next((r for r in recipes if "adaptive" in r), recipes[0])
    print(f"=== GPU PREFLIGHT SMOKE ({preflight_name}: 3 steps + ablation suite on 8 rows) ===", flush=True)
    _, smoke_net = train_run(
        recipe_name=preflight_name,
        out_dir=out_root / "_preflight",
        steps_override=3,
        microbatch=microbatch,
        compile_base=True,
        save_checkpoints=False,
        rows=rows,
    )
    smoke_eval = run_ablation_suite(
        smoke_net, tail_256[:8], calib_256[:8], microbatch=8, use_bf16=True, base_row_offset=490_000
    )
    print(f"=== GPU PREFLIGHT PASSED: normal_nll={smoke_eval['normal']['nll']} ===", flush=True)
    del smoke_net
    torch.cuda.empty_cache()

    results = {}
    t_all = time.time()
    for name in recipes:
        torch.cuda.reset_peak_memory_stats()
        summary, net = train_run(
            recipe_name=name,
            out_dir=out_root / name,
            steps_override=steps,
            microbatch=microbatch,
            compile_base=True,
            save_checkpoints=False,
            rows=rows,
        )
        summary["tail_256"] = run_ablation_suite(
            net, tail_256, calib_256, microbatch=microbatch, use_bf16=True, base_row_offset=490_000
        )
        summary["tail_512_bf16"] = run_ablation_suite(
            net, tail_512, calib_256, microbatch=microbatch, use_bf16=True, base_row_offset=491_000
        )
        # FP32 confirmation of decisive interventions (matching official lm_eval precision!)
        summary["tail_512_fp32"] = run_ablation_suite(
            net,
            tail_512,
            calib_256,
            microbatch=16,
            use_bf16=False,
            base_row_offset=491_000,
            include_ttc_and_deciles=False,
        )
        results[name] = summary

        n256 = summary["tail_256"]["normal"]["nll"]
        fp32 = summary["tail_512_fp32"]
        print(
            f"=== PILOT V3 EVAL {name}: 256_nll={n256:.5f} (d_base12L={n256 - ARCHIVED_BASELINE_256_NLL:+.5f}) "
            f"| 512_fp32={fp32['normal']['nll']:.5f} "
            f"| gain={fp32.get('ci_latent_gain_vs_k0')} "
            f"| s2={fp32.get('ci_step2_marginal_gain')} "
            f"| kv={fp32.get('ci_cross_pos_kv_gain')} "
            f"| vs_rand={fp32.get('ci_learned_vs_random_same_weights')} "
            f"| vs_init_r={fp32.get('ci_learned_vs_frozen_init_router')} ===",
            flush=True,
        )
        del net
        torch.cuda.empty_cache()

        (out_root / "results.json").write_text(
            json.dumps(
                {
                    "steps": steps,
                    "tokens": steps * BATCH * 1000,
                    "archived_baseline_256_nll": ARCHIVED_BASELINE_256_NLL,
                    "elapsed_s": round(time.time() - t_all, 1),
                    "recipes": results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    print("\n=== PILOT V3 SUMMARY TABLE ===", flush=True)
    for name, s in results.items():
        n256 = s["tail_256"]["normal"]["nll"]
        fp = s["tail_512_fp32"]
        g = fp.get("ci_latent_gain_vs_k0", {"mean": 0.0, "ci95": [0.0, 0.0]})
        s2 = fp.get("ci_step2_marginal_gain", {"mean": 0.0})
        kv = fp.get("ci_cross_pos_kv_gain", {"mean": 0.0})
        vr = fp.get("ci_learned_vs_random_same_weights", {"mean": 0.0})
        print(
            f"{name:22s} | 256={n256:.5f} (d_base={n256 - ARCHIVED_BASELINE_256_NLL:+.5f}) "
            f"| 512_fp32={fp['normal']['nll']:.5f} | k0={fp.get('k0_disabled', fp['normal'])['nll']:.5f} "
            f"| gain={g['mean']:+.5f} {g['ci95']} | s2={s2['mean']:+.5f} | kv={kv['mean']:+.5f} "
            f"| vs_rand={vr['mean']:+.5f} | cos_init={s.get('final_router_cos_init')} | tps={s['tokens_por_s']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
