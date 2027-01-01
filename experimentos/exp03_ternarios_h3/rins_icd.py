#!/usr/bin/env python3
"""Pulido discreto final RINS + Integer Coordinate Descent (ICD) guiado por pérdida.

Usa exclusivamente bloques del corpus de entrenamiento (nunca heldout) divididos en:
- cal_opt (calibración de gradiente G, curvatura empírica por canal γ y matriz de Gram H)
- cal_val (salvaguarda exacta accept-if-improves por bloque)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model import TernaryGPT, save_hf, verify_hf_ternary
from ternary import TernaryLinear

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
CTX = 1000


@torch.no_grad()
def eval_ce(net: TernaryGPT, rows: np.ndarray, batch_size: int = 16, device: torch.device | None = None) -> float:
    device = device or next(net.parameters()).device
    use_cuda = device.type == "cuda"
    total_loss = 0.0
    total_tokens = 0
    net.eval()
    for start in range(0, len(rows), batch_size):
        chunk = torch.from_numpy(rows[start : start + batch_size].astype(np.int64)).to(device, non_blocking=use_cuda)
        x, y = chunk[:, :-1], chunk[:, 1:]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
            logits = net(x)
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="sum")
        total_loss += float(loss.item())
        total_tokens += y.numel()
    return total_loss / max(total_tokens, 1)


def _select_free_mask(mod: TernaryLinear, free_frac: float, lambda_f: float) -> torch.Tensor:
    """Selecciona el conjunto libre F_ℓ (5–15 % fronterizo).

    Si la capa ya tiene pesos congelados de Branch-and-Fix (A2), usa exactamente los pesos aún libres;
    si no, selecciona por proyección la fracción `free_frac` con menor puntuación de confianza c_{ij}.
    """
    if bool(mod.frozen_mask.any().item()):
        return ~mod.frozen_mask
    conf = mod.confidence_scores(lambda_f=lambda_f)
    free_mask = torch.zeros_like(mod.frozen_mask)
    for _, start, end, _ in mod._split_ranges():
        cs = conf[start:end].reshape(-1)
        n = cs.numel()
        k = max(1, int(round(free_frac * n)))
        if k >= n:
            free_mask[start:end] = True
        else:
            thresh = torch.kthvalue(cs, k).values
            free_mask[start:end] = conf[start:end] <= thresh
    return free_mask


@torch.no_grad()
def _icd_polish_module(
    mod: TernaryLinear,
    grad_w: torch.Tensor,
    gamma: torch.Tensor,
    h_gram: torch.Tensor,
    free_mask: torch.Tensor,
    sweeps: int = 3,
    damp: float = 1e-2,
    hamming_cap: float = 0.20,
    tau_min: float = 1e-9,
) -> dict:
    """Ejecuta T barridos de ICD vectorizado por filas sobre el conjunto libre F_ℓ."""
    device = mod.weight.device
    d_out, d_in = mod.weight.shape

    h_diag = torch.diagonal(h_gram).clamp(min=1e-8)
    h_tilde = h_gram.clone()
    h_tilde.diagonal().add_(damp * h_diag)
    h_diag_tilde = torch.diagonal(h_tilde)

    q_init = mod.q_cur.clone().to(torch.int8)
    q = q_init.clone()
    g_cur = grad_w.float().clone()
    gamma_f = gamma.float().clamp(min=1e-12)

    # Escala α por fila [d_out]
    if len(mod.splits) == 1:
        alpha_row = mod.alpha_cur[0].float().expand(d_out)
    else:
        alpha_row = torch.repeat_interleave(mod.alpha_cur.float(), mod._split_sizes)

    free_per_row = free_mask.sum(dim=1)
    row_cap = torch.clamp((free_per_row.float() * hamming_cap).round().long(), min=1)
    row_flips_used = torch.zeros(d_out, dtype=torch.long, device=device)

    total_free = int(free_mask.sum().item())
    layer_cap = max(1, int(round(total_free * hamming_cap)))
    layer_flips_used = 0

    candidates = torch.tensor([-1, 0, 1], dtype=torch.int8, device=device)
    total_pred_gain = 0.0
    actual_sweeps = 0

    for _ in range(sweeps):
        actual_sweeps += 1
        sweep_flips = 0
        for j in range(d_in):
            if layer_flips_used >= layer_cap:
                break
            fm_j = free_mask[:, j]
            if not bool(fm_j.any().item()):
                continue
            can_flip = fm_j & (row_flips_used < row_cap)
            if not bool(can_flip.any().item()):
                continue

            q_old = q[:, j]                                     # [d_out]
            g_j = g_cur[:, j]                                   # [d_out]
            h_jj = h_diag_tilde[j]                              # scalar

            # Evaluar los 3 candidatos q' ∈ {-1, 0, +1} en paralelo: [d_out, 3]
            dq = (candidates.unsqueeze(0) - q_old.unsqueeze(1)).float()
            dw = alpha_row.unsqueeze(1) * dq
            delta_l = g_j.unsqueeze(1) * dw + 0.5 * (gamma_f * h_jj).unsqueeze(1) * (dw * dw)

            best_val, best_idx = delta_l.min(dim=1)
            q_best = candidates[best_idx]
            improve = can_flip & (q_best != q_old) & (best_val < -tau_min)
            if not bool(improve.any().item()):
                continue

            idx_rows = torch.nonzero(improve, as_tuple=False).squeeze(1)
            rem_layer = layer_cap - layer_flips_used
            if idx_rows.numel() > rem_layer:
                # Elegir las filas con mayor reducción predicha dentro del presupuesto restante
                top_sel = torch.topk(-best_val[idx_rows], rem_layer).indices
                idx_rows = idx_rows[top_sel]

            dw_sel = alpha_row[idx_rows] * (q_best[idx_rows] - q_old[idx_rows]).float()
            q[idx_rows, j] = q_best[idx_rows]
            # Actualización exacta del gradiente de fila: g_r += γ_r * Δw * H̃_{j,:}
            g_cur[idx_rows] += (gamma_f[idx_rows] * dw_sel).unsqueeze(1) * h_tilde[j].unsqueeze(0)

            n_chg = int(idx_rows.numel())
            row_flips_used[idx_rows] += 1
            layer_flips_used += n_chg
            sweep_flips += n_chg
            total_pred_gain += float((-best_val[idx_rows]).sum().item())

        if sweep_flips == 0 or layer_flips_used >= layer_cap:
            break

    net_hamming = int((q != q_init).sum().item())
    mod.q_cur.copy_(q)
    return {
        "n_weights": int(mod.weight.numel()),
        "n_free": total_free,
        "flips_accepted": net_hamming,
        "sweep_moves": layer_flips_used,
        "sweeps_run": actual_sweeps,
        "pred_gain": round(total_pred_gain, 6),
    }


def _collect_block_curvature(
    net: TernaryGPT,
    block_idx: int,
    cal_opt_rows: np.ndarray,
    batch_size: int = 16,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Calcula en 1 pasada sobre `cal_opt` (G, γ_r, H) exactos para las 4 capas del bloque."""
    device = next(net.parameters()).device
    use_cuda = device.type == "cuda"
    blk = net.blocks[block_idx]
    targets: list[tuple[str, TernaryLinear]] = [
        ("qkv", blk.qkv),
        ("proj", blk.proj),
        ("up", blk.up),
        ("down", blk.down),
    ]

    gram_sum: dict[str, torch.Tensor] = {}
    gamma_sum: dict[str, torch.Tensor] = {}
    grad_sum: dict[str, torch.Tensor] = {}
    for name, mod in targets:
        gram_sum[name] = torch.zeros(mod.in_features, mod.in_features, dtype=torch.float32, device=device)
        gamma_sum[name] = torch.zeros(mod.out_features, dtype=torch.float32, device=device)
        grad_sum[name] = torch.zeros_like(mod.weight, dtype=torch.float32, device=device)

    hooks = []
    cur_batch_tokens = [1]

    def make_fwd_hook(tname: str):
        def fwd_pre(_mod, inputs):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            gram_sum[tname].addmm_(x.T, x)
        return fwd_pre

    def make_bwd_hook(tname: str):
        def bwd_hook(_mod, _grad_in, grad_out):
            # grad_out[0] = (1 / B_tok) * ∂L_n/∂y_n -> multiplicar por B_tok recupera ∂L_n/∂y_n exacto
            go = grad_out[0].detach().reshape(-1, grad_out[0].shape[-1]).float() * float(cur_batch_tokens[0])
            gamma_sum[tname].add_((go * go).sum(dim=0))
        return bwd_hook

    for name, mod in targets:
        hooks.append(mod.register_forward_pre_hook(make_fwd_hook(name)))
        hooks.append(mod.register_full_backward_hook(make_bwd_hook(name)))

    total_tokens = 0
    net.eval()
    try:
        for start in range(0, len(cal_opt_rows), batch_size):
            chunk = torch.from_numpy(cal_opt_rows[start : start + batch_size].astype(np.int64)).to(
                device, non_blocking=use_cuda
            )
            x, y = chunk[:, :-1], chunk[:, 1:]
            btok = y.numel()
            cur_batch_tokens[0] = btok
            total_tokens += btok

            net.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                logits = net(x)
                loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="mean")
            loss.backward()

            for name, mod in targets:
                if mod.weight.grad is not None:
                    grad_sum[name].add_(mod.weight.grad.detach().float(), alpha=float(btok))
    finally:
        for h in hooks:
            h.remove()
        net.zero_grad(set_to_none=True)

    inv_n = 1.0 / max(total_tokens, 1)
    return {
        name: (grad_sum[name] * inv_n, gamma_sum[name] * inv_n, gram_sum[name] * inv_n)
        for name, _ in targets
    }


def polish_rins_icd(
    net: TernaryGPT,
    cal_opt_rows: np.ndarray,
    cal_val_rows: np.ndarray,
    free_frac: float = 0.10,
    lambda_f: float = 10.0,
    hamming_cap: float = 0.20,
    sweeps: int = 3,
    damp: float = 1e-2,
    tau_min: float = 1e-9,
    batch_size: int = 16,
    refit_alpha: bool = False,
) -> dict:
    """Pulido discreto RINS + ICD capa a capa con salvaguarda exacta accept-if-improves."""
    t0 = time.time()
    device = next(net.parameters()).device
    ce_init = eval_ce(net, cal_val_rows, batch_size=batch_size, device=device)
    ce_cur = ce_init

    blocks_accepted = 0
    total_flips = 0
    total_free = 0
    total_weights = 0
    per_block = []

    for b_idx in range(len(net.blocks)):
        curv = _collect_block_curvature(net, b_idx, cal_opt_rows, batch_size=batch_size)
        blk = net.blocks[b_idx]
        mods = [("qkv", blk.qkv), ("proj", blk.proj), ("up", blk.up), ("down", blk.down)]

        # Snapshot antes de pulir el bloque
        snap_q = {name: m.q_cur.clone() for name, m in mods}
        snap_a = {name: m.alpha_cur.clone() for name, m in mods}

        blk_flips = 0
        blk_free = 0
        blk_weights = 0
        mod_stats = {}

        for name, mod in mods:
            grad_w, gamma, h_gram = curv[name]
            fm = _select_free_mask(mod, free_frac=free_frac, lambda_f=lambda_f)
            st = _icd_polish_module(
                mod,
                grad_w=grad_w,
                gamma=gamma,
                h_gram=h_gram,
                free_mask=fm,
                sweeps=sweeps,
                damp=damp,
                hamming_cap=hamming_cap,
                tau_min=tau_min,
            )
            if refit_alpha:
                # Pequeño ajuste de escala α por proyección mediante búsqueda lineal 1D local sobre el surrogado
                with torch.no_grad():
                    for s_idx, start, end, _ in mod._split_ranges():
                        q_s = mod.q_cur[start:end].float()
                        g_s = grad_w[start:end].float()
                        gam_s = gamma[start:end].float()
                        # ΔL(α + δα) ≈ δα * sum(g * q) + 0.5 * δα^2 * sum_r γ_r (q_r^T H q_r)
                        lin = float((g_s * q_s).sum().item())
                        qh = q_s @ h_gram
                        quad = float((gam_s * (qh * q_s).sum(dim=1)).sum().item())
                        if quad > 1e-12:
                            step_a = max(-0.05 * float(mod.alpha_cur[s_idx]), min(0.05 * float(mod.alpha_cur[s_idx]), -lin / quad))
                            mod.alpha_cur[s_idx] = (mod.alpha_cur[s_idx] + step_a).clamp(min=mod.eps)
            mod_stats[name] = st
            blk_flips += st["flips_accepted"]
            blk_free += st["n_free"]
            blk_weights += st["n_weights"]

        ce_before_blk = ce_cur
        ce_after = eval_ce(net, cal_val_rows, batch_size=batch_size, device=device)
        accepted = ce_after < ce_cur
        if accepted:
            ce_cur = ce_after
            blocks_accepted += 1
            total_flips += blk_flips
        else:
            for name, mod in mods:
                mod.q_cur.copy_(snap_q[name])
                mod.alpha_cur.copy_(snap_a[name])

        total_free += blk_free
        total_weights += blk_weights
        per_block.append({
            "bloque": b_idx,
            "aceptado": accepted,
            "ce_antes": round(ce_before_blk, 6),
            "ce_candidato": round(ce_after, 6),
            "ce_vigente": round(ce_cur, 6),
            "flips_propuestos": blk_flips,
            "flips_aceptados": blk_flips if accepted else 0,
            "n_libres": blk_free,
            "modulos": mod_stats,
        })

    elapsed = time.time() - t0
    # Estimación conservadora de FLOPs extra: 12 pasadas fwd+bwd sobre cal_opt + 13 evals sobre cal_val + ICD
    n_tot_params = sum(p.numel() for p in net.parameters())
    cal_opt_toks = len(cal_opt_rows) * (cal_opt_rows.shape[1] - 1)
    cal_val_toks = len(cal_val_rows) * (cal_val_rows.shape[1] - 1)
    flops_cal = 12 * 6 * n_tot_params * cal_opt_toks + 13 * 2 * n_tot_params * cal_val_toks
    flops_icd = total_weights * sweeps * 8  # orden de magnitud muy holgado

    return {
        "ce_val_inicial": round(ce_init, 6),
        "ce_val_final": round(ce_cur, 6),
        "delta_ce_val": round(ce_cur - ce_init, 6),
        "bloques_aceptados": blocks_accepted,
        "bloques_totales": len(net.blocks),
        "flips_totales": total_flips,
        "n_libres_total": total_free,
        "n_ternarios_total": total_weights,
        "pct_flips_sobre_libres": round(100.0 * total_flips / max(total_free, 1), 4),
        "pct_flips_sobre_total": round(100.0 * total_flips / max(total_weights, 1), 4),
        "cal_opt_bloques": int(len(cal_opt_rows)),
        "cal_val_bloques": int(len(cal_val_rows)),
        "free_frac": free_frac,
        "hamming_cap": hamming_cap,
        "sweeps": sweeps,
        "damp": damp,
        "refit_alpha": refit_alpha,
        "flops_extra_est": int(flops_cal + flops_icd),
        "segundos": round(elapsed, 2),
        "bloques": per_block,
    }


def load_minigolfo_cal_rows(cal_opt_n: int = 96, cal_val_n: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Carga los últimos (cal_opt_n + cal_val_n) bloques de las 500.000 filas de entrenamiento."""
    path = hf_hub_download(DATASET, "data/train-00000-of-00004.parquet", repo_type="dataset", revision=REVISION)
    col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
    rows = col.flatten().to_numpy().reshape(-1, CTX + 1)
    assert len(rows) >= 500_000
    total_cal = cal_opt_n + cal_val_n
    cal_slice = rows[500_000 - total_cal : 500_000]
    return cal_slice[:cal_opt_n], cal_slice[cal_opt_n:]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Aplica pulido discreto RINS+ICD sobre un resume.pt entrenado.")
    ap.add_argument("--resume", type=Path, required=True, help="Ruta al resume.pt final (paso 3906)")
    ap.add_argument("--salida", type=Path, required=True, help="Carpeta de salida donde guardar ck_100 y rins_summary.json")
    ap.add_argument("--free-frac", type=float, default=0.10)
    ap.add_argument("--lambda-f", type=float, default=10.0)
    ap.add_argument("--hamming-cap", type=float, default=0.20)
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--damp", type=float, default=1e-2)
    ap.add_argument("--cal-opt", type=int, default=96)
    ap.add_argument("--cal-val", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--refit-alpha", action="store_true")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.resume, map_location="cpu", weights_only=True)
    cfg = state["config"]
    mcfg = cfg["modelo"]
    net = TernaryGPT(
        cfg["vocab"],
        context=cfg["contexto"],
        split_qkv_alpha=cfg.get("split_qkv_alpha", True),
        **mcfg,
    ).to(device)
    net.load_state_dict(state["model"])
    net.refresh_frozen_caches()

    cal_opt, cal_val = load_minigolfo_cal_rows(args.cal_opt, args.cal_val)
    summary = polish_rins_icd(
        net,
        cal_opt_rows=cal_opt,
        cal_val_rows=cal_val,
        free_frac=args.free_frac,
        lambda_f=args.lambda_f,
        hamming_cap=args.hamming_cap,
        sweeps=args.sweeps,
        damp=args.damp,
        batch_size=args.batch_size,
        refit_alpha=args.refit_alpha,
    )

    args.salida.mkdir(parents=True, exist_ok=True)
    ck_dir = args.salida / "ck_100"
    save_hf(net, ck_dir)
    verif = verify_hf_ternary(ck_dir, split_qkv_alpha=cfg.get("split_qkv_alpha", True))
    summary["verificacion_ternaria"] = verif
    summary["origen_resume"] = str(args.resume)

    (args.salida / "rins_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "bloques"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
