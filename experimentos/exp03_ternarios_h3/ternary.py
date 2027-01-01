"""Capas lineales ternarias (AbsMean STE), histéresis Schmitt-Trigger, Branch-and-Fix y diagnósticos."""
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn


def hysteresis_delta(progress: float, start: float = 0.75, ramp: float = 0.05, delta_max: float = 0.0) -> float:
    """Calendario de histéresis tardía: 0 antes de `start`, rampa lineal hasta `delta_max`."""
    if delta_max <= 0.0 or progress < start:
        return 0.0
    if ramp <= 0.0:
        return float(delta_max)
    frac = min(max((progress - start) / ramp, 0.0), 1.0)
    return float(delta_max) * frac


def parse_fix_rounds(spec: str) -> list[tuple[float, float]]:
    """Parsea rondas de Branch-and-Fix del tipo '0.80:0.40,0.85:0.65,0.90:0.80,0.95:0.90'."""
    if not spec or not spec.strip():
        return []
    rounds: list[tuple[float, float]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        p_str, r_str = item.split(":")
        p, rho = float(p_str), float(r_str)
        if not (0.0 < p <= 1.0) or not (0.0 <= rho <= 1.0):
            raise ValueError(f"Ronda inválida '{item}': progreso y rho deben estar en (0,1] y [0,1].")
        rounds.append((p, rho))
    rounds.sort(key=lambda x: x[0])
    return rounds


def schmitt_quantize(w_norm: torch.Tensor, q_prev: torch.Tensor, delta: float) -> torch.Tensor:
    """Cuantización ternaria {-1, 0, +1} con banda de histéresis [0.5 - δ, 0.5 + δ]."""
    if delta <= 0.0:
        return torch.round(w_norm).clamp(-1.0, 1.0).to(torch.int8)
    nz = q_prev != 0
    s_nz = w_norm + delta * q_prev.to(w_norm.dtype)
    s_z = w_norm.sign() * (w_norm.abs() - delta).clamp(min=0.0)
    s = torch.where(nz, s_nz, s_z)
    return torch.round(s).clamp(-1.0, 1.0).to(torch.int8)


class TernaryLinear(nn.Module):
    """Capa lineal ternaria W1.58A16 con estado persistente de histéresis, fijación y telemetría.

    `forward` es 100 % puro sobre tensores/buffers para máxima compatibilidad con `torch.compile`.
    La actualización discreta (`sync_ternary`) se ejecuta fuera del grafo una sola vez por paso de optimizador.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        splits: tuple[int, ...] | None = None,
        split_names: tuple[str, ...] | None = None,
        beta_flip: float = 0.05,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.splits = tuple(splits) if splits is not None else (out_features,)
        if sum(self.splits) != out_features:
            raise ValueError(f"sum(splits)={sum(self.splits)} != out_features={out_features}")
        self.split_names = tuple(split_names) if split_names is not None else tuple(
            f"s{i}" for i in range(len(self.splits))
        )
        if len(self.split_names) != len(self.splits):
            raise ValueError("split_names debe tener la misma longitud que splits")
        self.beta_flip = float(beta_flip)
        self.eps = float(eps)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self.register_buffer("q_cur", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("q_prev", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("flip_ema", torch.zeros(out_features, in_features, dtype=torch.bfloat16))
        self.register_buffer("frozen_mask", torch.zeros(out_features, in_features, dtype=torch.bool))
        self.register_buffer("frozen_q", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("alpha_cur", torch.ones(len(self.splits), dtype=torch.float32))
        self.register_buffer("_split_sizes", torch.tensor(self.splits, dtype=torch.long), persistent=False)

        self._frozen_w_backup: torch.Tensor | None = None
        self._has_frozen_cache: bool = False
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, 0.0, 0.02)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _split_ranges(self) -> list[tuple[int, int, int, str]]:
        ranges = []
        offset = 0
        for idx, (sz, name) in enumerate(zip(self.splits, self.split_names)):
            ranges.append((idx, offset, offset + sz, name))
            offset += sz
        return ranges

    @torch.no_grad()
    def init_ternary_state(self) -> None:
        """Inicializa q_cur, q_prev y alpha_cur desde los pesos actuales sin contar flips espurios."""
        w = self.weight.detach().float()
        for idx, start, end, _ in self._split_ranges():
            ws = w[start:end]
            alpha = ws.abs().mean().clamp(min=self.eps)
            q = torch.round(ws / alpha).clamp(-1.0, 1.0).to(torch.int8)
            self.alpha_cur[idx] = alpha
            self.q_cur[start:end].copy_(q)
            self.q_prev[start:end].copy_(q)
        self.flip_ema.zero_()
        self.frozen_mask.zero_()
        self.frozen_q.zero_()
        self._frozen_w_backup = None
        self._has_frozen_cache = False

    @torch.no_grad()
    def refresh_frozen_cache(self) -> None:
        """Reconstruye el backup de pesos congelados tras cargar un checkpoint `resume.pt`."""
        has_any = bool(self.frozen_mask.any().item())
        self._has_frozen_cache = has_any
        if has_any:
            self._frozen_w_backup = self.weight.detach().clone()
        else:
            self._frozen_w_backup = None

    @torch.no_grad()
    def sync_ternary(self, delta: float = 0.0, record_stats: bool = True) -> dict[str, tuple[int, torch.Tensor, torch.Tensor]]:
        """Actualiza `alpha_cur`, `q_cur`, `q_prev` y `flip_ema` una vez por paso de optimizador.

        Devuelve contadores de flips y chattering en GPU (sin sincronizar CPU) por split.
        """
        w = self.weight.detach().float()
        has_frozen = self._has_frozen_cache
        stats: dict[str, tuple[int, torch.Tensor, torch.Tensor]] = {}
        for idx, start, end, name in self._split_ranges():
            ws = w[start:end]
            alpha = ws.abs().mean().clamp(min=self.eps)
            w_norm = ws / alpha
            q_prev_1 = self.q_cur[start:end]   # Q^{(t-1)}
            q_prev_2 = self.q_prev[start:end]  # Q^{(t-2)}
            q_new = schmitt_quantize(w_norm, q_prev_1, delta)
            if has_frozen:
                q_new = torch.where(self.frozen_mask[start:end], self.frozen_q[start:end], q_new)

            if record_stats:
                flip = q_new != q_prev_1
                chat = flip & (q_new == q_prev_2)
                ema_s = self.flip_ema[start:end]
                ema_s.mul_(1.0 - self.beta_flip).add_(flip.to(ema_s.dtype), alpha=self.beta_flip)
                stats[name] = (ws.numel(), flip.sum(), chat.sum())

            self.alpha_cur[idx] = alpha
            self.q_prev[start:end].copy_(q_prev_1)
            self.q_cur[start:end].copy_(q_new)
        return stats

    def quantized_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Devuelve W_q = α · Q con la forma [out_features, in_features]."""
        target_dtype = dtype or self.weight.dtype
        if len(self.splits) == 1:
            return self.q_cur.to(target_dtype) * self.alpha_cur[0].to(target_dtype)
        scales = torch.repeat_interleave(self.alpha_cur, self._split_sizes).unsqueeze(1).to(target_dtype)
        return self.q_cur.to(target_dtype) * scales

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = self.quantized_weight(self.weight.dtype)
        w_ste = self.weight + (w_q - self.weight).detach()
        return F.linear(x, w_ste, self.bias)

    @torch.no_grad()
    def mask_frozen_grads(self) -> None:
        if self._has_frozen_cache and self.weight.grad is not None:
            self.weight.grad.masked_fill_(self.frozen_mask, 0.0)

    @torch.no_grad()
    def restore_frozen_weights(self) -> None:
        if self._has_frozen_cache and self._frozen_w_backup is not None:
            self.weight.data.copy_(torch.where(self.frozen_mask, self._frozen_w_backup, self.weight.data))

    @torch.no_grad()
    def apply_fixing_round(
        self,
        target_rho: float,
        lambda_f: float = 10.0,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> int:
        """Congela de forma monótona hasta una fracción `target_rho` de pesos por proyección."""
        if target_rho <= 0.0:
            return 0
        w = self.weight.detach().float()
        newly_frozen_total = 0
        for idx, start, end, _ in self._split_ranges():
            ws = w[start:end]
            alpha = self.alpha_cur[idx].clamp(min=self.eps)
            w_norm = ws / alpha
            d = torch.minimum((w_norm - 0.5).abs(), (w_norm + 0.5).abs())
            f_ema = self.flip_ema[start:end].float()
            conf = d / (1.0 + lambda_f * f_ema)

            m_s = self.frozen_mask[start:end]
            n = conf.numel()
            k = int(round(target_rho * n))
            if k <= 0:
                continue
            if k >= n:
                new_mask = torch.ones_like(m_s)
            else:
                # Centinela grande para preservar siempre los ya fijados en rondas previas
                conf_eff = torch.where(m_s, torch.full_like(conf, 1e9), conf).reshape(-1)
                thresh = torch.kthvalue(conf_eff, n - k + 1).values
                new_mask = m_s | (conf_eff.view_as(m_s) >= thresh)

            newly = new_mask & (~m_s)
            n_new = int(newly.sum().item())
            if n_new > 0:
                self.frozen_q[start:end].copy_(torch.where(newly, self.q_cur[start:end], self.frozen_q[start:end]))
                self.frozen_mask[start:end].copy_(new_mask)
                newly_frozen_total += n_new

        if newly_frozen_total > 0 or bool(self.frozen_mask.any().item()):
            if self._frozen_w_backup is None:
                self._frozen_w_backup = self.weight.detach().clone()
            else:
                self._frozen_w_backup.copy_(
                    torch.where(self.frozen_mask, self.weight.detach(), self._frozen_w_backup)
                )
            self._has_frozen_cache = True
            if optimizer is not None and self.weight in optimizer.state:
                st = optimizer.state[self.weight]
                if "exp_avg" in st:
                    st["exp_avg"].masked_fill_(self.frozen_mask, 0.0)
        return newly_frozen_total

    @torch.no_grad()
    def confidence_scores(self, lambda_f: float = 10.0) -> torch.Tensor:
        """Devuelve la puntuación de confianza c_{ij} = d_{ij} / (1 + λ_f · f_{ij}) para RINS."""
        w = self.weight.detach().float()
        out = torch.empty_like(w)
        for idx, start, end, _ in self._split_ranges():
            alpha = self.alpha_cur[idx].clamp(min=self.eps)
            w_norm = w[start:end] / alpha
            d = torch.minimum((w_norm - 0.5).abs(), (w_norm + 0.5).abs())
            out[start:end] = d / (1.0 + lambda_f * self.flip_ema[start:end].float())
        return out

    @torch.no_grad()
    def collect_split_diagnostics(self) -> list[dict]:
        """Calcula diagnósticos completos por proyección (llamado cada 25 pasos)."""
        w = self.weight.detach().float()
        results = []
        for idx, start, end, name in self._split_ranges():
            ws = w[start:end]
            alpha = float(self.alpha_cur[idx].item())
            alpha_t = self.alpha_cur[idx].clamp(min=self.eps)
            w_norm = ws / alpha_t
            d = torch.minimum((w_norm - 0.5).abs(), (w_norm + 0.5).abs()).reshape(-1)
            q = self.q_cur[start:end]
            ema = self.flip_ema[start:end].float()
            m = self.frozen_mask[start:end]
            n = ws.numel()

            wq = q.float() * alpha_t
            rel_err = float(((wq - ws).norm() / (ws.norm() + 1e-8)).item())

            hist = torch.histc(d.clamp(min=0.0, max=1.5), bins=10, min=0.0, max=1.5).cpu().tolist()
            # Percentiles exactos con kthvalue sobre d (máximo 2.36M elementos -> <0.4ms en GPU)
            p5 = float(torch.kthvalue(d, max(1, int(0.05 * n))).values.item())
            p10 = float(torch.kthvalue(d, max(1, int(0.10 * n))).values.item())
            p25 = float(torch.kthvalue(d, max(1, int(0.25 * n))).values.item())
            p50 = float(torch.kthvalue(d, max(1, int(0.50 * n))).values.item())

            results.append({
                "split": name,
                "n": n,
                "alpha": round(alpha, 6),
                "p_0": float((q == 0).float().mean().item()),
                "p_pos": float((q > 0).float().mean().item()),
                "p_neg": float((q < 0).float().mean().item()),
                "r_osc_10": float((ema > 0.10).float().mean().item()),
                "r_osc_25": float((ema > 0.25).float().mean().item()),
                "r_border_05": float((d < 0.05).float().mean().item()),
                "r_border_10": float((d < 0.10).float().mean().item()),
                "rho_fix": float(m.float().mean().item()),
                "rel_err": rel_err,
                "d_quantiles": {"p5": p5, "p10": p10, "p25": p25, "p50": p50},
                "d_hist_10": hist,
            })
        return results


class TernaryDiagnostics:
    """Acumulador de telemetría diagnóstica global, por capa y por tipo de proyección."""

    def __init__(self, ternary_modules: Iterable[tuple[str, TernaryLinear]]):
        self.modules = list(ternary_modules)
        self.reset_window()

    def reset_window(self) -> None:
        self._steps = 0
        self._flips_by_key: dict[tuple[str, str], torch.Tensor] = {}
        self._chats_by_key: dict[tuple[str, str], torch.Tensor] = {}
        self._n_by_key: dict[tuple[str, str], int] = {}

    @torch.no_grad()
    def record_step(self, mod_name: str, step_stats: dict[str, tuple[int, torch.Tensor, torch.Tensor]]) -> None:
        for split_name, (n, flips, chats) in step_stats.items():
            key = (mod_name, split_name)
            if key not in self._flips_by_key:
                self._flips_by_key[key] = flips.detach().clone().to(torch.float64)
                self._chats_by_key[key] = chats.detach().clone().to(torch.float64)
                self._n_by_key[key] = n
            else:
                self._flips_by_key[key].add_(flips.detach().to(torch.float64))
                self._chats_by_key[key].add_(chats.detach().to(torch.float64))

    def step_done(self) -> None:
        self._steps += 1

    @torch.no_grad()
    def summarize_window(self, step: int, tokens: int, delta: float) -> dict:
        steps = max(self._steps, 1)
        total_n = 0
        total_flips = 0.0
        total_chats = 0.0
        p0_sum = ppos_sum = pneg_sum = 0.0
        osc10_sum = osc25_sum = b05_sum = b10_sum = fix_sum = 0.0
        rel_err_sum = 0.0
        hist_global = [0.0] * 10
        d_p5_vals, d_p10_vals, d_p25_vals, d_p50_vals = [], [], [], []

        by_layer: dict[str, dict] = {}
        by_proj: dict[str, dict] = {}

        for mod_name, mod in self.modules:
            # mod_name ejemplo: "blocks.3.qkv"
            parts = mod_name.split(".")
            layer_id = parts[1] if len(parts) >= 3 and parts[0] == "blocks" else "other"
            layer_acc = by_layer.setdefault(layer_id, {
                "n": 0, "flips": 0.0, "chats": 0.0, "p0": 0.0, "osc10": 0.0, "b05": 0.0, "fix": 0.0
            })

            for d_info in mod.collect_split_diagnostics():
                sname = d_info["split"]
                n = d_info["n"]
                key = (mod_name, sname)
                fl = float(self._flips_by_key[key].item()) / steps if key in self._flips_by_key else 0.0
                ch = float(self._chats_by_key[key].item()) / steps if key in self._chats_by_key else 0.0

                total_n += n
                total_flips += fl
                total_chats += ch
                p0_sum += d_info["p_0"] * n
                ppos_sum += d_info["p_pos"] * n
                pneg_sum += d_info["p_neg"] * n
                osc10_sum += d_info["r_osc_10"] * n
                osc25_sum += d_info["r_osc_25"] * n
                b05_sum += d_info["r_border_05"] * n
                b10_sum += d_info["r_border_10"] * n
                fix_sum += d_info["rho_fix"] * n
                rel_err_sum += d_info["rel_err"] * n
                for bi in range(10):
                    hist_global[bi] += d_info["d_hist_10"][bi]
                q = d_info["d_quantiles"]
                d_p5_vals.append(q["p5"])
                d_p10_vals.append(q["p10"])
                d_p25_vals.append(q["p25"])
                d_p50_vals.append(q["p50"])

                layer_acc["n"] += n
                layer_acc["flips"] += fl
                layer_acc["chats"] += ch
                layer_acc["p0"] += d_info["p_0"] * n
                layer_acc["osc10"] += d_info["r_osc_10"] * n
                layer_acc["b05"] += d_info["r_border_05"] * n
                layer_acc["fix"] += d_info["rho_fix"] * n

                proj_acc = by_proj.setdefault(sname, {
                    "n": 0, "flips": 0.0, "chats": 0.0, "p0": 0.0, "osc10": 0.0, "b05": 0.0, "alpha_sum": 0.0, "cnt": 0
                })
                proj_acc["n"] += n
                proj_acc["flips"] += fl
                proj_acc["chats"] += ch
                proj_acc["p0"] += d_info["p_0"] * n
                proj_acc["osc10"] += d_info["r_osc_10"] * n
                proj_acc["b05"] += d_info["r_border_05"] * n
                proj_acc["alpha_sum"] += d_info["alpha"]
                proj_acc["cnt"] += 1

        denom = max(total_n, 1)
        layer_summary = {
            lid: {
                "r_flip": round(v["flips"] / max(v["n"], 1), 6),
                "r_chat": round(v["chats"] / max(v["n"], 1), 6),
                "p_0": round(v["p0"] / max(v["n"], 1), 4),
                "r_osc_10": round(v["osc10"] / max(v["n"], 1), 5),
                "r_border_05": round(v["b05"] / max(v["n"], 1), 4),
                "rho_fix": round(v["fix"] / max(v["n"], 1), 4),
            }
            for lid, v in sorted(by_layer.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)
        }
        proj_summary = {
            pname: {
                "r_flip": round(v["flips"] / max(v["n"], 1), 6),
                "r_chat": round(v["chats"] / max(v["n"], 1), 6),
                "p_0": round(v["p0"] / max(v["n"], 1), 4),
                "r_osc_10": round(v["osc10"] / max(v["n"], 1), 5),
                "r_border_05": round(v["b05"] / max(v["n"], 1), 4),
                "alpha_mean": round(v["alpha_sum"] / max(v["cnt"], 1), 6),
            }
            for pname, v in sorted(by_proj.items())
        }

        summary = {
            "paso": step,
            "tokens": tokens,
            "delta_hyst": round(delta, 5),
            "r_flip": round(total_flips / denom, 6),
            "r_chat": round(total_chats / denom, 6),
            "p_0": round(p0_sum / denom, 4),
            "p_pos": round(ppos_sum / denom, 4),
            "p_neg": round(pneg_sum / denom, 4),
            "r_osc_10": round(osc10_sum / denom, 5),
            "r_osc_25": round(osc25_sum / denom, 5),
            "r_border_05": round(b05_sum / denom, 4),
            "r_border_10": round(b10_sum / denom, 4),
            "rho_fix": round(fix_sum / denom, 4),
            "rel_err": round(rel_err_sum / denom, 4),
            "d_quantiles_mean": {
                "p5": round(sum(d_p5_vals) / max(len(d_p5_vals), 1), 4),
                "p10": round(sum(d_p10_vals) / max(len(d_p10_vals), 1), 4),
                "p25": round(sum(d_p25_vals) / max(len(d_p25_vals), 1), 4),
                "p50": round(sum(d_p50_vals) / max(len(d_p50_vals), 1), 4),
            },
            "d_hist_10": [round(x / denom, 5) for x in hist_global],
            "por_capa": layer_summary,
            "por_proyeccion": proj_summary,
        }
        self.reset_window()
        return summary
