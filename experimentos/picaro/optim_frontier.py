"""Frontier optimizer suite: Muon, Polar Express NS-k, NorMuon variance-normalized updates, Cautious WD, WSD."""
from __future__ import annotations

import math
import torch

# Polar Express optimal minimax polynomial coefficients for steps 1..5 (Amsel et al. 2025)
POLAR_EXPRESS_COEFFS = (
    (8.2051, -22.9019, 16.4607),
    (4.0664, -2.8612, 0.5184),
    (3.9096, -2.8234, 0.5250),
    (3.2856, -2.4153, 0.4853),
    (2.2779, -1.6198, 0.3985),
)


class FrontierOptim:
    def __init__(
        self,
        model: torch.nn.Module,
        batch: int = 32,
        lr_muon: float = 0.010,
        lr_tokens: float = 0.007,
        lr_pairs: float = 0.006,
        lr_head: float = 0.0014,
        lr_scalar: float = 0.008,
        wd_muon: float = 0.02,
        wd_tokens: float = 0.1,
        wd_pairs: float = 0.08,
        wd_head: float = 0.1,
        ns_iters: int = 5,
        expert_ns_iters: int = 3,
        polar_express: bool = False,
        normuon: bool = False,
        normuon_v4: bool = False,
        normuon_power: float = 0.25,
        beta2_base: float = 0.96,
        beta2_ref_batch: float = 100.0,
        warmup: int = 30,
        ramp: int = 1000,
        decay_frac: float = 0.45,
        decay_shape: str = "linear",  # "linear", "sqrt", "cosine"
        floor: float = 0.03,
        expert_opt: str = "muon",     # "muon" or "adamw"
        cautious_wd: bool = False,
    ):
        self.lr_muon = lr_muon
        self.wd_muon = wd_muon
        self.ns_iters = ns_iters
        self.expert_ns_iters = expert_ns_iters
        self.polar_express = polar_express
        self.normuon = normuon
        self.normuon_v4 = normuon_v4
        self.normuon_power = normuon_power
        self.warmup = warmup
        self.ramp = ramp
        self.decay_frac = decay_frac
        self.decay_shape = decay_shape
        self.floor = floor
        self.cautious_wd = cautious_wd

        self.groups: dict[tuple[int, int, str], list[torch.nn.Parameter]] = {}
        adam_buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
        self.d_model = getattr(getattr(model, "config", None), "hidden_size", 768)
        self.kv_dim = getattr(getattr(model, "config", None), "num_kv_heads", 4) * getattr(getattr(model, "config", None), "head_dim", 64)

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_expert_w = (".expand." in name or ".reduce." in name)
            is_small_2d = (
                p.ndim != 2
                or name.endswith(("router.weight", "gla_decay.weight"))
                or ".canon_" in name
                or ".mhc_" in name
                or min(p.shape) < 32
            )
            use_muon = (
                p.ndim == 2
                and not is_small_2d
                and name.startswith("layers.")
                and (expert_opt == "muon" or not is_expert_w)
            )
            if use_muon:
                if is_expert_w:
                    role = "exp_up" if ".expand." in name else "exp_down"
                else:
                    role = "qkv" if name.endswith("qkv.weight") else ("up" if ".up.weight" in name else "std")
                self.groups.setdefault((p.shape[0], p.shape[1], role), []).append(p)
            else:
                if p.ndim != 2 or ".canon_" in name or ".mhc_" in name:
                    lr, wd = lr_scalar, 0.0
                elif name == "tokens.weight":
                    lr, wd = lr_tokens, wd_tokens
                elif name in ("pairs.weight", "pairs_a.weight", "pairs_b.weight", "trigrams.weight", "fourgrams.weight"):
                    lr, wd = lr_pairs, wd_pairs
                elif is_expert_w:
                    lr, wd = lr_head * 2.0, 0.05
                else:
                    lr, wd = lr_head, wd_head
                adam_buckets.setdefault((lr, wd), []).append(p)

        beta2 = beta2_base ** (batch / beta2_ref_batch)
        is_cuda = next(model.parameters()).is_cuda
        self.adam = torch.optim.AdamW(
            [dict(params=g, lr=lr, peak=lr, weight_decay=wd) for (lr, wd), g in adam_buckets.items()],
            betas=(0.9, beta2),
            fused=is_cuda,
        )
        self.buffers = [ps[0].new_zeros(len(ps), m, n) for (m, n, _), ps in self.groups.items()]
        # Second-moment buffers: row-wise for std/qkv/exp_down, col-wise for MLP up / exp_up (PR #67 NorMuon V4!)
        self.row_v = []
        if normuon or normuon_v4:
            for (m, n, role), ps in self.groups.items():
                if normuon_v4 and role in ("up", "exp_up"):
                    self.row_v.append(ps[0].new_zeros(len(ps), 1, n))
                else:
                    self.row_v.append(ps[0].new_zeros(len(ps), m, 1))

    def muon_flops_per_step(self) -> int:
        def ns_cost(m: int, n: int, iters: int) -> int:
            a, b = sorted((m, n))
            return 2 * iters * (a * a) * (2 * b + a)

        total = 0
        for (m, n, role), g in self.groups.items():
            iters = self.expert_ns_iters if role in ("exp_up", "exp_down") else self.ns_iters
            if self.normuon_v4 and role == "qkv" and m == self.d_model + 2 * self.kv_dim:
                q_cost = 2 * ns_cost(self.d_model // 2, n, iters) if self.d_model % 2 == 0 else ns_cost(self.d_model, n, iters)
                total += len(g) * (q_cost + 2 * ns_cost(self.kv_dim, n, iters))
            else:
                total += len(g) * ns_cost(m, n, iters)
        return total

    def _ortho(self, mat: torch.Tensor, refine: bool = False, iters: int | None = None) -> torch.Tensor:
        n_it = self.ns_iters if iters is None else iters
        m, n = mat.shape[-2], mat.shape[-1]
        x = mat / (mat.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        if x.is_cuda:
            x = x.bfloat16()
        if m > n:
            x = x.mT
        if self.polar_express:
            x = x * 0.99
            for k_it in range(n_it):
                a_c, b_c, c_c = POLAR_EXPRESS_COEFFS[min(k_it, len(POLAR_EXPRESS_COEFFS) - 1)]
                a = x @ x.mT
                b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
                x = torch.baddbmm(x, b, x, beta=a_c)
        else:
            for k_it in range(n_it):
                if refine and k_it == n_it - 1:
                    a_c, b_c, c_c = 1.875, -1.25, 0.375  # Exact fixed-point polish (PR #67)
                else:
                    a_c, b_c, c_c = 3.4445, -4.775, 2.0315
                a = x @ x.mT
                b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
                x = torch.baddbmm(x, b, x, beta=a_c)
        return (x.mT if m > n else x).float()

    def lr_scale(self, i: int, steps: int) -> float:
        u = i / max(1, steps - 1)
        warm = min((i + 1) / max(1, self.warmup), 1.0)
        start_d = 1.0 - self.decay_frac
        if u <= start_d:
            return warm
        prog = min(1.0, max(0.0, (u - start_d) / max(1e-9, self.decay_frac)))
        if self.decay_shape == "sqrt":
            dec = self.floor + (1.0 - self.floor) * (1.0 - math.sqrt(prog))
        elif self.decay_shape == "cosine":
            dec = self.floor + (1.0 - self.floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            dec = self.floor + (1.0 - self.floor) * (1.0 - prog)
        return min(warm, dec)

    @torch.no_grad()
    def step(self, i: int, steps: int) -> float:
        scale = self.lr_scale(i, steps)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale
        self.adam.step()

        beta = min(0.95, 0.85 + i / max(1, self.ramp))
        lr = self.lr_muon * scale
        for gi, (buf, ((m, n, role), ps)) in enumerate(zip(self.buffers, self.groups.items(), strict=True)):
            grad = torch.stack([p.grad for p in ps])
            is_exp = role in ("exp_up", "exp_down")
            active = grad.ne(0).any(dim=(-2, -1), keepdim=True) if is_exp else None
            if self.normuon_v4:
                # Adaptive cosine-opposition momentum (PR #67): reduce beta when grad opposes history
                dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
                denom_c = (grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
                mom = (beta + 0.05 * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
                new_buf = buf.lerp(grad, 1.0 - mom)
                if active is not None:
                    buf.copy_(torch.where(active, new_buf, buf))
                else:
                    buf.copy_(new_buf)
                upd_in = grad.lerp(buf, mom)
            else:
                new_buf = buf.lerp(grad, 1.0 - beta)
                if active is not None:
                    buf.copy_(torch.where(active, new_buf, buf))
                else:
                    buf.copy_(new_buf)
                upd_in = grad.lerp(buf, beta)

            iters_g = self.expert_ns_iters if is_exp else self.ns_iters
            if self.normuon_v4 and role == "qkv" and m == self.d_model + 2 * self.kv_dim:
                # Split Q (2 head groups), K, V separately (PR #67)
                q_g, k_g, v_g = upd_in.split([self.d_model, self.kv_dim, self.kv_dim], dim=-2)
                if self.d_model % 2 == 0:
                    q1, q2 = q_g.chunk(2, dim=-2)
                    q_o = torch.cat((self._ortho(q1, refine=True, iters=iters_g), self._ortho(q2, refine=True, iters=iters_g)), dim=-2)
                else:
                    q_o = self._ortho(q_g, refine=True, iters=iters_g)
                k_o = self._ortho(k_g, refine=True, iters=iters_g)
                v_o = self._ortho(v_g, refine=True, iters=iters_g)
                update = torch.cat((q_o, k_o, v_o), dim=-2)
            else:
                update = self._ortho(upd_in, refine=self.normuon_v4, iters=iters_g)

            step_scale = lr * max(1.0, math.sqrt(m / n))
            if self.normuon_v4:
                # Inverse power second-moment scaling (v^-p, p=0.25 V4 or p=0.125 V5 soft), col-wise on up/exp_up & row-wise elsewhere + 2% trust cap
                rv = self.row_v[gi]
                if role in ("up", "exp_up"):
                    stat = grad.square().mean(dim=-2, keepdim=True)
                    floor_v = stat.mean(dim=-1, keepdim=True) * 1e-4
                else:
                    stat = grad.square().mean(dim=-1, keepdim=True)
                    floor_v = stat.mean(dim=-2, keepdim=True) * 1e-4
                new_rv = rv.lerp(stat, 0.05)
                if active is not None:
                    rv.copy_(torch.where(active, new_rv, rv))
                else:
                    rv.copy_(new_rv)
                target = update.norm(dim=(-2, -1), keepdim=True)
                if step_scale > 0.0:
                    w_norm = torch.stack([p.detach() for p in ps]).norm(dim=(-2, -1), keepdim=True)
                    limit = w_norm * (0.02 / step_scale)
                    target = torch.where(limit > 0, target.minimum(limit), target)
                denom = rv.maximum(floor_v).clamp_min(1e-30).pow(self.normuon_power)
                update = update / denom
                update = update * (target / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
            elif self.normuon:
                rv = self.row_v[gi]
                row_sq = update.square().mean(dim=-1, keepdim=True)
                new_rv = rv.lerp(row_sq, 0.05)
                if active is not None:
                    rv.copy_(torch.where(active, new_rv, rv))
                else:
                    rv.copy_(new_rv)
                denom = rv.sqrt().clamp_min(1e-6)
                raw_norm = update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
                update = update / denom
                update = update * (raw_norm / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7))

            if active is not None:
                update = torch.where(active, update, torch.zeros_like(update))

            if self.cautious_wd and self.wd_muon > 0.0:
                u_list = update.unbind()
                w_stack = torch.stack([p.detach() for p in ps])
                wd_mask = (update * w_stack) > 0
                if active is not None:
                    wd_mask = wd_mask & active
                wd_delta = (w_stack * wd_mask.to(w_stack.dtype)).unbind()
                torch._foreach_add_(ps, wd_delta, alpha=-self.wd_muon * lr)
                torch._foreach_add_(ps, u_list, alpha=-step_scale)
            else:
                if self.wd_muon > 0.0:
                    if active is not None:
                        w_stack = torch.stack([p.detach() for p in ps])
                        wd_delta = (w_stack * active.to(w_stack.dtype)).unbind()
                        torch._foreach_add_(ps, wd_delta, alpha=-self.wd_muon * lr)
                    else:
                        torch._foreach_mul_(ps, 1.0 - self.wd_muon * lr)
                torch._foreach_add_(ps, update.unbind(), alpha=-step_scale)
        return lr


class SoapFrontierOptim:
    """Full/One-Sided SOAP (Vyas et al., ICLR 2025, arXiv:2409.11321) + Cautious WD + WSD 1-sqrt.

    Sustituye NorMuon V4 sobre las matrices 2D ocultas de `GolfoFrontierLM` (`layers.*`),
    manteniendo intactos los grupos auxiliares de AdamW (`tokens`, `pairs_a`/`pairs_b`, `head`,
    `pointer`, `gate`, `canon_*`, escalas 1D).

    Incluye las piezas ganadoras de EXP-02 (#83):
    - Full Two-Sided SOAP (`max_precond_dim=4096`) o One-Sided (`1024`) con agrupación 3D por forma.
    - Split QKV exacto para GQA: `qkv.weight` `(d + 2*kv_dim, d)` -> Q `(d, d)`, K `(kv_dim, d)`, V `(kv_dim, d)`.
    - Actualización periódica de eigenbase por iteración de subespacio QR con signo estabilizado
      (y chunking por lote en `d >= 1024` para acotar el pico temporal de cuSOLVER en 24 GB VRAM).
    - Cautious Weight Decay (`u * w > 0`) y calendario WSD `1 - sqrt(u)` hasta `floor=0.0`.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        batch: int = 50,
        lr_soap: float = 0.0025,
        lr_tokens: float = 0.007,
        lr_pairs: float = 0.006,
        lr_head: float = 0.0014,
        lr_scalar: float = 0.008,
        wd_soap: float = 0.1,
        wd_tokens: float = 0.0,
        wd_pairs: float = 0.0,
        wd_head: float = 0.1,
        betas_soap: tuple[float, float] | None = None,
        shampoo_beta: float | None = None,
        eps: float = 1e-8,
        precondition_frequency: int = 15,
        max_precond_dim: int = 4096,
        split_qkv: bool = True,
        beta2_base: float = 0.96,
        beta2_ref_batch: float = 100.0,
        warmup: int = 30,
        decay_frac: float = 0.35,
        decay_shape: str = "sqrt",
        floor: float = 0.0,
        expert_opt: str = "adamw",
        cautious_wd: bool = True,
    ):
        self.batch = batch
        self.lr_soap = lr_soap
        self.wd_soap = wd_soap
        b2_default = round(0.95 ** (batch / 128.0), 6)
        self.betas_soap = betas_soap if betas_soap is not None else (0.95, b2_default)
        self.shampoo_beta = shampoo_beta if shampoo_beta is not None else b2_default
        self.eps = eps
        self.precondition_frequency = precondition_frequency
        self.max_precond_dim = max_precond_dim
        self.split_qkv = split_qkv
        self.warmup = warmup
        self.decay_frac = decay_frac
        self.decay_shape = decay_shape
        self.floor = floor
        self.cautious_wd = cautious_wd

        self.d_model = getattr(getattr(model, "config", None), "hidden_size", 640)
        self.kv_dim = (
            getattr(getattr(model, "config", None), "num_kv_heads", 5)
            * getattr(getattr(model, "config", None), "head_dim", 64)
        )

        # Cada grupo de forma `(m, n)` guarda vistas `(p, row_start, row_end)`.
        self.groups: dict[tuple[int, int], list[tuple[torch.nn.Parameter, int, int]]] = {}
        adam_buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_expert_w = (".expand." in name or ".reduce." in name)
            is_small_2d = (
                p.ndim != 2
                or name.endswith(("router.weight", "gla_decay.weight"))
                or ".canon_" in name
                or ".mhc_" in name
                or min(p.shape) < 32
            )
            use_soap = (
                p.ndim == 2
                and not is_small_2d
                and name.startswith("layers.")
                and (expert_opt == "muon" or not is_expert_w)
            )
            if use_soap:
                if (
                    split_qkv
                    and name.endswith("qkv.weight")
                    and p.size(0) == self.d_model + 2 * self.kv_dim
                ):
                    n_cols = p.size(1)
                    d, kv = self.d_model, self.kv_dim
                    self.groups.setdefault((d, n_cols), []).append((p, 0, d))
                    self.groups.setdefault((kv, n_cols), []).append((p, d, d + kv))
                    self.groups.setdefault((kv, n_cols), []).append((p, d + kv, d + 2 * kv))
                else:
                    self.groups.setdefault((p.size(0), p.size(1)), []).append((p, 0, p.size(0)))
            else:
                if p.ndim != 2 or ".canon_" in name or ".mhc_" in name:
                    lr, wd = lr_scalar, 0.0
                elif name == "tokens.weight":
                    lr, wd = lr_tokens, wd_tokens
                elif name in ("pairs.weight", "pairs_a.weight", "pairs_b.weight", "trigrams.weight", "fourgrams.weight"):
                    lr, wd = lr_pairs, wd_pairs
                elif is_expert_w:
                    lr, wd = lr_head * 2.0, 0.05
                else:
                    lr, wd = lr_head, wd_head
                adam_buckets.setdefault((lr, wd), []).append(p)

        beta2 = beta2_base ** (batch / beta2_ref_batch)
        is_cuda = next(model.parameters()).is_cuda
        self.adam = torch.optim.AdamW(
            [dict(params=g, lr=lr, peak=lr, weight_decay=wd) for (lr, wd), g in adam_buckets.items()],
            betas=(0.9, beta2),
            fused=is_cuda,
        )
        self.step_count = 0
        self.states: dict[tuple[int, int], dict] = {}
        self.last_upd_ratio = 0.0

    def _init_group_state(self, shape: tuple[int, int], items: list[tuple[torch.nn.Parameter, int, int]]) -> dict:
        m, n = shape
        cnt = len(items)
        device = items[0][0].device
        use_l = m <= self.max_precond_dim
        use_r = n <= self.max_precond_dim
        return {
            "use_l": use_l,
            "use_r": use_r,
            "exp_avg": torch.zeros((cnt, m, n), device=device, dtype=torch.float32),
            "exp_avg_sq": torch.zeros((cnt, m, n), device=device, dtype=torch.float32),
            "L": torch.zeros((cnt, m, m), device=device, dtype=torch.float32) if use_l else None,
            "R": torch.zeros((cnt, n, n), device=device, dtype=torch.float32) if use_r else None,
            "Q_L": None,
            "Q_R": None,
        }

    @staticmethod
    def _project(x: torch.Tensor, q_l: torch.Tensor | None, q_r: torch.Tensor | None) -> torch.Tensor:
        if q_l is not None:
            x = q_l.mT @ x
        if q_r is not None:
            x = x @ q_r
        return x

    @staticmethod
    def _project_back(x: torch.Tensor, q_l: torch.Tensor | None, q_r: torch.Tensor | None) -> torch.Tensor:
        if q_l is not None:
            x = q_l @ x
        if q_r is not None:
            x = x @ q_r.mT
        return x

    @staticmethod
    def _init_eigenbasis(mat: torch.Tensor) -> torch.Tensor:
        b, d, _ = mat.shape
        eye = torch.eye(d, device=mat.device, dtype=torch.float32)
        chunk = 4 if d >= 1024 else b
        out = torch.empty_like(mat)
        for s in range(0, b, chunk):
            e = min(b, s + chunk)
            sub = mat[s:e]
            sym = 0.5 * (sub + sub.mT) + 1e-30 * eye
            _, q = torch.linalg.eigh(sym)
            out[s:e] = q.flip(-1)
        return out.contiguous()

    @staticmethod
    def _update_eigenbasis_qr(
        mat: torch.Tensor,
        q_prev: torch.Tensor,
        exp_avg_sq: torch.Tensor,
        dim_axis: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, d, _ = mat.shape
        eye = torch.eye(d, device=mat.device, dtype=torch.float32)
        chunk = 4 if d >= 1024 else b
        q_out = torch.empty_like(q_prev)
        v_out = torch.empty_like(exp_avg_sq)
        for s in range(0, b, chunk):
            e = min(b, s + chunk)
            sub = mat[s:e]
            qp = q_prev[s:e]
            vp = exp_avg_sq[s:e]
            sym = 0.5 * (sub + sub.mT) + 1e-30 * eye
            sq = sym @ qp
            rayleigh = (qp * sq).sum(dim=-2)
            order = torch.argsort(rayleigh, dim=-1, descending=True)

            idx_q = order.unsqueeze(-2).expand_as(sq)
            y = torch.gather(sq, -1, idx_q)
            if dim_axis == -2:
                idx_v = order.unsqueeze(-1).expand_as(vp)
                v_out[s:e] = torch.gather(vp, -2, idx_v)
            else:
                idx_v = order.unsqueeze(-2).expand_as(vp)
                v_out[s:e] = torch.gather(vp, -1, idx_v)

            q_new, r = torch.linalg.qr(y)
            signs = torch.where(torch.diagonal(r, dim1=-2, dim2=-1) < 0, -1.0, 1.0)
            q_out[s:e] = q_new * signs.unsqueeze(-2)
        return q_out.contiguous(), v_out.contiguous()

    def total_flops(self, steps: int) -> int:
        """FLOPs exactos (conservadores) de SOAP durante `steps` pasos.

        Por cada bloque `(m, n)` y cada lado precondicionado (`d <= max_precond_dim`):
        - Por paso: 4 productos matriciales (`G@G^T`, `Q^T@G`, `Q^T@M`, `Q@U`) = `8 * d^2 * otro`.
        - En paso 1: `eigh(d x d)` acotado conservadoramente en `10 * d^3`.
        - Cada `precondition_frequency` pasos: `sym @ Q` (`2 * d^3`) + Householder QR (`4 * d^3`) = `6 * d^3`.
        """
        n_qr = steps // max(1, self.precondition_frequency)
        early_qr = sum(1 for s in (5, 10, 20) if s <= steps and s % max(1, self.precondition_frequency) != 0)
        n_qr_total = n_qr + early_qr
        per_step = 0
        per_qr = 0
        init_eigh = 0
        for (m, n), items in self.groups.items():
            cnt = len(items)
            if m <= self.max_precond_dim:
                per_step += cnt * 8 * (m * m * n)
                per_qr += cnt * 6 * (m ** 3)
                init_eigh += cnt * 10 * (m ** 3)
            if n <= self.max_precond_dim:
                per_step += cnt * 8 * (n * n * m)
                per_qr += cnt * 6 * (n ** 3)
                init_eigh += cnt * 10 * (n ** 3)
        return per_step * steps + per_qr * n_qr_total + init_eigh

    def lr_scale(self, i: int, steps: int) -> float:
        u = i / max(1, steps - 1)
        warm = min((i + 1) / max(1, self.warmup), 1.0)
        start_d = 1.0 - self.decay_frac
        if u <= start_d:
            return warm
        prog = min(1.0, max(0.0, (u - start_d) / max(1e-9, self.decay_frac)))
        if self.decay_shape == "sqrt":
            dec = self.floor + (1.0 - self.floor) * max(0.0, 1.0 - math.sqrt(prog))
        elif self.decay_shape == "cosine":
            dec = self.floor + (1.0 - self.floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            dec = self.floor + (1.0 - self.floor) * max(0.0, 1.0 - prog)
        return min(warm, dec)

    def state_dict(self) -> dict:
        ser_states = {}
        for shape, st in self.states.items():
            key = f"{shape[0]}x{shape[1]}"
            ser_states[key] = {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in st.items()
            }
        return {
            "kind": "soap",
            "step_count": int(self.step_count),
            "adam": self.adam.state_dict(),
            "soap_states": ser_states,
        }

    def load_state_dict(self, state: dict, device: str | torch.device | None = None) -> None:
        self.adam.load_state_dict(state["adam"])
        self.step_count = int(state["step_count"])
        ser_states = state["soap_states"]
        self.states = {}
        for shape, items in self.groups.items():
            key = f"{shape[0]}x{shape[1]}"
            if key not in ser_states:
                continue
            dev = items[0][0].device if device is None else device
            self.states[shape] = {
                k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                for k, v in ser_states[key].items()
            }

    @torch.no_grad()
    def step(self, i: int, steps: int) -> float:
        scale = self.lr_scale(i, steps)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale
        self.adam.step()

        self.step_count += 1
        step_t = self.step_count
        lr = self.lr_soap * scale
        b1, b2 = self.betas_soap
        b_sh = self.shampoo_beta
        bc1 = 1.0 - b1 ** step_t
        bc2 = 1.0 - b2 ** step_t

        upd_ratios = []
        for shape, items in self.groups.items():
            g_list = []
            p_views = []
            for p, r0, r1 in items:
                if p.grad is None:
                    g_list.append(torch.zeros((r1 - r0, p.size(1)), device=p.device, dtype=torch.float32))
                else:
                    g_list.append(p.grad[r0:r1].float())
                p_views.append(p[r0:r1])
            g_3d = torch.stack(g_list)

            st = self.states.get(shape)
            if st is None:
                st = self._init_group_state(shape, items)
                self.states[shape] = st

            # 1. Acumulación exponencial de covarianzas de Kronecker L y R
            if st["use_l"]:
                gg_l = g_3d @ g_3d.mT
                if step_t == 1:
                    st["L"].copy_(gg_l)
                else:
                    st["L"].lerp_(gg_l, 1.0 - b_sh)
            if st["use_r"]:
                gg_r = g_3d.mT @ g_3d
                if step_t == 1:
                    st["R"].copy_(gg_r)
                else:
                    st["R"].lerp_(gg_r, 1.0 - b_sh)

            # 2. Inicialización o actualización periódica de eigenbases Q_L, Q_R
            if step_t == 1:
                if st["use_l"]:
                    st["Q_L"] = self._init_eigenbasis(st["L"])
                if st["use_r"]:
                    st["Q_R"] = self._init_eigenbasis(st["R"])
            elif step_t % self.precondition_frequency == 0 or step_t in (5, 10, 20):
                if st["use_l"]:
                    st["Q_L"], st["exp_avg_sq"] = self._update_eigenbasis_qr(
                        st["L"], st["Q_L"], st["exp_avg_sq"], dim_axis=-2
                    )
                if st["use_r"]:
                    st["Q_R"], st["exp_avg_sq"] = self._update_eigenbasis_qr(
                        st["R"], st["Q_R"], st["exp_avg_sq"], dim_axis=-1
                    )

            q_l, q_r = st["Q_L"], st["Q_R"]

            # 3. Primer momento en base original + segundo momento en eigenbase
            st["exp_avg"].lerp_(g_3d, 1.0 - b1)
            g_rot = self._project(g_3d, q_l, q_r)
            st["exp_avg_sq"].lerp_(g_rot.square(), 1.0 - b2)

            m_rot = self._project(st["exp_avg"], q_l, q_r)
            u_rot = (m_rot / bc1) / ((st["exp_avg_sq"] / bc2).sqrt() + self.eps)

            # 4. Proyección de vuelta al espacio de pesos
            upd = self._project_back(u_rot, q_l, q_r)

            w_stack = torch.stack([pv.detach() for pv in p_views])
            upd_cast = upd.to(dtype=w_stack.dtype)

            w_norm = w_stack.float().norm().item()
            if w_norm > 0.0:
                upd_ratios.append(lr * upd.norm().item() / w_norm)

            if self.cautious_wd and self.wd_soap > 0.0:
                wd_mask = (upd_cast * w_stack) > 0
                wd_delta = (w_stack * wd_mask.to(w_stack.dtype)).unbind()
                torch._foreach_add_(p_views, wd_delta, alpha=-self.wd_soap * lr)
            elif self.wd_soap > 0.0:
                torch._foreach_mul_(p_views, 1.0 - self.wd_soap * lr)

            torch._foreach_add_(p_views, upd_cast.unbind(), alpha=-lr)

        self.last_upd_ratio = sum(upd_ratios) / len(upd_ratios) if upd_ratios else 0.0
        return lr

