"""Wave 7 optimizers for the MoE-128g optimizer campaign (M0, M1, M2).

Preserves the exact `NorMuonW7Optim` + `SafeAdEMAMixOptim` implementation from
`moe128g-sobre-alberti-v4` (commit f8849b39 / alberti-v4 commit f2c477a, Apache-2.0)
for M0 (reference) and M1 (without AdEMAMix), and adds `HybridSOAPW7Optim` (M2):
- Full Two-Sided SOAP (Vyas et al., ICLR 2025, arXiv:2409.11321) EXCLUSIVELY on the
  72 2D backbone matrices of attention (`qkv.weight`, `proj.weight`) and shared FFN
  (`shared_ffn.up.weight`, `shared_ffn.down.weight`), with explicit Q/K/V partitioning
  of `qkv.weight` `(640, 512) -> Q(384,512) + K(128,512) + V(128,512)` without changing
  `forward()`.
- Native 3D MoE experts (`w_up`, `w_down`) stay on NorMuon 3D (NS-3, CWD).
- Native selective Safe Dense-Only AdEMAMix and AdamW auxiliary groups stay identical to M0.
- Exhaustive & disjoint parameter routing assertions (zero omissions, zero double updates),
  explicit manifest export, and per-group update/weight norm telemetry.
"""
from __future__ import annotations

import math
from typing import Any

import torch

BACKBONE_2D_EXPLICIT_SUFFIXES: tuple[str, ...] = (
    ".qkv.weight",
    ".proj.weight",
    ".shared_ffn.up.weight",
    ".shared_ffn.down.weight",
)


def lr_wsd_scale(i: int, steps: int, warmup: int, decay_frac: float, decay_shape: str, floor: float) -> float:
    u = i / max(1, steps - 1)
    warm = min((i + 1) / max(1, warmup), 1.0)
    start_d = 1.0 - decay_frac
    if u <= start_d:
        return warm
    prog = min(1.0, max(0.0, (u - start_d) / max(1e-9, decay_frac)))
    if decay_shape == "sqrt":
        dec = floor + (1.0 - floor) * (1.0 - math.sqrt(prog))
    elif decay_shape == "cosine":
        dec = floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
    else:
        dec = floor + (1.0 - floor) * (1.0 - prog)
    return min(warm, dec)


def _is_sparse_hash_param(name: str) -> bool:
    return (
        name.startswith("lex_embs.")
        or (name.startswith("engrams.") and ".embs." in name)
        or name == "morph_emb.weight"
    )


def _is_value_emb_param(name: str) -> bool:
    return name.startswith("value_emb_tables.")


def _is_gate_or_router_param(name: str) -> bool:
    return (
        name.endswith("router.weight")
        or name.endswith("shared_gate.weight")
        or name.endswith(".gate_proj.weight")
        or name.endswith(".write_proj.weight")
        or name in (
            "lex_gates.weight",
            "lex_mid_gates.weight",
            "rosa_gate.weight",
            "rosa_mid_gate.weight",
            "mos_gate.weight",
        )
        or name.startswith("lex_ple_gates.")
    )


def _is_conv_or_spline_param(name: str) -> bool:
    return (
        ".canon_" in name
        or ".conv.weight" in name
        or ".spline_coeff" in name
        or ".moe_spline_coeff" in name
    )


def is_explicit_backbone_2d_param(name: str, p: torch.nn.Parameter) -> bool:
    return p.ndim == 2 and name.startswith("layers.") and name.endswith(BACKBONE_2D_EXPLICIT_SUFFIXES)


def split_w7_params(
    model: torch.nn.Module,
    lr_tokens: float,
    lr_pairs: float,
    lr_head: float,
    lr_scalar: float,
    wd_tokens: float,
    wd_pairs: float,
    wd_head: float,
    wd_ve: float = 0.01,
    use_ademamix: bool = False,
):
    """Route every model parameter cleanly into (muon_2d, muon_3d, dense_ademamix_groups, adam_groups)."""
    muon_2d: list[tuple[str, torch.nn.Parameter]] = []
    muon_3d: list[tuple[str, torch.nn.Parameter]] = []
    # bucket key: (lr, wd, to_ademamix)
    buckets: dict[tuple[float, float, bool], list[torch.nn.Parameter]] = {}

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        # 1) Native 3D MoE expert matrices -> NorMuon 3D (NS-3)
        if p.ndim == 3 and name.startswith("layers.") and (name.endswith(".w_up") or name.endswith(".w_down")):
            muon_3d.append((name, p))
            continue

        # 2) 2D Backbone trunk matrices -> NorMuon 2D (NS-5) or SOAP 2D (M2)
        if (
            p.ndim == 2
            and name.startswith("layers.")
            and not _is_gate_or_router_param(name)
            and not _is_conv_or_spline_param(name)
            and min(p.shape) >= 32
        ):
            muon_2d.append((name, p))
            continue

        # 3) Everything else -> strictly classified into AdamW vs Safe Dense-Only AdEMAMix
        if p.ndim != 2 or _is_conv_or_spline_param(name):
            # 1D, scalars, exp-scalars, biases, convs, splines -> ALWAYS AdamW, wd=0
            lr, wd, to_amix = lr_scalar, 0.0, False
        elif _is_sparse_hash_param(name):
            # Sparse hash/morph tables -> ALWAYS AdamW with wd_pairs (0.03)
            lr, wd, to_amix = lr_pairs, wd_pairs, False
        elif _is_value_emb_param(name):
            # Value embeddings -> ALWAYS AdamW (sparse token lookup)
            lr, wd, to_amix = lr_tokens, wd_ve, False
        elif _is_gate_or_router_param(name):
            # Gate / router linear layers -> ALWAYS AdamW, wd=0
            lr, wd, to_amix = lr_head, 0.0, False
        elif name == "tokens.weight":
            # Dense token embedding matrix -> eligible for Safe Dense-Only AdEMAMix
            lr, wd, to_amix = lr_tokens, wd_tokens, use_ademamix
        else:
            # Dense 2D non-backbone projections (head, mos_base, pointer*, lex_proj*, engram k/v_proj, delta_*, morph_to_*, mos_q, router_in/out)
            lr, wd, to_amix = lr_head, wd_head, use_ademamix

        buckets.setdefault((lr, wd, to_amix), []).append(p)

    amix_groups = [
        dict(params=g, lr=lr, peak=lr, weight_decay=wd)
        for (lr, wd, is_amix), g in buckets.items()
        if is_amix
    ]
    adam_groups = [
        dict(params=g, lr=lr, peak=lr, weight_decay=wd)
        for (lr, wd, is_amix), g in buckets.items()
        if not is_amix
    ]
    return muon_2d, muon_3d, amix_groups, adam_groups


def verify_partition_integrity(
    model: torch.nn.Module,
    trunk_2d: list[tuple[str, torch.nn.Parameter]],
    experts_3d: list[tuple[str, torch.nn.Parameter]],
    amix_groups: list[dict],
    adam_groups: list[dict],
    *,
    strict_backbone_2d: bool = False,
) -> None:
    """Assert exhaustive & disjoint parameter coverage (no omissions, no double updates)."""
    expected_ids = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
    seen: dict[int, str] = {}

    def _register(p: torch.nn.Parameter, bucket: str):
        pid = id(p)
        if pid not in expected_ids:
            raise AssertionError(f"Unknown parameter in bucket {bucket}")
        if pid in seen:
            raise AssertionError(
                f"Double-updated parameter {expected_ids[pid]} in both {seen[pid]} and {bucket}"
            )
        seen[pid] = bucket

    for name, p in trunk_2d:
        if strict_backbone_2d and not is_explicit_backbone_2d_param(name, p):
            raise AssertionError(
                f"Parameter {name} {tuple(p.shape)} is NOT in explicit attention+shared_ffn SOAP list!"
            )
        _register(p, "trunk_2d")

    for name, p in experts_3d:
        _register(p, "experts_3d")

    for g in amix_groups:
        for p in g["params"]:
            _register(p, "aux_ademamix")

    for g in adam_groups:
        for p in g["params"]:
            _register(p, "aux_adamw")

    missing = [name for pid, name in expected_ids.items() if pid not in seen]
    if missing:
        raise AssertionError(f"Omitted trainable parameters ({len(missing)}): {missing[:10]}")

    if strict_backbone_2d:
        trunk_names = {name for name, _ in trunk_2d}
        for name, p in model.named_parameters():
            if p.requires_grad and is_explicit_backbone_2d_param(name, p) and name not in trunk_names:
                raise AssertionError(f"Explicit backbone 2D parameter {name} missing from SOAP trunk_2d!")


class SafeAdEMAMixOptim:
    """Safe Dense-Only AdEMAMix (Pagliardini et al., ICLR 2025) with conservative defaults."""

    def __init__(
        self,
        param_groups: list[dict],
        beta1: float = 0.9,
        beta2: float = 0.98,
        beta3: float = 0.995,
        alpha: float = 3.0,
        eps: float = 1e-8,
        t_alpha_beta3_frac: float = 0.25,
    ):
        self.param_groups = [dict(g) for g in param_groups]
        self.beta1 = beta1
        self.beta2 = beta2
        self.beta3 = beta3
        self.alpha = alpha
        self.eps = eps
        self.t_frac = t_alpha_beta3_frac
        self.step_count = 0
        self.state: dict[int, dict[str, torch.Tensor]] = {}
        self._params_flat: list[torch.nn.Parameter] = [p for g in self.param_groups for p in g["params"]]
        for idx, p in enumerate(self._params_flat):
            self.state[idx] = {
                "m1": torch.zeros_like(p, dtype=torch.float32),
                "m2": torch.zeros_like(p, dtype=torch.float32),
                "v": torch.zeros_like(p, dtype=torch.float32),
            }

    def num_params(self) -> int:
        return sum(p.numel() for p in self._params_flat)

    def state_dict(self) -> dict:
        return {
            "step_count": self.step_count,
            "state": {
                idx: {k: v.detach().cpu() for k, v in st.items()}
                for idx, st in self.state.items()
            },
        }

    def load_state_dict(self, sd: dict, device: str):
        self.step_count = int(sd["step_count"])
        for idx, st in sd["state"].items():
            ii = int(idx)
            for k, v in st.items():
                self.state[ii][k].copy_(v.to(device))

    @torch.no_grad()
    def step(self, total_steps: int, track_ratio: bool = False) -> tuple[float, float] | None:
        self.step_count += 1
        t = self.step_count
        t_warm = max(1, int(round(total_steps * self.t_frac)))
        r = min(1.0, t / float(t_warm))
        alpha_t = self.alpha * r
        if r >= 1.0:
            beta3_t = self.beta3
        elif r <= 0.0:
            beta3_t = self.beta1
        else:
            lb1 = math.log(self.beta1)
            lb3 = math.log(self.beta3)
            beta3_t = math.exp((lb1 * lb3) / ((1.0 - r) * lb3 + r * lb1))

        bc1 = 1.0 - self.beta1 ** t
        bc2 = 1.0 - self.beta2 ** t

        upd_sq = 0.0
        w_sq = 0.0
        idx = 0
        for g in self.param_groups:
            lr = float(g["lr"])
            wd = float(g["weight_decay"])
            for p in g["params"]:
                st = self.state[idx]
                idx += 1
                if p.grad is None:
                    continue
                if track_ratio:
                    w_prev = p.detach().float().clone()
                    w_sq += float(w_prev.square().sum().item())
                grad = p.grad.float()
                m1, m2, v = st["m1"], st["m2"], st["v"]
                m1.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
                m2.mul_(beta3_t).add_(grad, alpha=1.0 - beta3_t)
                v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
                denom = (v / bc2).sqrt_().add_(self.eps)
                upd = (m1 / bc1 + alpha_t * m2) / denom
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd.to(p.dtype), alpha=-lr)
                if track_ratio:
                    upd_sq += float((p.detach().float() - w_prev).square().sum().item())
        if track_ratio:
            return math.sqrt(upd_sq), math.sqrt(w_sq)
        return None


def _ns_cost(m: int, n: int, iters: int) -> int:
    a, b = sorted((m, n))
    return 2 * iters * (a * a) * (2 * b + a)


def _ortho_ns(mat: torch.Tensor, iters: int) -> torch.Tensor:
    m, n = mat.shape[-2], mat.shape[-1]
    x = mat / (mat.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if x.is_cuda:
        x = x.bfloat16()
    if m > n:
        x = x.mT
    for k_it in range(iters):
        if iters >= 5 and k_it == iters - 1:
            a_c, b_c, c_c = 1.875, -1.25, 0.375
        else:
            a_c, b_c, c_c = 3.4445, -4.775, 2.0315
        a = x @ x.mT
        b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
        x = torch.baddbmm(x, b, x, beta=a_c)
    return (x.mT if m > n else x).float()


def _step_adam_with_optional_ratio(
    adam: torch.optim.AdamW | None,
    scale: float,
    track_ratio: bool,
) -> tuple[float, float, bool] | None:
    """Step AdamW and optionally measure exact ||Δw||_F and ||w||_F safely."""
    if adam is None:
        return None
    for group in adam.param_groups:
        group["lr"] = group["peak"] * scale

    if not track_ratio:
        adam.step()
        return None

    params = [p for g in adam.param_groups for p in g["params"]]
    total_bytes = sum(p.numel() * p.element_size() for p in params)
    # Check free GPU memory so we never risk OOM on 80 GB GPUs
    snapshot_all = True
    if params and params[0].is_cuda:
        free_b, _ = torch.cuda.mem_get_info(params[0].device)
        snapshot_all = free_b > (total_bytes * 2 + (4 << 30))

    if snapshot_all:
        pre = [p.detach().clone() for p in params]
        adam.step()
        upd_sq = 0.0
        w_sq = 0.0
        for p, w0 in zip(params, pre, strict=True):
            w0_f = w0.float()
            w_sq += float(w0_f.square().sum().item())
            upd_sq += float((p.detach().float() - w0_f).square().sum().item())
        del pre
        return math.sqrt(upd_sq), math.sqrt(w_sq), True

    # Low-VRAM fallback: measure non-hash tensors (<= 4M elements each)
    small_idx = [idx for idx, p in enumerate(params) if p.numel() <= 4_000_000]
    pre = [params[idx].detach().clone() for idx in small_idx]
    adam.step()
    upd_sq = 0.0
    w_sq = 0.0
    for idx, w0 in zip(small_idx, pre, strict=True):
        w0_f = w0.float()
        w_sq += float(w0_f.square().sum().item())
        upd_sq += float((params[idx].detach().float() - w0_f).square().sum().item())
    del pre
    return math.sqrt(upd_sq), math.sqrt(w_sq), False


class NorMuonW7Optim:
    """Wave 7 NorMuon (2D trunk NS-5 + native 3D MoE NS-3) + AdamW (+ optional Safe Dense AdEMAMix)."""

    def __init__(
        self,
        model: torch.nn.Module,
        batch: int = 80,
        lr_matrix: float = 0.013,
        lr_tokens: float = 0.008,
        lr_pairs: float = 0.008,
        lr_head: float = 0.0016,
        lr_scalar: float = 0.006,
        wd_matrix: float = 0.025,
        wd_tokens: float = 0.0,
        wd_pairs: float = 0.03,
        wd_head: float = 0.015,
        wd_ve: float = 0.01,
        ns_iters: int = 5,
        expert_ns_iters: int = 3,
        normuon_power: float = 0.25,
        beta2_base: float = 0.96,
        beta2_ref_batch: float = 100.0,
        warmup: int = 30,
        ramp: int = 800,
        decay_frac: float = 0.40,
        decay_shape: str = "sqrt",
        floor: float = 0.005,
        cautious_wd: bool = True,
        use_ademamix: bool = False,
        ademamix_alpha: float = 3.0,
        ademamix_beta3: float = 0.995,
        ademamix_t_frac: float = 0.25,
    ):
        self.lr_matrix = lr_matrix
        self.wd_matrix = wd_matrix
        self.ns_iters = ns_iters
        self.expert_ns_iters = expert_ns_iters
        self.normuon_power = normuon_power
        self.warmup = warmup
        self.ramp = ramp
        self.decay_frac = decay_frac
        self.decay_shape = decay_shape
        self.floor = floor
        self.cautious_wd = cautious_wd
        self.use_ademamix = use_ademamix
        self.lr_tokens = lr_tokens
        self.lr_pairs = lr_pairs
        self.lr_head = lr_head
        self.lr_scalar = lr_scalar
        self.wd_tokens = wd_tokens
        self.wd_pairs = wd_pairs
        self.wd_head = wd_head
        self.wd_ve = wd_ve
        self.ademamix_alpha = ademamix_alpha
        self.ademamix_beta3 = ademamix_beta3
        self.ademamix_t_frac = ademamix_t_frac

        cfg = model.config
        self.d_model = cfg.hidden_size
        self.q_dim = cfg.attn_dim
        self.kv_dim = cfg.num_kv_heads * cfg.head_dim

        beta2 = beta2_base ** (batch / beta2_ref_batch)
        self.beta2 = beta2
        is_cuda = next(model.parameters()).is_cuda

        muon_2d, muon_3d, amix_groups, adam_groups = split_w7_params(
            model,
            lr_tokens=lr_tokens,
            lr_pairs=lr_pairs,
            lr_head=lr_head,
            lr_scalar=lr_scalar,
            wd_tokens=wd_tokens,
            wd_pairs=wd_pairs,
            wd_head=wd_head,
            wd_ve=wd_ve,
            use_ademamix=use_ademamix,
        )
        verify_partition_integrity(model, muon_2d, muon_3d, amix_groups, adam_groups, strict_backbone_2d=False)

        self._trunk_2d_named = list(muon_2d)
        self._experts_3d_named = list(muon_3d)

        self.ademamix = (
            SafeAdEMAMixOptim(
                amix_groups,
                beta1=0.9,
                beta2=beta2,
                beta3=ademamix_beta3,
                alpha=ademamix_alpha,
                t_alpha_beta3_frac=ademamix_t_frac,
            )
            if (use_ademamix and amix_groups)
            else None
        )
        self.adam = torch.optim.AdamW(adam_groups, betas=(0.9, beta2), fused=is_cuda) if adam_groups else None

        # Group 2D trunk params by (m, n, role)
        self.groups_2d: dict[tuple[int, int, str], list[torch.nn.Parameter]] = {}
        for name, p in muon_2d:
            if name.endswith("qkv.weight"):
                role = "qkv"
            elif ".up.weight" in name:
                role = "up"
            else:
                role = "std"
            self.groups_2d.setdefault((p.shape[0], p.shape[1], role), []).append(p)

        self.buf_2d = [ps[0].new_zeros(len(ps), m, n) for (m, n, _), ps in self.groups_2d.items()]
        self.rv_2d = [
            ps[0].new_zeros(len(ps), 1, n) if role == "up" else ps[0].new_zeros(len(ps), m, 1)
            for (m, n, role), ps in self.groups_2d.items()
        ]

        # Group 3D native MoE params by (E, m, n, role)
        self.groups_3d: dict[tuple[int, int, int, str], list[torch.nn.Parameter]] = {}
        for name, p in muon_3d:
            role = "exp_up" if name.endswith(".w_up") else "exp_down"
            self.groups_3d.setdefault((p.shape[0], p.shape[1], p.shape[2], role), []).append(p)

        self.buf_3d = [ps[0].new_zeros(len(ps) * e, m, n) for (e, m, n, _), ps in self.groups_3d.items()]
        self.rv_3d = [
            ps[0].new_zeros(len(ps) * e, 1, n) if role == "exp_up" else ps[0].new_zeros(len(ps) * e, m, 1)
            for (e, m, n, role), ps in self.groups_3d.items()
        ]
        self.last_diag: dict[str, Any] = {}

    def group_params_dict(self) -> dict[str, list[torch.nn.Parameter]]:
        return {
            "trunk_2d": [p for _, p in self._trunk_2d_named],
            "experts_3d": [p for _, p in self._experts_3d_named],
            "aux_ademamix": list(self.ademamix._params_flat) if self.ademamix is not None else [],
            "aux_adamw": [p for g in self.adam.param_groups for p in g["params"]] if self.adam is not None else [],
        }

    def lr_2d_at(self, i: int, steps: int) -> float:
        return self.lr_matrix * lr_wsd_scale(i, steps, self.warmup, self.decay_frac, self.decay_shape, self.floor)

    def lr_3d_at(self, i: int, steps: int) -> float:
        return self.lr_matrix * lr_wsd_scale(i, steps, self.warmup, self.decay_frac, self.decay_shape, self.floor)

    def total_flops(self, steps: int) -> int:
        per_step = 0
        for (m, n, role), ps in self.groups_2d.items():
            if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
                q_cost = 2 * _ns_cost(self.q_dim // 2, n, self.ns_iters)
                per_step += len(ps) * (q_cost + 2 * _ns_cost(self.kv_dim, n, self.ns_iters))
            else:
                per_step += len(ps) * _ns_cost(m, n, self.ns_iters)
        for (e, m, n, _), ps in self.groups_3d.items():
            per_step += len(ps) * e * _ns_cost(m, n, self.expert_ns_iters)
        if self.ademamix is not None:
            per_step += 8 * self.ademamix.num_params()
        return per_step * steps

    def _ortho(self, mat: torch.Tensor, iters: int) -> torch.Tensor:
        return _ortho_ns(mat, iters)

    def state_dict(self) -> dict:
        return {
            "kind": "normuon_w7",
            "adam": self.adam.state_dict() if self.adam is not None else None,
            "ademamix": self.ademamix.state_dict() if self.ademamix is not None else None,
            "buf_2d": [b.detach().cpu() for b in self.buf_2d],
            "rv_2d": [b.detach().cpu() for b in self.rv_2d],
            "buf_3d": [b.detach().cpu() for b in self.buf_3d],
            "rv_3d": [b.detach().cpu() for b in self.rv_3d],
        }

    def load_state_dict(self, state: dict, device: str):
        if self.adam is not None and state.get("adam") is not None:
            self.adam.load_state_dict(state["adam"])
        if self.ademamix is not None and state.get("ademamix") is not None:
            self.ademamix.load_state_dict(state["ademamix"], device)
        for dst, src in zip(self.buf_2d, state["buf_2d"], strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.rv_2d, state["rv_2d"], strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.buf_3d, state["buf_3d"], strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.rv_3d, state["rv_3d"], strict=True):
            dst.copy_(src.to(device))

    def _compute_normuon_update(
        self,
        grad: torch.Tensor,
        w_stack: torch.Tensor,
        buf: torch.Tensor,
        rv: torch.Tensor,
        role: str,
        beta: float,
        lr: float,
        iters: int,
        is_exp: bool,
    ):
        m, n = grad.shape[-2], grad.shape[-1]
        active = grad.ne(0).any(dim=(-2, -1), keepdim=True) if is_exp else None

        dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
        denom_c = (grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
        mom = (beta + 0.05 * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
        new_buf = buf.lerp(grad, 1.0 - mom)
        buf.copy_(torch.where(active, new_buf, buf) if active is not None else new_buf)
        upd_in = grad.lerp(buf, mom)

        if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
            q_g, k_g, v_g = upd_in.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-2)
            q1, q2 = q_g.chunk(2, dim=-2)
            q_o = torch.cat((self._ortho(q1, iters), self._ortho(q2, iters)), dim=-2)
            update = torch.cat((q_o, self._ortho(k_g, iters), self._ortho(v_g, iters)), dim=-2)
        else:
            update = self._ortho(upd_in, iters)

        step_scale = lr * max(1.0, math.sqrt(m / n))
        if role in ("up", "exp_up"):
            stat = grad.square().mean(dim=-2, keepdim=True)
            floor_v = stat.mean(dim=-1, keepdim=True) * 1e-4
        else:
            stat = grad.square().mean(dim=-1, keepdim=True)
            floor_v = stat.mean(dim=-2, keepdim=True) * 1e-4
        new_rv = rv.lerp(stat, 0.05)
        rv.copy_(torch.where(active, new_rv, rv) if active is not None else new_rv)

        target = update.norm(dim=(-2, -1), keepdim=True)
        if step_scale > 0.0:
            w_norm = w_stack.norm(dim=(-2, -1), keepdim=True)
            limit = w_norm * (0.02 / step_scale)
            target = torch.where(limit > 0, target.minimum(limit), target)
        denom = rv.maximum(floor_v).clamp_min(1e-30).pow(self.normuon_power)
        update = update / denom
        update = update * (target / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
        if active is not None:
            update = torch.where(active, update, torch.zeros_like(update))
        return update, step_scale, active

    @torch.no_grad()
    def step(self, i: int, steps: int, track_ratios: bool = False) -> float:
        scale = lr_wsd_scale(i, steps, self.warmup, self.decay_frac, self.decay_shape, self.floor)
        adam_stat = _step_adam_with_optional_ratio(self.adam, scale, track_ratios)

        amix_stat = None
        if self.ademamix is not None:
            for group in self.ademamix.param_groups:
                group["lr"] = group["peak"] * scale
            amix_stat = self.ademamix.step(steps, track_ratio=track_ratios)

        beta = min(0.95, 0.85 + i / max(1, self.ramp))
        lr = self.lr_matrix * scale

        t2_upd_sq, t2_w_sq = 0.0, 0.0
        # 1) 2D trunk NorMuon (NS-5)
        for buf, rv, ((m, n, role), ps) in zip(self.buf_2d, self.rv_2d, self.groups_2d.items(), strict=True):
            grad = torch.stack([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps])
            w_stack = torch.stack([p.detach() for p in ps])
            update, step_scale, _ = self._compute_normuon_update(
                grad, w_stack, buf, rv, role, beta, lr, self.ns_iters, is_exp=False
            )
            if self.cautious_wd and self.wd_matrix > 0.0:
                wd_mask = ((update * w_stack) > 0).to(w_stack.dtype)
                torch._foreach_add_(ps, (w_stack * wd_mask).unbind(), alpha=-self.wd_matrix * lr)
            elif self.wd_matrix > 0.0:
                torch._foreach_mul_(ps, 1.0 - self.wd_matrix * lr)
            torch._foreach_add_(ps, update.unbind(), alpha=-step_scale)
            if track_ratios:
                w_new = torch.stack([p.detach() for p in ps])
                t2_w_sq += float(w_stack.float().square().sum().item())
                t2_upd_sq += float((w_new.float() - w_stack.float()).square().sum().item())

        e3_upd_sq, e3_w_sq = 0.0, 0.0
        # 2) Native 3D MoE NorMuon (NS-3) batched across all 18 layers x E experts
        for buf, rv, ((e, m, n, role), ps) in zip(self.buf_3d, self.rv_3d, self.groups_3d.items(), strict=True):
            grad = torch.cat([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps], dim=0)
            w_stack = torch.cat([p.detach() for p in ps], dim=0)
            update, step_scale, active = self._compute_normuon_update(
                grad, w_stack, buf, rv, role, beta, lr, self.expert_ns_iters, is_exp=True
            )
            if self.cautious_wd and self.wd_matrix > 0.0:
                wd_mask = (((update * w_stack) > 0) & active).to(w_stack.dtype)
                torch._foreach_add_(ps, (w_stack * wd_mask).chunk(len(ps), dim=0), alpha=-self.wd_matrix * lr)
            elif self.wd_matrix > 0.0:
                torch._foreach_mul_(ps, 1.0 - self.wd_matrix * lr)
            torch._foreach_add_(ps, update.chunk(len(ps), dim=0), alpha=-step_scale)
            if track_ratios:
                w_new = torch.cat([p.detach() for p in ps], dim=0)
                e3_w_sq += float(w_stack.float().square().sum().item())
                e3_upd_sq += float((w_new.float() - w_stack.float()).square().sum().item())

        if track_ratios:
            self.last_diag = _format_ratio_diag(
                t2=(math.sqrt(t2_upd_sq), math.sqrt(t2_w_sq)),
                e3=(math.sqrt(e3_upd_sq), math.sqrt(e3_w_sq)),
                amix=amix_stat,
                adam=adam_stat,
            )
        return lr

    def param_manifest(self, model: torch.nn.Module) -> dict[str, Any]:
        return build_param_manifest(model, self)


# =============================================================================
# Full Two-Sided SOAP (batched per layer) for the 72 2D backbone matrices (M2)
# =============================================================================

class SOAP2DW7:
    """Full Two-Sided SOAP (Vyas et al., ICLR 2025, arXiv:2409.11321) batched by layer shape.

    Operates EXCLUSIVELY on the 2D attention (`qkv.weight`, `proj.weight`) and shared FFN
    (`shared_ffn.up.weight`, `shared_ffn.down.weight`) matrices of `Gen27W7ForCausalLM`.
    `qkv.weight` `(q_dim + 2*kv_dim, d)` is explicitly partitioned along rows into independent
    `Q (q_dim, d)`, `K (kv_dim, d)`, `V (kv_dim, d)` blocks without changing `forward()`.
    """

    def __init__(
        self,
        named_params_2d: list[tuple[str, torch.nn.Parameter]],
        q_dim: int,
        kv_dim: int,
        *,
        lr: float = 0.0014,
        betas: tuple[float, float] = (0.95, 0.95),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.025,
        precondition_frequency: int = 20,
        max_precond_dim: int = 4096,
        cautious_wd: bool = True,
    ):
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.shampoo_beta = float(shampoo_beta)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.precondition_frequency = max(1, int(precondition_frequency))
        self.max_precond_dim = int(max_precond_dim)
        self.cautious_wd = bool(cautious_wd)
        self.q_dim = int(q_dim)
        self.kv_dim = int(kv_dim)
        self.step_count = 0

        # Group by (m, n, role) preserving insertion order for deterministic state_dict
        self.groups: dict[tuple[int, int, str], list[torch.nn.Parameter]] = {}
        self.group_names: dict[tuple[int, int, str], list[str]] = {}
        for name, p in named_params_2d:
            if name.endswith(".qkv.weight"):
                role = "qkv"
                if p.shape[0] != self.q_dim + 2 * self.kv_dim:
                    raise ValueError(
                        f"Unexpected qkv.weight shape {tuple(p.shape)} vs q_dim={self.q_dim}, kv_dim={self.kv_dim}"
                    )
            elif name.endswith(".proj.weight"):
                role = "proj"
            elif name.endswith(".shared_ffn.up.weight"):
                role = "shared_up"
            elif name.endswith(".shared_ffn.down.weight"):
                role = "shared_down"
            else:
                raise ValueError(f"Parameter {name} is not an allowed SOAP 2D backbone matrix")
            key = (p.shape[0], p.shape[1], role)
            self.groups.setdefault(key, []).append(p)
            self.group_names.setdefault(key, []).append(name)

        # Allocate per-block FP32 SOAP state.
        # For `qkv`, allocate 3 independent sub-blocks: Q(q_dim, n), K(kv_dim, n), V(kv_dim, n).
        self.block_states: list[list[dict[str, Any]]] = []
        for (m, n, role), ps in self.groups.items():
            b = len(ps)
            dev = ps[0].device
            if role == "qkv":
                sub_specs = [
                    ("q", self.q_dim, n),
                    ("k", self.kv_dim, n),
                    ("v", self.kv_dim, n),
                ]
            else:
                sub_specs = [(role, m, n)]
            g_blocks = []
            for sub_name, sm, sn in sub_specs:
                use_l = sm <= self.max_precond_dim
                use_r = sn <= self.max_precond_dim
                g_blocks.append(
                    {
                        "sub_name": sub_name,
                        "m": sm,
                        "n": sn,
                        "use_l": use_l,
                        "use_r": use_r,
                        "exp_avg": torch.zeros((b, sm, sn), device=dev, dtype=torch.float32),
                        "exp_avg_sq": torch.zeros((b, sm, sn), device=dev, dtype=torch.float32),
                        "L": torch.zeros((b, sm, sm), device=dev, dtype=torch.float32) if use_l else None,
                        "R": torch.zeros((b, sn, sn), device=dev, dtype=torch.float32) if use_r else None,
                        "Q_L": None,
                        "Q_R": None,
                    }
                )
            self.block_states.append(g_blocks)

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
        eye = torch.eye(mat.size(-1), device=mat.device, dtype=torch.float32)
        sym = 0.5 * (mat + mat.mT) + 1e-30 * eye
        _, q = torch.linalg.eigh(sym)
        return q.flip(-1).contiguous()

    @staticmethod
    def _update_eigenbasis_qr(
        mat: torch.Tensor,
        q_prev: torch.Tensor,
        exp_avg_sq: torch.Tensor,
        dim_axis: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sym = 0.5 * (mat + mat.mT)
        rayleigh = (q_prev * (sym @ q_prev)).sum(dim=-2)  # (B, d)
        order = torch.argsort(rayleigh, dim=-1, descending=True)

        idx_q = order.unsqueeze(-2).expand_as(q_prev)
        q_sorted = torch.gather(q_prev, -1, idx_q)
        if dim_axis == -2:
            idx_v = order.unsqueeze(-1).expand_as(exp_avg_sq)
            exp_avg_sq = torch.gather(exp_avg_sq, -2, idx_v)
        else:
            idx_v = order.unsqueeze(-2).expand_as(exp_avg_sq)
            exp_avg_sq = torch.gather(exp_avg_sq, -1, idx_v)

        y = sym @ q_sorted
        # Tiny diagonal fallback guards strictly zero-gradient blocks without altering active blocks
        zero_blk = y.abs().amax(dim=(-2, -1), keepdim=True) == 0
        if zero_blk.any():
            y = torch.where(zero_blk, q_sorted, y)
        q_new, r = torch.linalg.qr(y)
        signs = torch.where(torch.diagonal(r, dim1=-2, dim2=-1) < 0, -1.0, 1.0)
        q_new = q_new * signs.unsqueeze(-2)
        bad = ~torch.isfinite(q_new).all(dim=(-2, -1), keepdim=True)
        if bad.any():
            q_new = torch.where(bad, q_sorted, q_new)
        return q_new.contiguous(), exp_avg_sq.contiguous()

    def _step_subblock(self, g_3d: torch.Tensor, st: dict[str, Any], step_t: int) -> torch.Tensor:
        b1, b2, b_sh, eps = self.beta1, self.beta2, self.shampoo_beta, self.eps
        freq = self.precondition_frequency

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

        if step_t == 1:
            if st["use_l"]:
                st["Q_L"] = self._init_eigenbasis(st["L"])
            if st["use_r"]:
                st["Q_R"] = self._init_eigenbasis(st["R"])
        elif step_t % freq == 0:
            if st["use_l"]:
                st["Q_L"], st["exp_avg_sq"] = self._update_eigenbasis_qr(
                    st["L"], st["Q_L"], st["exp_avg_sq"], dim_axis=-2
                )
            if st["use_r"]:
                st["Q_R"], st["exp_avg_sq"] = self._update_eigenbasis_qr(
                    st["R"], st["Q_R"], st["exp_avg_sq"], dim_axis=-1
                )

        q_l, q_r = st["Q_L"], st["Q_R"]
        st["exp_avg"].lerp_(g_3d, 1.0 - b1)
        g_rot = self._project(g_3d, q_l, q_r)
        st["exp_avg_sq"].lerp_(g_rot.square(), 1.0 - b2)

        bc1 = 1.0 - b1 ** step_t
        bc2 = 1.0 - b2 ** step_t
        m_rot = self._project(st["exp_avg"] / bc1, q_l, q_r)
        u_rot = m_rot / ((st["exp_avg_sq"] / bc2).sqrt() + eps)
        return self._project_back(u_rot, q_l, q_r)

    @torch.no_grad()
    def step(self, lr_t: float, track_ratio: bool = False) -> tuple[float, float] | None:
        self.step_count += 1
        step_t = self.step_count
        wd = self.weight_decay
        upd_sq = 0.0
        w_sq = 0.0

        for ((m, n, role), ps), g_blocks in zip(self.groups.items(), self.block_states, strict=True):
            grad = torch.stack([p.grad.float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32) for p in ps])
            w_stack = torch.stack([p.detach() for p in ps])

            if role == "qkv":
                g_q, g_k, g_v = grad.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-2)
                u_q = self._step_subblock(g_q, g_blocks[0], step_t)
                u_k = self._step_subblock(g_k, g_blocks[1], step_t)
                u_v = self._step_subblock(g_v, g_blocks[2], step_t)
                upd = torch.cat((u_q, u_k, u_v), dim=-2).to(dtype=w_stack.dtype)
            else:
                upd = self._step_subblock(grad, g_blocks[0], step_t).to(dtype=w_stack.dtype)

            if self.cautious_wd and wd > 0.0:
                wd_mask = ((upd * w_stack) > 0).to(w_stack.dtype)
                torch._foreach_add_(ps, (w_stack * wd_mask).unbind(), alpha=-wd * lr_t)
            elif wd > 0.0:
                torch._foreach_mul_(ps, 1.0 - wd * lr_t)
            torch._foreach_add_(ps, upd.unbind(), alpha=-lr_t)

            if track_ratio:
                w_new = torch.stack([p.detach() for p in ps])
                w_sq += float(w_stack.float().square().sum().item())
                upd_sq += float((w_new.float() - w_stack.float()).square().sum().item())

        if track_ratio:
            return math.sqrt(upd_sq), math.sqrt(w_sq)
        return None

    def total_flops(self, steps: int) -> int:
        """Exact linear algebra + elementwise FLOPs of Full Two-Sided SOAP over `steps`."""
        if steps <= 0:
            return 0
        freq = self.precondition_frequency
        n_qr = steps // freq
        total_f = 0.0
        for ((_, _, _), ps), g_blocks in zip(self.groups.items(), self.block_states, strict=True):
            b = len(ps)
            for st in g_blocks:
                m, n = st["m"], st["n"]
                ul, ur = st["use_l"], st["use_r"]
                step_f = 10.0 * m * n  # Adam moment updates + sqrt/div + CWD
                qr_f = 0.0
                eigh_f = 0.0
                if ul:
                    # L += G G^T (2 m^2 n) + 3 projections (g_rot, m_rot, project_back) = 4 * 2 m^2 n
                    step_f += 8.0 * m * m * n
                    # Rayleigh sym@Q (2 m^3) + sym@Q_sorted (2 m^3) + Householder QR (4/3 m^3) = 16/3 m^3
                    qr_f += (16.0 / 3.0) * (m ** 3)
                    eigh_f += 9.0 * (m ** 3)
                if ur:
                    step_f += 8.0 * n * n * m
                    qr_f += (16.0 / 3.0) * (n ** 3)
                    eigh_f += 9.0 * (n ** 3)
                total_f += b * (steps * step_f + n_qr * qr_f + eigh_f)
        return int(round(total_f))

    def state_bytes(self) -> int:
        total = 0
        for g_blocks in self.block_states:
            for st in g_blocks:
                for k in ("exp_avg", "exp_avg_sq", "L", "R", "Q_L", "Q_R"):
                    t = st[k]
                    if t is not None:
                        total += t.numel() * t.element_size()
                    elif k == "Q_L" and st["use_l"]:
                        total += st["L"].numel() * st["L"].element_size()
                    elif k == "Q_R" and st["use_r"]:
                        total += st["R"].numel() * st["R"].element_size()
        return total

    def state_dict(self) -> dict[str, Any]:
        serialized = []
        for g_blocks in self.block_states:
            ser_g = []
            for st in g_blocks:
                ser_g.append(
                    {
                        "sub_name": st["sub_name"],
                        "exp_avg": st["exp_avg"].detach().cpu(),
                        "exp_avg_sq": st["exp_avg_sq"].detach().cpu(),
                        "L": st["L"].detach().cpu() if st["L"] is not None else None,
                        "R": st["R"].detach().cpu() if st["R"] is not None else None,
                        "Q_L": st["Q_L"].detach().cpu() if st["Q_L"] is not None else None,
                        "Q_R": st["Q_R"].detach().cpu() if st["Q_R"] is not None else None,
                    }
                )
            serialized.append(ser_g)
        return {"step_count": self.step_count, "blocks": serialized}

    def load_state_dict(self, sd: dict[str, Any], device: str) -> None:
        self.step_count = int(sd["step_count"])
        for g_blocks, ser_g in zip(self.block_states, sd["blocks"], strict=True):
            for st, ser in zip(g_blocks, ser_g, strict=True):
                assert st["sub_name"] == ser["sub_name"], (st["sub_name"], ser["sub_name"])
                st["exp_avg"].copy_(ser["exp_avg"].to(device))
                st["exp_avg_sq"].copy_(ser["exp_avg_sq"].to(device))
                if st["L"] is not None and ser["L"] is not None:
                    st["L"].copy_(ser["L"].to(device))
                if st["R"] is not None and ser["R"] is not None:
                    st["R"].copy_(ser["R"].to(device))
                st["Q_L"] = ser["Q_L"].to(device).clone() if ser["Q_L"] is not None else None
                st["Q_R"] = ser["Q_R"].to(device).clone() if ser["Q_R"] is not None else None


class HybridSOAPW7Optim:
    """Wave 7 Hybrid Optimizer for M2:
    - 72 2D attention + shared_ffn matrices -> Full Two-Sided SOAP (`SOAP2DW7`, CWD, Q/K/V split)
    - 36 3D MoE expert tensors (`w_up`, `w_down`) -> Native NorMuon 3D (NS-3, CWD)
    - Dense auxiliary 2D matrices -> Native Safe Dense-Only AdEMAMix (when `use_ademamix=True`)
    - Hashes, morph, value_emb, routers/gates, 1D/scalars/splines/convs -> Fused AdamW
    """

    def __init__(
        self,
        model: torch.nn.Module,
        batch: int = 64,
        # SOAP 2D trunk hyperparameters
        lr_soap: float = 0.0014,
        wd_soap: float = 0.025,
        soap_betas: tuple[float, float] = (0.95, 0.95),
        soap_shampoo_beta: float = 0.95,
        soap_precond_freq: int = 20,
        soap_max_precond_dim: int = 4096,
        soap_eps: float = 1e-8,
        # Native NorMuon 3D experts hyperparameters
        lr_matrix: float = 0.0125,
        wd_matrix: float = 0.025,
        expert_ns_iters: int = 3,
        normuon_power: float = 0.25,
        # Native auxiliary hyperparameters (identical to M0)
        lr_tokens: float = 0.008,
        lr_pairs: float = 0.008,
        lr_head: float = 0.0016,
        lr_scalar: float = 0.006,
        wd_tokens: float = 0.0,
        wd_pairs: float = 0.03,
        wd_head: float = 0.015,
        wd_ve: float = 0.01,
        beta2_base: float = 0.96,
        beta2_ref_batch: float = 100.0,
        warmup: int = 30,
        ramp: int = 600,
        decay_frac: float = 0.40,
        decay_shape: str = "sqrt",
        floor: float = 0.005,
        cautious_wd: bool = True,
        use_ademamix: bool = True,
        ademamix_alpha: float = 3.0,
        ademamix_beta3: float = 0.995,
        ademamix_t_frac: float = 0.25,
    ):
        self.lr_soap = lr_soap
        self.wd_soap = wd_soap
        self.soap_betas = tuple(soap_betas)
        self.soap_shampoo_beta = soap_shampoo_beta
        self.soap_precond_freq = soap_precond_freq
        self.soap_max_precond_dim = soap_max_precond_dim
        self.lr_matrix = lr_matrix
        self.wd_matrix = wd_matrix
        self.expert_ns_iters = expert_ns_iters
        self.normuon_power = normuon_power
        self.warmup = warmup
        self.ramp = ramp
        self.decay_frac = decay_frac
        self.decay_shape = decay_shape
        self.floor = floor
        self.cautious_wd = cautious_wd
        self.use_ademamix = use_ademamix
        self.lr_tokens = lr_tokens
        self.lr_pairs = lr_pairs
        self.lr_head = lr_head
        self.lr_scalar = lr_scalar
        self.wd_tokens = wd_tokens
        self.wd_pairs = wd_pairs
        self.wd_head = wd_head
        self.wd_ve = wd_ve
        self.ademamix_alpha = ademamix_alpha
        self.ademamix_beta3 = ademamix_beta3
        self.ademamix_t_frac = ademamix_t_frac

        cfg = model.config
        self.d_model = cfg.hidden_size
        self.q_dim = cfg.attn_dim
        self.kv_dim = cfg.num_kv_heads * cfg.head_dim

        beta2 = beta2_base ** (batch / beta2_ref_batch)
        self.beta2 = beta2
        is_cuda = next(model.parameters()).is_cuda

        trunk_2d, muon_3d, amix_groups, adam_groups = split_w7_params(
            model,
            lr_tokens=lr_tokens,
            lr_pairs=lr_pairs,
            lr_head=lr_head,
            lr_scalar=lr_scalar,
            wd_tokens=wd_tokens,
            wd_pairs=wd_pairs,
            wd_head=wd_head,
            wd_ve=wd_ve,
            use_ademamix=use_ademamix,
        )
        # Strict check: ONLY explicit attention + shared_ffn 2D matrices enter SOAP,
        # and every trainable parameter appears in exactly one group!
        verify_partition_integrity(
            model, trunk_2d, muon_3d, amix_groups, adam_groups, strict_backbone_2d=True
        )

        self._trunk_2d_named = list(trunk_2d)
        self._experts_3d_named = list(muon_3d)

        self.soap_2d = SOAP2DW7(
            trunk_2d,
            q_dim=self.q_dim,
            kv_dim=self.kv_dim,
            lr=lr_soap,
            betas=soap_betas,
            shampoo_beta=soap_shampoo_beta,
            eps=soap_eps,
            weight_decay=wd_soap,
            precondition_frequency=soap_precond_freq,
            max_precond_dim=soap_max_precond_dim,
            cautious_wd=cautious_wd,
        )

        self.ademamix = (
            SafeAdEMAMixOptim(
                amix_groups,
                beta1=0.9,
                beta2=beta2,
                beta3=ademamix_beta3,
                alpha=ademamix_alpha,
                t_alpha_beta3_frac=ademamix_t_frac,
            )
            if (use_ademamix and amix_groups)
            else None
        )
        self.adam = torch.optim.AdamW(adam_groups, betas=(0.9, beta2), fused=is_cuda) if adam_groups else None

        # Native 3D MoE experts stay on NorMuon 3D (NS-3)
        self.groups_3d: dict[tuple[int, int, int, str], list[torch.nn.Parameter]] = {}
        for name, p in muon_3d:
            role = "exp_up" if name.endswith(".w_up") else "exp_down"
            self.groups_3d.setdefault((p.shape[0], p.shape[1], p.shape[2], role), []).append(p)

        self.buf_3d = [ps[0].new_zeros(len(ps) * e, m, n) for (e, m, n, _), ps in self.groups_3d.items()]
        self.rv_3d = [
            ps[0].new_zeros(len(ps) * e, 1, n) if role == "exp_up" else ps[0].new_zeros(len(ps) * e, m, 1)
            for (e, m, n, role), ps in self.groups_3d.items()
        ]
        self.last_diag: dict[str, Any] = {}

    def group_params_dict(self) -> dict[str, list[torch.nn.Parameter]]:
        return {
            "trunk_2d": [p for _, p in self._trunk_2d_named],
            "experts_3d": [p for _, p in self._experts_3d_named],
            "aux_ademamix": list(self.ademamix._params_flat) if self.ademamix is not None else [],
            "aux_adamw": [p for g in self.adam.param_groups for p in g["params"]] if self.adam is not None else [],
        }

    def lr_2d_at(self, i: int, steps: int) -> float:
        return self.lr_soap * lr_wsd_scale(i, steps, self.warmup, self.decay_frac, self.decay_shape, self.floor)

    def lr_3d_at(self, i: int, steps: int) -> float:
        return self.lr_matrix * lr_wsd_scale(i, steps, self.warmup, self.decay_frac, self.decay_shape, self.floor)

    def total_flops(self, steps: int) -> int:
        soap_f = self.soap_2d.total_flops(steps)
        per_step_rest = 0
        for (e, m, n, _), ps in self.groups_3d.items():
            per_step_rest += len(ps) * e * _ns_cost(m, n, self.expert_ns_iters)
        if self.ademamix is not None:
            per_step_rest += 8 * self.ademamix.num_params()
        return soap_f + per_step_rest * steps

    def state_dict(self) -> dict:
        return {
            "kind": "hybrid_soap_w7",
            "soap_2d": self.soap_2d.state_dict(),
            "adam": self.adam.state_dict() if self.adam is not None else None,
            "ademamix": self.ademamix.state_dict() if self.ademamix is not None else None,
            "buf_3d": [b.detach().cpu() for b in self.buf_3d],
            "rv_3d": [b.detach().cpu() for b in self.rv_3d],
        }

    def load_state_dict(self, state: dict, device: str):
        if state.get("kind") != "hybrid_soap_w7":
            raise ValueError(f"Expected hybrid_soap_w7 state_dict, got {state.get('kind')!r}")
        self.soap_2d.load_state_dict(state["soap_2d"], device)
        if self.adam is not None and state.get("adam") is not None:
            self.adam.load_state_dict(state["adam"])
        if self.ademamix is not None and state.get("ademamix") is not None:
            self.ademamix.load_state_dict(state["ademamix"], device)
        for dst, src in zip(self.buf_3d, state["buf_3d"], strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.rv_3d, state["rv_3d"], strict=True):
            dst.copy_(src.to(device))

    def _compute_normuon_3d_update(
        self,
        grad: torch.Tensor,
        w_stack: torch.Tensor,
        buf: torch.Tensor,
        rv: torch.Tensor,
        role: str,
        beta: float,
        lr: float,
    ):
        m, n = grad.shape[-2], grad.shape[-1]
        active = grad.ne(0).any(dim=(-2, -1), keepdim=True)

        dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
        denom_c = (grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
        mom = (beta + 0.05 * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
        new_buf = buf.lerp(grad, 1.0 - mom)
        buf.copy_(torch.where(active, new_buf, buf))
        upd_in = grad.lerp(buf, mom)

        update = _ortho_ns(upd_in, self.expert_ns_iters)
        step_scale = lr * max(1.0, math.sqrt(m / n))
        if role == "exp_up":
            stat = grad.square().mean(dim=-2, keepdim=True)
            floor_v = stat.mean(dim=-1, keepdim=True) * 1e-4
        else:
            stat = grad.square().mean(dim=-1, keepdim=True)
            floor_v = stat.mean(dim=-2, keepdim=True) * 1e-4
        new_rv = rv.lerp(stat, 0.05)
        rv.copy_(torch.where(active, new_rv, rv))

        target = update.norm(dim=(-2, -1), keepdim=True)
        if step_scale > 0.0:
            w_norm = w_stack.norm(dim=(-2, -1), keepdim=True)
            limit = w_norm * (0.02 / step_scale)
            target = torch.where(limit > 0, target.minimum(limit), target)
        denom = rv.maximum(floor_v).clamp_min(1e-30).pow(self.normuon_power)
        update = update / denom
        update = update * (target / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
        update = torch.where(active, update, torch.zeros_like(update))
        return update, step_scale, active

    @torch.no_grad()
    def step(self, i: int, steps: int, track_ratios: bool = False) -> float:
        scale = lr_wsd_scale(i, steps, self.warmup, self.decay_frac, self.decay_shape, self.floor)
        adam_stat = _step_adam_with_optional_ratio(self.adam, scale, track_ratios)

        amix_stat = None
        if self.ademamix is not None:
            for group in self.ademamix.param_groups:
                group["lr"] = group["peak"] * scale
            amix_stat = self.ademamix.step(steps, track_ratio=track_ratios)

        # 1) 2D attention + shared FFN -> Full Two-Sided SOAP
        lr_soap_t = self.lr_soap * scale
        t2_stat = self.soap_2d.step(lr_soap_t, track_ratio=track_ratios)

        # 2) Native 3D MoE experts -> NorMuon 3D (NS-3)
        beta = min(0.95, 0.85 + i / max(1, self.ramp))
        lr_3d_t = self.lr_matrix * scale
        e3_upd_sq, e3_w_sq = 0.0, 0.0
        for buf, rv, ((e, m, n, role), ps) in zip(self.buf_3d, self.rv_3d, self.groups_3d.items(), strict=True):
            grad = torch.cat([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps], dim=0)
            w_stack = torch.cat([p.detach() for p in ps], dim=0)
            update, step_scale, active = self._compute_normuon_3d_update(grad, w_stack, buf, rv, role, beta, lr_3d_t)
            if self.cautious_wd and self.wd_matrix > 0.0:
                wd_mask = (((update * w_stack) > 0) & active).to(w_stack.dtype)
                torch._foreach_add_(ps, (w_stack * wd_mask).chunk(len(ps), dim=0), alpha=-self.wd_matrix * lr_3d_t)
            elif self.wd_matrix > 0.0:
                torch._foreach_mul_(ps, 1.0 - self.wd_matrix * lr_3d_t)
            torch._foreach_add_(ps, update.chunk(len(ps), dim=0), alpha=-step_scale)
            if track_ratios:
                w_new = torch.cat([p.detach() for p in ps], dim=0)
                e3_w_sq += float(w_stack.float().square().sum().item())
                e3_upd_sq += float((w_new.float() - w_stack.float()).square().sum().item())

        if track_ratios:
            self.last_diag = _format_ratio_diag(
                t2=t2_stat,
                e3=(math.sqrt(e3_upd_sq), math.sqrt(e3_w_sq)),
                amix=amix_stat,
                adam=adam_stat,
            )
        return lr_soap_t

    def param_manifest(self, model: torch.nn.Module) -> dict[str, Any]:
        return build_param_manifest(model, self)


def _format_ratio_diag(
    t2: tuple[float, float] | None,
    e3: tuple[float, float] | None,
    amix: tuple[float, float] | None,
    adam: tuple[float, float, bool] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, val in (("trunk_2d", t2), ("experts_3d", e3), ("aux_ademamix", amix)):
        if val is not None:
            du, wn = val
            out[k] = {
                "upd_norm": round(du, 6),
                "weight_norm": round(wn, 4),
                "upd_to_weight": round(du / max(wn, 1e-12), 7),
            }
    if adam is not None:
        du, wn, full = adam
        out["aux_adamw"] = {
            "upd_norm": round(du, 6),
            "weight_norm": round(wn, 4),
            "upd_to_weight": round(du / max(wn, 1e-12), 7),
            "full_coverage": full,
        }
    return out


def compute_group_grad_norms(opt: NorMuonW7Optim | HybridSOAPW7Optim) -> dict[str, float]:
    """Compute per-group L2 gradient norms (after clip_grad_norm_)."""
    out: dict[str, float] = {}
    tot_sq = 0.0
    for gname, ps in opt.group_params_dict().items():
        sq = 0.0
        for p in ps:
            if p.grad is not None:
                sq += float(p.grad.detach().float().square().sum().item())
        out[gname] = round(math.sqrt(sq), 5)
        tot_sq += sq
    out["total"] = round(math.sqrt(tot_sq), 5)
    return out


def build_param_manifest(model: torch.nn.Module, opt: NorMuonW7Optim | HybridSOAPW7Optim) -> dict[str, Any]:
    """Build explicit manifest of every trainable parameter, group assignment, LR, WD, and moments."""
    is_soap = isinstance(opt, HybridSOAPW7Optim)
    id_to_name = {id(p): name for name, p in model.named_parameters() if p.requires_grad}

    entries: list[dict[str, Any]] = []
    seen: set[int] = set()

    # 1) trunk_2d
    for name, p in opt._trunk_2d_named:
        seen.add(id(p))
        if is_soap:
            split_spec = f"Q({opt.q_dim}x{p.shape[1]}),K({opt.kv_dim}x{p.shape[1]}),V({opt.kv_dim}x{p.shape[1]})" if name.endswith(".qkv.weight") else "full"
            entries.append(
                {
                    "name": name,
                    "shape": list(p.shape),
                    "numel": p.numel(),
                    "group": "trunk_2d",
                    "optimizer": "soap_full_two_sided",
                    "lr_peak": opt.lr_soap,
                    "wd": opt.wd_soap,
                    "cautious_wd": opt.cautious_wd,
                    "moments": {
                        "betas": list(opt.soap_betas),
                        "shampoo_beta": opt.soap_shampoo_beta,
                        "precondition_frequency": opt.soap_precond_freq,
                        "max_precond_dim": opt.soap_max_precond_dim,
                    },
                    "split": split_spec,
                }
            )
        else:
            split_spec = f"Q1({opt.q_dim//2}x{p.shape[1]}),Q2({opt.q_dim//2}x{p.shape[1]}),K({opt.kv_dim}x{p.shape[1]}),V({opt.kv_dim}x{p.shape[1]})" if name.endswith(".qkv.weight") else "full"
            entries.append(
                {
                    "name": name,
                    "shape": list(p.shape),
                    "numel": p.numel(),
                    "group": "trunk_2d",
                    "optimizer": f"normuon_2d_ns{opt.ns_iters}",
                    "lr_peak": opt.lr_matrix,
                    "wd": opt.wd_matrix,
                    "cautious_wd": opt.cautious_wd,
                    "moments": {"beta_ramp": [0.85, 0.95], "ramp_steps": opt.ramp, "normuon_power": opt.normuon_power},
                    "split": split_spec,
                }
            )

    # 2) experts_3d
    for name, p in opt._experts_3d_named:
        seen.add(id(p))
        entries.append(
            {
                "name": name,
                "shape": list(p.shape),
                "numel": p.numel(),
                "group": "experts_3d",
                "optimizer": f"normuon_3d_ns{opt.expert_ns_iters}",
                "lr_peak": opt.lr_matrix,
                "wd": opt.wd_matrix,
                "cautious_wd": opt.cautious_wd,
                "moments": {"beta_ramp": [0.85, 0.95], "ramp_steps": opt.ramp, "normuon_power": opt.normuon_power},
                "split": f"batched_experts({p.shape[0]})",
            }
        )

    # 3) aux_ademamix
    if opt.ademamix is not None:
        for g in opt.ademamix.param_groups:
            for p in g["params"]:
                seen.add(id(p))
                entries.append(
                    {
                        "name": id_to_name[id(p)],
                        "shape": list(p.shape),
                        "numel": p.numel(),
                        "group": "aux_ademamix",
                        "optimizer": "safe_ademamix",
                        "lr_peak": float(g["peak"]),
                        "wd": float(g["weight_decay"]),
                        "cautious_wd": False,
                        "moments": {
                            "beta1": opt.ademamix.beta1,
                            "beta2": round(opt.ademamix.beta2, 8),
                            "beta3": opt.ademamix.beta3,
                            "alpha": opt.ademamix.alpha,
                            "t_frac": opt.ademamix.t_frac,
                        },
                        "split": "none",
                    }
                )

    # 4) aux_adamw
    if opt.adam is not None:
        for g in opt.adam.param_groups:
            for p in g["params"]:
                seen.add(id(p))
                entries.append(
                    {
                        "name": id_to_name[id(p)],
                        "shape": list(p.shape),
                        "numel": p.numel(),
                        "group": "aux_adamw",
                        "optimizer": "adamw",
                        "lr_peak": float(g["peak"]),
                        "wd": float(g["weight_decay"]),
                        "cautious_wd": False,
                        "moments": {"beta1": 0.9, "beta2": round(opt.beta2, 8)},
                        "split": "none",
                    }
                )

    assert len(seen) == len(id_to_name), f"Manifest mismatch: {len(seen)} vs {len(id_to_name)}"

    summary: dict[str, dict[str, Any]] = {}
    for e in entries:
        grp = e["group"]
        s = summary.setdefault(grp, {"tensors": 0, "params": 0, "optimizers": set(), "lrs": set(), "wds": set()})
        s["tensors"] += 1
        s["params"] += e["numel"]
        s["optimizers"].add(e["optimizer"])
        s["lrs"].add(e["lr_peak"])
        s["wds"].add(e["wd"])

    summary_clean = {
        k: {
            "tensors": v["tensors"],
            "params": v["params"],
            "optimizers": sorted(v["optimizers"]),
            "lrs": sorted(v["lrs"]),
            "wds": sorted(v["wds"]),
        }
        for k, v in summary.items()
    }

    return {
        "optimizer_class": type(opt).__name__,
        "total_trainable_tensors": len(entries),
        "total_trainable_params": sum(e["numel"] for e in entries),
        "schedule": {
            "type": "wsd",
            "warmup_steps": opt.warmup,
            "decay_frac": opt.decay_frac,
            "decay_shape": opt.decay_shape,
            "floor": opt.floor,
        },
        "soap_state_bytes": opt.soap_2d.state_bytes() if is_soap else 0,
        "group_summary": summary_clean,
        "trunk_2d_explicit_names": [name for name, _ in opt._trunk_2d_named],
        "experts_3d_explicit_names": [name for name, _ in opt._experts_3d_named],
        "aux_ademamix_explicit_names": [e["name"] for e in entries if e["group"] == "aux_ademamix"],
        "parameters": entries,
    }


def estimate_omitted_flops_w7(
    model: torch.nn.Module,
    opt: NorMuonW7Optim | HybridSOAPW7Optim,
    batch: int,
    steps: int,
    seq_len: int,
) -> dict[str, Any]:
    """Estimate operations NOT counted by `flops_audit_w7.py` (FlopCounterMode + opt.total_flops).

    Provides an honest accounting check so we never claim `flops_audit_w7.py` is exact without proof.
    """
    c = model.config
    tokens = batch * seq_len * steps
    gdict = opt.group_params_dict()
    n_adam = sum(p.numel() for p in gdict["aux_adamw"])
    n_3d = sum(p.numel() for p in gdict["experts_3d"])
    n_2d = sum(p.numel() for p in gdict["trunk_2d"])

    # Elementwise AdamW (~12 ops/param/step)
    adamw_elem = 12 * n_adam * steps
    # Elementwise NorMuon (lerp, cosine dot, rv, norm scaling, CWD ~16 ops/param/step)
    normuon_params = n_3d + (0 if isinstance(opt, HybridSOAPW7Optim) else n_2d)
    normuon_elem = 16 * normuon_params * steps
    # Spline-KAN7 elementwise forward+backward (~24 ops per active FFN hidden element)
    active_ffn_width = c.moe_shared_dim + c.moe_topk * c.moe_expert_dim
    spline_kan_elem = 24 * c.num_hidden_layers * active_ffn_width * tokens
    # RMSNorm + SwiGLU/sigmoid gates + residual adds (~12 ops per hidden dim per layer * 4 norms)
    norms_elem = 48 * c.num_hidden_layers * c.hidden_size * tokens
    # Router bias sign update
    router_bias_ops = 3 * c.num_hidden_layers * c.moe_experts * steps

    total_omitted = adamw_elem + normuon_elem + spline_kan_elem + norms_elem + router_bias_ops
    return {
        "adamw_elementwise": adamw_elem,
        "normuon_elementwise": normuon_elem,
        "spline_kan7_elementwise": spline_kan_elem,
        "norms_and_residuals_est": norms_elem,
        "router_bias_update": router_bias_ops,
        "total_omitted_est": total_omitted,
        "pct_of_minigolfo_cap": round(100.0 * total_omitted / 300_000_000_000_000_000, 4),
    }
