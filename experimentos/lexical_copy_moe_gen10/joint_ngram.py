"""Memoria exacta causal y aislada por documento de n-gramas (co-entrenamiento desde el paso 0).

Implementacion limpia en PyTorch estandar y NumPy:
- Aislamiento estricto por `<eos>` dentro de cada ventana de hash.
- Causalidad estricta: epoca 1 chunk k usa solo filas [0, k * chunk_rows);
  epoca 2+ chunk k usa leave-one-chunk-out fuera de [k * chunk_rows, (k+1) * chunk_rows).
- Ordenacion por 16 cubos radix con int64 con signo para acotar memoria.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

JOINT_NG_ORDERS_DEFAULT: tuple[int, ...] = (3, 4, 5, 6, 7)

_NG_P: int = 0x9E3779B97F4A7C15 - (1 << 64)
_NG_M1: int = 0xBF58476D1CE4E5B9 - (1 << 64)
_NG_M2: int = 0x94D049BB133111EB - (1 << 64)
_NG_LOW: int = (1 << 14) - 1  # 16383 (vocab_size <= 16384)
_NG_SIGN: int = -(1 << 63)
_N_BUCKETS: int = 16


def _ng_shr(x: torch.Tensor, k: int) -> torch.Tensor:
    return (x >> k) & ((1 << (64 - k)) - 1)


def ng_hash_doc_isolated(
    input_ids: torch.Tensor,
    doc_ids: torch.Tensor,
    order: int,
    eos_token_id: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calcula el hash int64 de contexto h y la mascara valida aislada por `<eos>`."""
    if order < 1:
        raise ValueError(f"order debe ser >= 1, recibido {order}")
    B, T = input_ids.shape
    dev = input_ids.device
    if T < order:
        return (
            torch.zeros((B, T), dtype=torch.int64, device=dev),
            torch.zeros((B, T), dtype=torch.bool, device=dev),
        )
    ids64 = input_ids.to(torch.int64)
    d64 = doc_ids.to(torch.int64)
    pad_n = order - 1
    xp = F.pad(ids64 + 1, (pad_n, 0), value=0)
    dp = F.pad(d64, (pad_n, 0), value=-1)
    neq_p = F.pad(ids64 != int(eos_token_id), (pad_n, 0), value=False)

    h = torch.full((B, T), int(order), dtype=torch.int64, device=dev)
    valid = torch.ones((B, T), dtype=torch.bool, device=dev)
    if pad_n > 0:
        valid[:, :pad_n] = False
    for k in range(order):
        end = k + T
        h = h * _NG_P + xp[:, k:end]
        valid = valid & neq_p[:, k:end] & (dp[:, k:end] == d64)

    h = h ^ _ng_shr(h, 30)
    h = h * _NG_M1
    h = h ^ _ng_shr(h, 27)
    h = h * _NG_M2
    h = h ^ _ng_shr(h, 31)
    h = (h & ~_NG_LOW) ^ _NG_SIGN
    return h, valid


def _ng_find(keys: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if keys.numel() == 0:
        return torch.zeros_like(q), torch.zeros_like(q, dtype=torch.bool)
    idx = torch.searchsorted(keys, q)
    ic = idx.clamp_max(keys.numel() - 1)
    hit = (idx < keys.numel()) & (keys[ic] == q)
    return ic, hit


def ng_lookup_feats(
    tabs: dict[str, torch.Tensor] | None,
    orders: tuple[int, ...],
    input_ids: torch.Tensor,
    doc_ids: torch.Tensor,
    targets: torch.Tensor | None = None,
    eos_token_id: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, list[torch.Tensor]]:
    """Consulta conteos (f, B, S, A, hs) sin gradientes."""
    B, T = input_ids.shape
    K = len(orders)
    dev = input_ids.device
    if tabs is None or K == 0:
        f = torch.zeros((B, T, K), dtype=torch.bool, device=dev)
        b_cnt = torch.ones((B, T, K), dtype=torch.float32, device=dev)
        s_cnt = torch.zeros((B, T, K), dtype=torch.float32, device=dev)
        a_cnt = torch.zeros((B, T, K), dtype=torch.float32, device=dev) if targets is not None else None
        return f, b_cnt, s_cnt, a_cnt, []

    with torch.no_grad():
        fs: list[torch.Tensor] = []
        bs: list[torch.Tensor] = []
        ss: list[torch.Tensor] = []
        as_: list[torch.Tensor] = []
        hs: list[torch.Tensor] = []
        y_valid = (targets >= 0) if targets is not None else None
        y_safe = targets.to(torch.int64).clamp(0, _NG_LOW) if targets is not None else None

        for o in orders:
            h, valid = ng_hash_doc_isolated(input_ids, doc_ids, o, eos_token_id=eos_token_id)
            hs.append(h)
            ck = tabs[f"ng_ck{o}"]
            cb = tabs[f"ng_cb{o}"]
            cs = tabs[f"ng_cs{o}"]
            if ck.numel() == 0:
                hit = torch.zeros((B, T), dtype=torch.bool, device=dev)
                b_val = torch.zeros((B, T), dtype=torch.float32, device=dev)
                s_val = torch.zeros((B, T), dtype=torch.float32, device=dev)
                f_o = hit
            else:
                ic, hit = _ng_find(ck, h)
                hit = hit & valid
                b_val = torch.where(hit, cb[ic], torch.zeros_like(cb[ic])).float()
                s_val = torch.where(hit, cs[ic], torch.zeros_like(cs[ic])).float()
                f_o = hit & (s_val > 0.0)
            b_cl = b_val.clamp_min(1.0)
            s_cl = torch.minimum(s_val, b_cl)
            fs.append(f_o)
            bs.append(b_cl)
            ss.append(s_cl)
            if y_safe is not None and y_valid is not None:
                pk = tabs[f"ng_pk{o}"]
                pa = tabs[f"ng_pa{o}"]
                if pk.numel() == 0:
                    a_val = torch.zeros((B, T), dtype=torch.float32, device=dev)
                else:
                    ip, fp = _ng_find(pk, h | y_safe)
                    a_val = torch.where(f_o & fp & y_valid, pa[ip], torch.zeros_like(pa[ip])).float()
                as_.append(a_val)

        return (
            torch.stack(fs, dim=-1),
            torch.stack(bs, dim=-1),
            torch.stack(ss, dim=-1),
            torch.stack(as_, dim=-1) if as_ else None,
            hs,
        )


def _radix_bucket_id(keys: torch.Tensor) -> torch.Tensor:
    return ((keys >> 60) & 0xF) ^ 0x8


def _count_sorted_bucket(
    keys: torch.Tensor, min_count: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if keys.numel() == 0:
        return torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int32)
    k_sorted, _ = torch.sort(keys.to(dev))
    u, cnt = torch.unique_consecutive(k_sorted, return_counts=True)
    keep = cnt >= int(min_count)
    return u[keep].cpu(), cnt[keep].to(torch.int32).cpu()


def _count_bucketed_keys(
    buckets: list[list[torch.Tensor]], min_count: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    u_parts: list[torch.Tensor] = []
    c_parts: list[torch.Tensor] = []
    for b in range(_N_BUCKETS):
        parts = buckets[b]
        if not parts:
            continue
        merged = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        parts.clear()
        ub, cb = _count_sorted_bucket(merged, min_count=min_count, dev=dev)
        del merged
        if ub.numel() > 0:
            u_parts.append(ub)
            c_parts.append(cb)
    if not u_parts:
        return torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int32)
    return torch.cat(u_parts, dim=0), torch.cat(c_parts, dim=0)


def _split_and_append(
    buckets: list[list[torch.Tensor]], keys: torch.Tensor, keep_on_cpu: bool
) -> None:
    if keys.numel() == 0:
        return
    bid = _radix_bucket_id(keys)
    order = torch.argsort(bid)
    k_ord = keys[order]
    b_ord = bid[order]
    counts = torch.bincount(b_ord, minlength=_N_BUCKETS).tolist()
    off = 0
    for b in range(_N_BUCKETS):
        c = counts[b]
        if c > 0:
            sl = k_ord[off : off + c]
            buckets[b].append(sl.cpu() if keep_on_cpu else sl)
            off += c


def build_joint_ngram_table(
    rows_2d: np.ndarray,
    ranges: list[tuple[int, int]],
    orders: tuple[int, ...] = JOINT_NG_ORDERS_DEFAULT,
    eos_token_id: int = 1,
    min_count: int = 2,
    device: str | torch.device = "cpu",
    block_rows: int = 25_000,
) -> dict[str, torch.Tensor]:
    """Construye tablas exactas aisladas por `<eos>` sobre rangos de filas."""
    dev = torch.device(device)
    total_rows = sum(max(0, b - a) for a, b in ranges)
    keep_on_cpu = total_rows > 100_000
    out: dict[str, torch.Tensor] = {}

    if total_rows == 0:
        for o in orders:
            out[f"ng_ck{o}"] = torch.empty(0, dtype=torch.int64)
            out[f"ng_cb{o}"] = torch.empty(0, dtype=torch.int32)
            out[f"ng_cs{o}"] = torch.empty(0, dtype=torch.int32)
            out[f"ng_pk{o}"] = torch.empty(0, dtype=torch.int64)
            out[f"ng_pa{o}"] = torch.empty(0, dtype=torch.int32)
        return out

    with torch.no_grad():
        for o in orders:
            ctx_buckets: list[list[torch.Tensor]] = [[] for _ in range(_N_BUCKETS)]
            pair_buckets: list[list[torch.Tensor]] = [[] for _ in range(_N_BUCKETS)]
            for a, b in ranges:
                for r0 in range(a, b, block_rows):
                    r1 = min(b, r0 + block_rows)
                    if r1 <= r0:
                        continue
                    chunk = np.asarray(rows_2d[r0:r1], dtype=np.int64)
                    if chunk.shape[1] <= o:
                        continue
                    x = torch.from_numpy(chunk).to(dev)
                    ids = x[:, :-1]
                    y = x[:, 1:]
                    doc_ids = (ids == int(eos_token_id)).cumsum(dim=1)
                    h, valid = ng_hash_doc_isolated(ids, doc_ids, o, eos_token_id=eos_token_id)
                    h_v = h[valid]
                    y_v = y[valid]
                    if h_v.numel() > 0:
                        _split_and_append(ctx_buckets, h_v, keep_on_cpu=keep_on_cpu)
                        _split_and_append(pair_buckets, h_v | (y_v & _NG_LOW), keep_on_cpu=keep_on_cpu)
                    del x, ids, y, doc_ids, h, valid, h_v, y_v

            ck, cb = _count_bucketed_keys(ctx_buckets, min_count=min_count, dev=dev)
            pk, pa = _count_bucketed_keys(pair_buckets, min_count=min_count, dev=dev)
            del ctx_buckets, pair_buckets

            if ck.numel() > 0 and pk.numel() > 0:
                hi = pk & ~_NG_LOW
                uh, inv = torch.unique_consecutive(hi, return_inverse=True)
                us = torch.zeros(uh.numel(), dtype=torch.int64).index_add_(0, inv, pa.long())
                idx = torch.searchsorted(uh, ck).clamp_max(uh.numel() - 1)
                s_val = torch.where((idx < uh.numel()) & (uh[idx] == ck), us[idx], torch.zeros_like(ck))
                keep = s_val > 0
                ck = ck[keep].contiguous()
                cb = cb[keep].contiguous()
                cs = torch.minimum(s_val[keep], cb.long()).to(torch.int32).contiguous()
            else:
                ck = torch.empty(0, dtype=torch.int64)
                cb = torch.empty(0, dtype=torch.int32)
                cs = torch.empty(0, dtype=torch.int32)
                pk = torch.empty(0, dtype=torch.int64)
                pa = torch.empty(0, dtype=torch.int32)

            out[f"ng_ck{o}"] = ck
            out[f"ng_cb{o}"] = cb
            out[f"ng_cs{o}"] = cs
            out[f"ng_pk{o}"] = pk
            out[f"ng_pa{o}"] = pa
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    return out


class JointNgramTableManager:
    """Gestion causal por chunks de tablas exactas (Epoca 1: prefijo; Epoca 2+: leave-one-chunk-out)."""

    def __init__(
        self,
        rows_2d: np.ndarray,
        max_rows: int,
        chunk_rows: int,
        orders: tuple[int, ...] = JOINT_NG_ORDERS_DEFAULT,
        eos_token_id: int = 1,
        min_count: int = 2,
        cache_dir: Path | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        if chunk_rows <= 0:
            raise ValueError(f"chunk_rows debe ser > 0, recibido {chunk_rows}")
        self.rows_2d = rows_2d
        self.effective_rows = min(int(rows_2d.shape[0]), int(max_rows)) if max_rows > 0 else int(rows_2d.shape[0])
        self.chunk_rows = int(chunk_rows)
        self.orders = tuple(int(o) for o in orders)
        self.eos_token_id = int(eos_token_id)
        self.min_count = int(min_count)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        self._active_tag: str | None = None
        self._active_tabs: dict[str, torch.Tensor] | None = None

    def chunk_spec(self, total_rows_served: int) -> tuple[str | None, list[tuple[int, int]]]:
        eff = self.effective_rows
        if total_rows_served < eff:
            k = total_rows_served // self.chunk_rows
            if k == 0:
                return None, []
            hi = min(eff, k * self.chunk_rows)
            return f"S{k}_{hi}", [(0, hi)]
        k = (total_rows_served % eff) // self.chunk_rows
        a = k * self.chunk_rows
        b = min(eff, (k + 1) * self.chunk_rows)
        ranges = [(r0, r1) for r0, r1 in ((0, a), (b, eff)) if r1 > r0]
        return f"L{k}_{a}_{b}_{eff}", ranges

    def _load_or_build_cpu(self, tag: str, ranges: list[tuple[int, int]]) -> dict[str, torch.Tensor]:
        if self.cache_dir is not None:
            ord_str = "-".join(str(o) for o in self.orders)
            p = self.cache_dir / f"{tag}_o{ord_str}_mc{self.min_count}_e{self.eos_token_id}.safetensors"
            if p.is_file() and p.stat().st_size > 0:
                return load_file(str(p), device="cpu")
        tabs = build_joint_ngram_table(
            self.rows_2d,
            ranges,
            orders=self.orders,
            eos_token_id=self.eos_token_id,
            min_count=self.min_count,
            device=self.device,
        )
        if self.cache_dir is not None:
            ord_str = "-".join(str(o) for o in self.orders)
            p = self.cache_dir / f"{tag}_o{ord_str}_mc{self.min_count}_e{self.eos_token_id}.safetensors"
            tmp = p.with_suffix(".safetensors.tmp")
            save_file(tabs, str(tmp))
            os.replace(tmp, p)
        return tabs

    def get_train_table(self, total_rows_served: int) -> tuple[str | None, dict[str, torch.Tensor] | None]:
        tag, ranges = self.chunk_spec(total_rows_served)
        if tag is None:
            self._active_tag = None
            self._active_tabs = None
            return None, None
        if tag == self._active_tag and self._active_tabs is not None:
            return tag, self._active_tabs
        cpu_tabs = self._load_or_build_cpu(tag, ranges)
        self._active_tabs = {k: v.to(self.device).contiguous() for k, v in cpu_tabs.items()}
        self._active_tag = tag
        return tag, self._active_tabs

    def get_prefix_table_cpu(self, distinct_rows: int) -> dict[str, torch.Tensor] | None:
        n = min(self.effective_rows, max(0, int(distinct_rows)))
        if n <= 0:
            return None
        return self._load_or_build_cpu(f"P{n}", [(0, n)])
