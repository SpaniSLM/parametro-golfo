"""Upgraded Exact Multi-Order + Canonical Backoff Corpus N-Gram Memory + UTF-8 DFA for Picaro V5.

Inspired by and crediting `moe128-memoria` (pablosanchezcontento-afk, PR #246, Apache-2.0) and
`bretema` (rubenfb23, PR #154):
- Builds strictly causal, non-overlapping exact n-gram count tables from training rows already seen
  by each checkpoint cut (`ck_010..ck_100`), NEVER touching rows >= 500,000 or held-out eval data.
- Upgrades PR #246 with:
  1. Strict intra-document boundary masking (`doc_pos >= c - 1`, skipping n-grams crossing `<eos>`).
  2. Exact raw orders (default 3..8) + canonical (lowercased/accent-folded) backoff orders (default 3..6).
  3. Per-context unanimity feature `max_A / B` (concentration of the top continuation) + neural
     top1-top2 margin (`lmax - l2nd`), letting the gate distinguish unambiguous completions from
     high-entropy contexts.
  4. Metric-aligned row weighting (40/20/20/20 + byte-rate + wiki boost) and L2-regularized gate fit
     on held-out seen training rows (strictly disjoint from table rows).
  5. Optional deterministic 12-state RFC 3629 UTF-8 DFA mask applied post-mixture.

Usage:
  # 1) Build tables for a cut's seen training rows (excluding calibration slice):
  python ngram_memory_v5.py build --cache-dir /tmp/pg_cache --rows 0:498800 \
      --raw-orders 3,4,5,6,7,8 --canon-orders 3,4,5,6 --out /tmp/ngrams/T_full
  # 2) Attach + calibrate gate on disjoint held-out seen rows (e.g., 498800:500000):
  python ngram_memory_v5.py attach --ck PATH/ck_100 --tables /tmp/ngrams/T_full \
      --cache-dir /tmp/pg_cache --cal-start 498800 --cal-rows 1200 --out PATH_MEM/ck_100
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

SCRIPT_DIR = Path(__file__).resolve().parent
FRONTIER_DIR = SCRIPT_DIR.parent / "frontier"
for p in (SCRIPT_DIR, FRONTIER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

P_U64 = np.uint64(0x9E3779B97F4A7C15)
M1_U64 = np.uint64(0xBF58476D1CE4E5B9)
M2_U64 = np.uint64(0x94D049BB133111EB)
LOW_U64 = np.uint64((1 << 14) - 1)
SIGN_U64 = np.uint64(1 << 63)

SEQ_LEN = 1000
EOS_ID = 1
LANG_Q = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
LANG_P = {"es": 0.70, "ca": 0.10, "gl": 0.10, "eu": 0.10}
LANG_R = {"es": 4.347, "ca": 3.452, "gl": 4.014, "eu": 3.567}


def _splitmix64_np(h: np.ndarray) -> np.ndarray:
    h = h ^ (h >> np.uint64(30))
    h = h * M1_U64
    h = h ^ (h >> np.uint64(27))
    h = h * M2_U64
    return h ^ (h >> np.uint64(31))


def hash_ctx_np(x: np.ndarray, c: int, salt: int = 0) -> np.ndarray:
    """x [N, L] uint64 -> [N, L-c] uint64 context hash with low 14 bits cleared."""
    L = x.shape[1]
    h = np.full((x.shape[0], L - c), np.uint64(c + salt), dtype=np.uint64)
    for k in range(c):
        h = h * P_U64 + x[:, k : L - c + k] + np.uint64(1)
    return _splitmix64_np(h) & ~LOW_U64


def _uniq_minc(keys: np.ndarray, minc: int) -> tuple[np.ndarray, np.ndarray]:
    if keys.size == 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint32)
    keys.sort()
    b = np.flatnonzero(np.diff(keys)) + 1
    st = np.concatenate([[0], b])
    cnt = np.diff(np.concatenate([st, [keys.size]]))
    k = keys[st]
    ok = cnt >= minc
    return k[ok], cnt[ok].astype(np.uint32)


def _summarize_next(ck: np.ndarray, cn: np.ndarray, pk: np.ndarray, pn: np.ndarray):
    """For each context key, compute S = sum(A_saved) and M = max(A_saved); filter to S > 0."""
    if pk.size == 0 or ck.size == 0:
        e64 = np.empty(0, dtype=np.uint64)
        e32 = np.empty(0, dtype=np.uint32)
        return e64, e32, e32, e32
    hi = pk & ~LOW_U64
    st = np.concatenate([[0], np.flatnonzero(np.diff(hi)) + 1])
    uh = hi[st]
    us = np.add.reduceat(pn.astype(np.int64), st)
    um = np.maximum.reduceat(pn.astype(np.int64), st)
    idx = np.searchsorted(uh, ck).clip(max=uh.size - 1)
    hit = uh[idx] == ck
    S = np.where(hit, us[idx], 0)
    M = np.where(hit, um[idx], 0)
    keep = S > 0
    cn_k = cn[keep]
    S_k = np.minimum(S[keep], cn_k).astype(np.uint32)
    M_k = np.minimum(M[keep], S_k).astype(np.uint32)
    return ck[keep], cn_k, S_k, M_k


def build_tables_cmd(args: argparse.Namespace) -> None:
    from modeling_picaro_v5 import build_tokenizer_tables

    t0 = time.monotonic()
    tok_json = json.loads((args.cache_dir / "tokenizer.json").read_text(encoding="utf-8"))
    canon_lut = build_tokenizer_tables(tok_json["model"]["vocab"])["canon_table"].numpy().astype(np.uint64)

    meta = json.loads((args.cache_dir / "shard_0.json").read_text(encoding="utf-8"))
    n_rows = int(meta["num_rows"])
    tok_mm = np.memmap(args.cache_dir / "shard_0_tokens.uint16", dtype=np.uint16, mode="r", shape=(n_rows, SEQ_LEN + 1))

    ranges = [tuple(int(v) for v in r.split(":")) for r in args.rows.split(",") if r.strip()]
    assert all(0 <= a < b <= 500_000 for a, b in ranges), f"Invalid ranges {ranges}"
    raw_orders = [int(x) for x in args.raw_orders.split(",") if x.strip()]
    canon_orders = [int(x) for x in args.canon_orders.split(",") if x.strip()]

    args.out.mkdir(parents=True, exist_ok=True)
    info = {
        "ranges": ranges,
        "raw_orders": raw_orders,
        "canon_orders": canon_orders,
        "minc": args.minc,
        "entries": {},
    }

    specs = [(f"r{c}", c, False, 0) for c in raw_orders] + [(f"c{c}", c, True, 1000) for c in canon_orders]
    for tag, c, is_canon, salt in specs:
        ctx_chunks = []
        par_chunks = []
        for a, b in ranges:
            for r0 in range(a, b, 25_000):
                r1 = min(b, r0 + 25_000)
                raw = np.asarray(tok_mm[r0:r1], dtype=np.uint64)
                # Strict intra-document mask: neither context tokens [0..c-1] nor target token [c] may cross EOS!
                not_eos = raw != np.uint64(EOS_ID)
                # Context valid at pos j (predicting raw[:, j]) iff all raw[:, j-c .. j-1] != EOS and raw[:, j] != EOS
                L = raw.shape[1]
                valid = not_eos[:, c:].copy()
                for k in range(c):
                    valid &= not_eos[:, k : L - c + k]
                src = canon_lut[raw] if is_canon else raw
                h = hash_ctx_np(src, c, salt=salt)
                h_valid = h[valid]
                t_valid = raw[:, c:][valid]
                ctx_chunks.append(h_valid)
                par_chunks.append(h_valid | t_valid)
        ctx_all = np.concatenate(ctx_chunks) if ctx_chunks else np.empty(0, dtype=np.uint64)
        ck, cn = _uniq_minc(ctx_all, args.minc)
        del ctx_chunks, ctx_all
        par_all = np.concatenate(par_chunks) if par_chunks else np.empty(0, dtype=np.uint64)
        pk, pn = _uniq_minc(par_all, args.minc)
        del par_chunks, par_all
        fk, fn, fs, fm = _summarize_next(ck, cn, pk, pn)
        # Convert uint64 -> signed int64 with sign-bit flip so torch.searchsorted order matches uint64 order!
        fk_i64 = (fk ^ SIGN_U64).view(np.int64)
        pk_i64 = (pk ^ SIGN_U64).view(np.int64)
        np.save(args.out / f"ck_{tag}.npy", fk_i64)
        np.save(args.out / f"cb_{tag}.npy", fn.astype(np.int32))
        np.save(args.out / f"cs_{tag}.npy", fs.astype(np.int32))
        np.save(args.out / f"cm_{tag}.npy", fm.astype(np.int32))
        np.save(args.out / f"pk_{tag}.npy", pk_i64)
        np.save(args.out / f"pa_{tag}.npy", pn.astype(np.int32))
        info["entries"][tag] = {"ctx": int(fk.size), "par": int(pk.size)}
        print(f"[{tag}] ctx={fk.size:,} par={pk.size:,} ({time.monotonic() - t0:.1f}s)", flush=True)

    (args.out / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


ADDON_CODE = r'''

# =====================================================================================================
# Picaro V5 Corpus N-Gram Memory + Hidden-State Gate + 12-State RFC 3629 UTF-8 DFA
# Crediting `moe128-memoria` (pablosanchezcontento-afk, PR #246) and `bretema` (rubenfb23, PR #154).
# =====================================================================================================
_NG_P = 0x9E3779B97F4A7C15 - (1 << 64)
_NG_M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_NG_M2 = 0x94D049BB133111EB - (1 << 64)
_NG_LOW = (1 << 14) - 1
_NG_SIGN = -(1 << 63)


def _ng_shr(x: torch.Tensor, k: int) -> torch.Tensor:
    return (x >> k) & ((1 << (64 - k)) - 1)


def _ng_hash_torch(ids: torch.Tensor, c: int, salt: int = 0) -> torch.Tensor:
    x = ids.long() + 1
    t = x.size(1)
    xp = F.pad(x, (c - 1, 0))
    h = torch.full_like(x, c + salt)
    for k in range(c):
        h = h * _NG_P + xp[:, k : k + t]
    h = h ^ _ng_shr(h, 30)
    h = h * _NG_M1
    h = h ^ _ng_shr(h, 27)
    h = h * _NG_M2
    h = h ^ _ng_shr(h, 31)
    return (h & ~_NG_LOW) ^ _NG_SIGN


def _ng_find_sorted(keys: torch.Tensor, q: torch.Tensor):
    if keys.numel() == 0:
        z = torch.zeros_like(q, dtype=torch.long)
        return z, torch.zeros_like(q, dtype=torch.bool)
    i = torch.searchsorted(keys, q)
    ic = i.clamp_max(keys.numel() - 1)
    return ic, (i < keys.numel()) & (keys[ic] == q)


def _doc_pos_len(ids: torch.Tensor, eos_id: int = 1) -> torch.Tensor:
    """Strictly causal count of consecutive non-EOS tokens ending at each position t (0 if ids[t]==eos)."""
    b, t = ids.shape
    is_eos = ids == eos_id
    pos = torch.arange(t, device=ids.device, dtype=torch.long).view(1, t).expand(b, t)
    last_eos = torch.where(is_eos, pos, torch.full_like(pos, -1)).cummax(dim=1).values
    return pos - last_eos


class PicaroV5MemConfig(PicaroV5Config):
    model_type = "picaro_v5_mem"

    def __init__(
        self,
        ng_tags: list[str] | None = None,
        ng_sizes: dict | None = None,
        ng_gate_hidden: int = 64,
        ng_use_state: bool = True,
        ng_bayes_odds: list[float] | None = None,
        ng_bayes_prior: list[float] | None = None,
        use_utf8_dfa: bool = True,
        dfa_num_states: int = 12,
        dfa_unknown_idx: int = 10,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.ng_tags = list(ng_tags or [])
        self.ng_sizes = dict(ng_sizes or {})
        self.ng_gate_hidden = int(ng_gate_hidden)
        self.ng_use_state = bool(ng_use_state)
        self.ng_bayes_odds = list(ng_bayes_odds) if ng_bayes_odds is not None else [0.0, 0.35, 0.70, 1.0, 1.6, 2.5]
        self.ng_bayes_prior = list(ng_bayes_prior) if ng_bayes_prior is not None else [0.10, 0.10, 0.10, 0.50, 0.10, 0.10]
        self.use_utf8_dfa = bool(use_utf8_dfa)
        self.dfa_num_states = int(dfa_num_states)
        self.dfa_unknown_idx = int(dfa_unknown_idx)


class PicaroV5MemForCausalLM(PicaroV5ForCausalLM):
    config_class = PicaroV5MemConfig

    def __init__(self, config: PicaroV5MemConfig):
        super().__init__(config)
        c = config
        self.ng_tags = list(c.ng_tags)
        for tag in self.ng_tags:
            n_ctx, n_par = c.ng_sizes[tag]
            self.register_buffer(f"ng_ck_{tag}", torch.zeros(n_ctx, dtype=torch.int64))
            self.register_buffer(f"ng_cb_{tag}", torch.zeros(n_ctx, dtype=torch.int32))
            self.register_buffer(f"ng_cs_{tag}", torch.zeros(n_ctx, dtype=torch.int32))
            self.register_buffer(f"ng_cm_{tag}", torch.zeros(n_ctx, dtype=torch.int32))
            self.register_buffer(f"ng_pk_{tag}", torch.zeros(n_par, dtype=torch.int64))
            self.register_buffer(f"ng_pa_{tag}", torch.zeros(n_par, dtype=torch.int32))
        if self.ng_tags:
            # Features: ent, lmax, margin, log1p(doc_pos) + 4 per tag (found, log1p(B), S/B, M/B)
            nf = 4 + 4 * len(self.ng_tags)
            self.ng_g1 = nn.Linear(nf, c.ng_gate_hidden)
            self.ng_g2 = nn.Linear(c.ng_gate_hidden, 1 + len(self.ng_tags))
            if c.ng_use_state:
                self.ng_gh = nn.Linear(c.hidden_size + 11, 1 + len(self.ng_tags), bias=False)
                nn.init.zeros_(self.ng_gh.weight)
            else:
                self.ng_gh = None
        if c.use_utf8_dfa:
            self.register_buffer("dfa_next", torch.zeros((c.dfa_num_states, c.vocab_size), dtype=torch.int16))
            self.register_buffer("dfa_allowed", torch.ones((c.dfa_num_states, c.vocab_size), dtype=torch.bool))

    def _base_dist_full(self, input_ids: torch.Tensor):
        out_pkg = self.distributions(input_ids, aux=False, use_grouped_mm=False)
        x_final, w_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg
        t = input_ids.size(1)
        l1, _, l2, _ = self._compute_gen_logprobs_chunk(x_final, w_lm, mos_h, w_mos, mos_pi)
        p_gen_vocab = mos_pi[..., 0:1] * l1.softmax(dim=-1) + mos_pi[..., 1:2] * l2.softmax(dim=-1)
        w_gen = mix_probs[..., 0:1]
        cpy_total = None
        for hi in range(3):
            w_h = mix_probs[..., 1 + hi : 2 + hi]
            w_gen = w_gen + w_h * ptr_null[:, hi].unsqueeze(-1)
            term = w_h * ptr_w[:, hi]
            cpy_total = term if cpy_total is None else (cpy_total + term)
        w_ind = mix_probs[..., 4:5]
        w_gen = w_gen + w_ind * ptr_null[:, 3].unsqueeze(-1)
        cont_w_total = w_ind * ptr_w[:, 3]
        for idx_k, wk in enumerate(suf_w_list):
            cont_w_total = cont_w_total + mix_probs[..., 5 + idx_k : 6 + idx_k] * wk
        probs = w_gen * p_gen_vocab
        probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), cpy_total)
        probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), cont_w_total)
        logprobs = probs.clamp_min(1e-30).log()
        logprobs = logprobs - logprobs.logsumexp(dim=-1, keepdim=True)
        return logprobs, x_final, mix_probs

    def _ng_lookup_contexts(self, ids: torch.Tensor):
        dlen = _doc_pos_len(ids, eos_id=self.config.eos_token_id)
        cid = self.canon_table[ids]
        res = []
        for tag in self.ng_tags:
            is_canon = tag.startswith("c")
            o = int(tag[1:])
            salt = 1000 if is_canon else 0
            src = cid if is_canon else ids
            h = _ng_hash_torch(src, o, salt=salt)
            ic, f = _ng_find_sorted(getattr(self, f"ng_ck_{tag}"), h)
            f = f & (dlen >= o)
            B = torch.where(f, getattr(self, f"ng_cb_{tag}")[ic], 0).float()
            S = torch.where(f, getattr(self, f"ng_cs_{tag}")[ic], 0).float()
            M = torch.where(f, getattr(self, f"ng_cm_{tag}")[ic], 0).float()
            f = f & (S > 0)
            res.append((tag, h, f, B.clamp_min(1.0), torch.minimum(S, B), torch.minimum(M, B)))
        return res, dlen

    def _ng_gate_weights(self, ctxs, dlen, ent, lmax, margin, hs=None):
        lpos = torch.log1p(dlen.float())
        fs, masks = [ent, lmax, margin, lpos], []
        for _tag, _h, f, B, S, M in ctxs:
            ff = f.float()
            fs += [ff, ff * torch.log1p(B), ff * (S / B), ff * (M / B)]
            masks.append(f)
        x = torch.stack(fs, dim=-1)
        lg = self.ng_g2(F.gelu(self.ng_g1(x.to(self.ng_g1.weight.dtype)))).float()
        if hs is not None and self.ng_gh is not None:
            lg = lg + self.ng_gh(hs.to(self.ng_gh.weight.dtype)).float()
        mk = torch.stack([torch.ones_like(masks[0])] + masks, dim=-1)
        return lg.masked_fill(~mk, float("-inf")).softmax(dim=-1)

    def _apply_utf8_dfa_mask(self, lp: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        b, t = ids.shape
        dev = ids.device
        x = ids.long()
        nxt = self.dfa_next.long()
        u0 = int(self.config.dfa_unknown_idx)
        su0 = torch.full((b, t), u0, dtype=torch.long, device=dev)
        if t >= 3:
            xm2 = torch.cat([torch.zeros((b, 2), dtype=torch.long, device=dev), x[:, :-2]], dim=1)
            xm1 = torch.cat([torch.zeros((b, 1), dtype=torch.long, device=dev), x[:, :-1]], dim=1)
            s2 = nxt[nxt[su0, xm2], xm1]
            s2[:, 0] = u0
            s2[:, 1] = nxt[u0, x[:, 0]]
            st = nxt[s2, x]
        elif t == 2:
            st0 = nxt[u0, x[:, 0]]
            st = torch.stack([st0, nxt[st0, x[:, 1]]], dim=1)
        else:
            st = nxt[u0, x]
        return lp.float().masked_fill(~self.dfa_allowed[st], -1e9).log_softmax(dim=-1)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        if self.ng_tags:
            lp, x_final, mix_probs = self._base_dist_full(input_ids)
            hs = torch.cat([rms_norm(x_final.float()), mix_probs.float()], dim=-1) if self.ng_gh is not None else None
            lp = lp.float()
            p = lp.exp()
            ent = -(p * lp).sum(dim=-1)
            top2 = lp.topk(2, dim=-1).values
            lmax = top2[..., 0]
            margin = top2[..., 0] - top2[..., 1]
            ctxs, dlen = self._ng_lookup_contexts(input_ids)
            w = self._ng_gate_weights(ctxs, dlen, ent, lmax, margin, hs)
            w0 = w[..., 0]
            wm = (1.0 - w0).clamp_min(0.0)
            b, t, V = p.shape

            # Optional online intra-document causal Bayesian posterior over memory confidence odds
            # (algebraic identity: sum_s pi_s * [(1-w_s)*p_net + w_s*p_mem] = (1-w_bar)*p_net + w_bar*p_mem)
            scale_mult = torch.ones_like(wm)
            if self.config.ng_bayes_odds and t > 1:
                odds = torch.tensor(self.config.ng_bayes_odds, device=input_ids.device, dtype=torch.float32)
                log_pr = torch.tensor(self.config.ng_bayes_prior, device=input_ids.device, dtype=torch.float32).clamp_min(1e-9).log()
                next_ids = input_ids[:, 1:]  # observed at step t+1, ONLY used to update posterior for >= t+1!
                p_net_nxt = p[:, :-1].gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
                w0_p = w0[:, :-1]
                wm_p = wm[:, :-1]
                miss_u = torch.zeros_like(wm_p)
                q_nxt_u = torch.zeros_like(wm_p)
                wm_safe = wm_p.clamp_min(1e-12)
                for i, (tag, h, f, B, S, _M) in enumerate(ctxs):
                    u_i = w[:, :-1, 1 + i] / wm_safe
                    miss_u = miss_u + u_i * (1.0 - S[:, :-1] / B[:, :-1])
                    pk, pa = getattr(self, f"ng_pk_{tag}"), getattr(self, f"ng_pa_{tag}")
                    if pk.numel() > 0:
                        qp = h[:, :-1] | next_ids.long()
                        ip = torch.searchsorted(pk, qp).clamp_max(pk.numel() - 1)
                        fp = f[:, :-1] & (torch.searchsorted(pk, qp) < pk.numel()) & (pk[ip] == qp)
                        a_nxt = torch.where(fp, pa[ip], 0).float()
                        q_nxt_u = q_nxt_u + u_i * (a_nxt / B[:, :-1])
                p_mem_nxt = p_net_nxt * miss_u + q_nxt_u
                # Update only on strictly intra-document transitions where memory is active
                same_doc_nxt = (input_ids[:, :-1] != self.config.eos_token_id) & (next_ids != self.config.eos_token_id) & (wm_p > 1e-8)
                wm_s_p = (odds[None, None, :] * wm_p[..., None]) / (w0_p[..., None] + odds[None, None, :] * wm_p[..., None]).clamp_min(1e-12)
                q_s_nxt = (1.0 - wm_s_p) * p_net_nxt[..., None] + wm_s_p * p_mem_nxt[..., None]
                step_ll = torch.where(same_doc_nxt[..., None], q_s_nxt.clamp_min(1e-30).log(), torch.zeros_like(q_s_nxt))
                # Strict intra-document prefix sum shifted right by 1 (position t sees ONLY transitions < t in same doc)
                is_start = torch.zeros((b, t), dtype=torch.bool, device=input_ids.device)
                is_start[:, 0] = True
                is_start[:, 1:] = input_ids[:, :-1] == self.config.eos_token_id
                pos_g = torch.arange(t, device=input_ids.device).view(1, t).expand(b, t)
                seg_st = torch.where(is_start, pos_g, torch.zeros_like(pos_g)).cummax(dim=1).values
                cs = F.pad(step_ll, (0, 0, 1, 0)).cumsum(dim=1)
                base_cs = cs.gather(1, seg_st.unsqueeze(-1).expand(b, t, odds.numel()))
                log_post = log_pr[None, None, :] + (cs - base_cs)
                pi = log_post.softmax(dim=-1)
                wm_s_all = (odds[None, None, :] * wm[..., None]) / (w0[..., None] + odds[None, None, :] * wm[..., None]).clamp_min(1e-12)
                wm_bar = (pi * wm_s_all).sum(dim=-1)
                scale_mult = torch.where(wm > 1e-8, wm_bar / wm.clamp_min(1e-12), torch.ones_like(wm))

            w_mem_eff = w[..., 1:] * scale_mult.unsqueeze(-1)
            w0_eff = (1.0 - w_mem_eff.sum(dim=-1)).clamp_min(0.0)
            coef = w0_eff
            for i, (_tag, _h, _f, B, S, _M) in enumerate(ctxs):
                coef = coef + w_mem_eff[..., i] * (1.0 - S / B)
            out = p * coef.unsqueeze(-1)
            flat = out.view(b * t, V)
            for i, (tag, h, f, B, _S, _M) in enumerate(ctxs):
                pk, pa = getattr(self, f"ng_pk_{tag}"), getattr(self, f"ng_pa_{tag}")
                if pk.numel() == 0:
                    continue
                lo = torch.searchsorted(pk, h)
                hi = torch.searchsorted(pk, h | _NG_LOW, right=True)
                n = torch.where(f, hi - lo, 0).flatten()
                tot = int(n.sum())
                if tot == 0:
                    continue
                rows = torch.repeat_interleave(torch.arange(b * t, device=input_ids.device), n)
                start = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
                idx = lo.flatten()[rows] + (torch.arange(tot, device=input_ids.device) - start)
                tok = pk[idx] & _NG_LOW
                val = pa[idx].float() * (w_mem_eff[..., i] / B).flatten()[rows]
                flat.index_put_((rows, tok), val, accumulate=True)
            lp = out.clamp_min(1e-30).log()
            lp = lp - lp.logsumexp(dim=-1, keepdim=True)
        else:
            lp = super().forward(input_ids).logits.float()

        if self.config.use_utf8_dfa:
            lp = self._apply_utf8_dfa_mask(lp, input_ids)

        loss = None
        if labels is not None:
            loss = F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp)


PicaroV5MemConfig.register_for_auto_class()
PicaroV5MemForCausalLM.register_for_auto_class("AutoModelForCausalLM")
'''


def _compute_cal_weights(lids: np.ndarray, is_w: np.ndarray, wiki_boost: float = 4.5) -> np.ndarray:
    idx_to_lang = ("es", "ca", "gl", "eu")
    lw = np.array(
        [((LANG_Q[l] / LANG_P[l]) ** 0.90) * ((LANG_R["es"] / LANG_R[l]) ** 0.78) for l in idx_to_lang],
        dtype=np.float32,
    )
    rw = lw[lids].copy()
    rw *= np.where(is_w.astype(bool), np.float32(wiki_boost), np.float32(1.0))
    rw /= max(1e-8, float(rw.mean()))
    return rw


def attach_cmd(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM
    from utf8_dfa import build_utf8_dfa_tables

    t0 = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    info = json.loads((args.tables / "info.json").read_text(encoding="utf-8"))
    tags = list(info["entries"].keys())
    ng_sizes = {t: [int(info["entries"][t]["ctx"]), int(info["entries"][t]["par"])] for t in tags}

    # Load base checkpoint in FP32 to collect neural predictions & hidden states on disjoint seen rows
    base_model = AutoModelForCausalLM.from_pretrained(
        str(args.ck), trust_remote_code=True, dtype=torch.float32
    ).to(device).eval()

    meta = json.loads((args.cache_dir / "shard_0.json").read_text(encoding="utf-8"))
    n_rows = int(meta["num_rows"])
    tok_mm = np.memmap(args.cache_dir / "shard_0_tokens.uint16", dtype=np.uint16, mode="r", shape=(n_rows, SEQ_LEN + 1))
    l_mm = np.memmap(args.cache_dir / "shard_0_lang.int8", dtype=np.int8, mode="r", shape=(n_rows,))
    w_mm = np.memmap(args.cache_dir / "shard_0_wiki.uint8", dtype=np.uint8, mode="r", shape=(n_rows,))

    r0, r1 = args.cal_start, args.cal_start + args.cal_rows
    assert 0 <= r0 < r1 <= 500_000, f"Calibration slice [{r0}, {r1}) exceeds 500k cap!"
    for ta, tb in info["ranges"]:
        assert r1 <= ta or r0 >= tb, f"Calibration slice [{r0}, {r1}) overlaps table range [{ta}, {tb})!"

    x_np = np.asarray(tok_mm[r0:r1], dtype=np.int64)
    lids_cal = np.asarray(l_mm[r0:r1], dtype=np.int8)
    isw_cal = np.asarray(w_mm[r0:r1], dtype=np.uint8)
    row_w = torch.from_numpy(_compute_cal_weights(lids_cal, isw_cal, wiki_boost=args.wiki_boost)).float()

    ids_all = torch.from_numpy(x_np[:, :-1])
    y_all = torch.from_numpy(x_np[:, 1:])

    lp_y_list, ent_list, lmax_list, marg_list, hs_list = [], [], [], [], []
    with torch.no_grad():
        for pos in range(0, args.cal_rows, args.batch_size):
            end = min(args.cal_rows, pos + args.batch_size)
            bi = ids_all[pos:end].to(device)
            by = y_all[pos:end].to(device)
            out_pkg = base_model.distributions(bi, aux=False, use_grouped_mm=False)
            x_final, w_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg
            t = bi.size(1)
            l1, _, l2, _ = base_model._compute_gen_logprobs_chunk(x_final, w_lm, mos_h, w_mos, mos_pi)
            p_gen = mos_pi[..., 0:1] * l1.softmax(dim=-1) + mos_pi[..., 1:2] * l2.softmax(dim=-1)
            w_gen = mix_probs[..., 0:1]
            cpy_tot = None
            for hi in range(3):
                wh = mix_probs[..., 1 + hi : 2 + hi]
                w_gen = w_gen + wh * ptr_null[:, hi].unsqueeze(-1)
                term = wh * ptr_w[:, hi]
                cpy_tot = term if cpy_tot is None else (cpy_tot + term)
            w_ind = mix_probs[..., 4:5]
            w_gen = w_gen + w_ind * ptr_null[:, 3].unsqueeze(-1)
            cont_tot = w_ind * ptr_w[:, 3]
            for idx_k, wk in enumerate(suf_w_list):
                cont_tot = cont_tot + mix_probs[..., 5 + idx_k : 6 + idx_k] * wk
            probs = w_gen * p_gen
            probs.scatter_add_(-1, bi.unsqueeze(1).expand(-1, t, -1), cpy_tot)
            probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), cont_tot)
            lp = probs.clamp_min(1e-30).log()
            lp = lp - lp.logsumexp(dim=-1, keepdim=True)
            p = lp.exp()
            top2 = lp.topk(2, dim=-1).values
            lp_y_list.append(lp.gather(-1, by.unsqueeze(-1)).squeeze(-1).cpu())
            ent_list.append((-(p * lp).sum(dim=-1)).cpu())
            lmax_list.append(top2[..., 0].cpu())
            marg_list.append((top2[..., 0] - top2[..., 1]).cpu())
            hs_norm = F.rms_norm(x_final.float(), (x_final.size(-1),), eps=1e-6)
            hs_list.append(torch.cat([hs_norm, mix_probs.float()], dim=-1).half().cpu())

    canon_table = base_model.canon_table.cpu()
    del base_model
    torch.cuda.empty_cache()

    lp_y = torch.cat(lp_y_list, dim=0)     # [N, T]
    ent = torch.cat(ent_list, dim=0)
    lmax = torch.cat(lmax_list, dim=0)
    marg = torch.cat(marg_list, dim=0)
    hs_all = torch.cat(hs_list, dim=0)     # [N, T, D+11] fp16
    pnet_y = lp_y.exp()
    print(f"Collected neural cal stats on {args.cal_rows} rows ({time.monotonic() - t0:.1f}s), base NLL={-lp_y.mean().item():.5f}", flush=True)

    # Load tables & compute exact target probabilities q_c(y) on calibration slice (CPU)
    dlen = torch.zeros_like(ids_all)
    is_eos = ids_all == EOS_ID
    pos_grid = torch.arange(SEQ_LEN, dtype=torch.long).view(1, SEQ_LEN).expand_as(ids_all)
    last_eos = torch.where(is_eos, pos_grid, torch.full_like(pos_grid, -1)).cummax(dim=1).values
    dlen = pos_grid - last_eos
    cid_all = canon_table[ids_all]

    bufs: dict[str, torch.Tensor] = {}
    q_list, miss_list, feat_list, mask_list = [], [], [ent, lmax, marg, torch.log1p(dlen.float())], []

    _p = 0x9E3779B97F4A7C15 - (1 << 64)
    _m1 = 0xBF58476D1CE4E5B9 - (1 << 64)
    _m2 = 0x94D049BB133111EB - (1 << 64)
    _low = (1 << 14) - 1
    _sign = -(1 << 63)

    def _shr(x, k):
        return (x >> k) & ((1 << (64 - k)) - 1)

    def _h_t(ids_t, c, salt):
        xx = ids_t.long() + 1
        tt = xx.size(1)
        xp = F.pad(xx, (c - 1, 0))
        hh = torch.full_like(xx, c + salt)
        for k in range(c):
            hh = hh * _p + xp[:, k : k + tt]
        hh = hh ^ _shr(hh, 30)
        hh = hh * _m1
        hh = hh ^ _shr(hh, 27)
        hh = hh * _m2
        hh = hh ^ _shr(hh, 31)
        return (hh & ~_low) ^ _sign

    for tag in tags:
        ck = torch.from_numpy(np.load(args.tables / f"ck_{tag}.npy"))
        cb = torch.from_numpy(np.load(args.tables / f"cb_{tag}.npy"))
        cs = torch.from_numpy(np.load(args.tables / f"cs_{tag}.npy"))
        cm = torch.from_numpy(np.load(args.tables / f"cm_{tag}.npy"))
        pk = torch.from_numpy(np.load(args.tables / f"pk_{tag}.npy"))
        pa = torch.from_numpy(np.load(args.tables / f"pa_{tag}.npy"))
        bufs[f"ng_ck_{tag}"] = ck
        bufs[f"ng_cb_{tag}"] = cb
        bufs[f"ng_cs_{tag}"] = cs
        bufs[f"ng_cm_{tag}"] = cm
        bufs[f"ng_pk_{tag}"] = pk
        bufs[f"ng_pa_{tag}"] = pa

        is_canon = tag.startswith("c")
        o = int(tag[1:])
        salt = 1000 if is_canon else 0
        h = _h_t(cid_all if is_canon else ids_all, o, salt)
        ic = torch.searchsorted(ck, h).clamp_max(max(0, ck.numel() - 1))
        f = (ck.numel() > 0) & (torch.searchsorted(ck, h) < ck.numel()) & (ck[ic] == h) & (dlen >= o)
        B = torch.where(f, cb[ic], 0).float()
        S = torch.where(f, cs[ic], 0).float()
        M = torch.where(f, cm[ic], 0).float()
        f = f & (S > 0)
        Bc = B.clamp_min(1.0)
        Sc = torch.minimum(S, Bc)
        Mc = torch.minimum(M, Bc)

        q_pair = h | y_all.long()
        ip = torch.searchsorted(pk, q_pair).clamp_max(max(0, pk.numel() - 1))
        fp = (pk.numel() > 0) & f & (torch.searchsorted(pk, q_pair) < pk.numel()) & (pk[ip] == q_pair)
        A_y = torch.where(fp, pa[ip], 0).float()

        q_list.append(A_y / Bc)
        miss_list.append(1.0 - Sc / Bc)
        ff = f.float()
        feat_list.extend([ff, ff * torch.log1p(Bc), ff * (Sc / Bc), ff * (Mc / Bc)])
        mask_list.append(f)

    X_feat = torch.stack(feat_list, dim=-1).to(device)               # [N, T, nf]
    M_mask = torch.stack([torch.ones_like(mask_list[0])] + mask_list, dim=-1).to(device)
    Q_mat = torch.stack(q_list, dim=-1).to(device)                   # [N, T, K]
    Miss_mat = torch.stack(miss_list, dim=-1).to(device)             # [N, T, K]
    Pnet = pnet_y.to(device)
    RW = row_w.to(device)[:, None]                                   # [N, 1]
    HS = hs_all.float().to(device)                                   # [N, T, D+11]

    nf = X_feat.size(-1)
    n_out = 1 + len(tags)
    g1 = nn.Linear(nf, args.gate_hidden).to(device)
    g2 = nn.Linear(args.gate_hidden, n_out).to(device)
    gh = nn.Linear(HS.size(-1), n_out, bias=False).to(device)
    with torch.no_grad():
        g2.weight.zero_()
        g2.bias.fill_(-2.5)
        g2.bias[0] = 2.5
        gh.weight.zero_()

    # Internal 75/25 holdout validation first (strictly inside seen training rows) to verify zero overfit!
    cut = int(args.cal_rows * 0.75)
    init_sd = {k: v.detach().clone() for k, v in [("g1w", g1.weight), ("g1b", g1.bias), ("g2w", g2.weight), ("g2b", g2.bias), ("ghw", gh.weight)]}

    def _fit_and_eval(sl_fit: slice, sl_val: slice | None):
        with torch.no_grad():
            g1.weight.copy_(init_sd["g1w"]); g1.bias.copy_(init_sd["g1b"])
            g2.weight.copy_(init_sd["g2w"]); g2.bias.copy_(init_sd["g2b"])
            gh.weight.copy_(init_sd["ghw"])
        opt = torch.optim.AdamW(
            [
                {"params": list(g1.parameters()) + list(g2.parameters()), "lr": 3e-3, "weight_decay": 1e-4},
                {"params": [gh.weight], "lr": 1.5e-3, "weight_decay": 2e-2},
            ]
        )
        best_val = 1e9
        best_it = args.iters
        for it in range(1, args.iters + 1):
            opt.zero_grad()
            lg = g2(F.gelu(g1(X_feat[sl_fit]))) + gh(HS[sl_fit])
            w = lg.masked_fill(~M_mask[sl_fit], float("-inf")).softmax(dim=-1)
            p_mix = Pnet[sl_fit] * (w[..., 0] + (w[..., 1:] * Miss_mat[sl_fit]).sum(dim=-1)) + (w[..., 1:] * Q_mat[sl_fit]).sum(dim=-1)
            loss = (-p_mix.clamp_min(1e-30).log() * RW[sl_fit]).mean()
            loss.backward()
            opt.step()
            if sl_val is not None and (it % 25 == 0 or it == args.iters):
                with torch.no_grad():
                    lg_v = g2(F.gelu(g1(X_feat[sl_val]))) + gh(HS[sl_val])
                    w_v = lg_v.masked_fill(~M_mask[sl_val], float("-inf")).softmax(dim=-1)
                    p_v = Pnet[sl_val] * (w_v[..., 0] + (w_v[..., 1:] * Miss_mat[sl_val]).sum(dim=-1)) + (w_v[..., 1:] * Q_mat[sl_val]).sum(dim=-1)
                    vn = float((-p_v.clamp_min(1e-30).log() * RW[sl_val]).mean().item())
                    if vn < best_val:
                        best_val = vn
                        best_it = it
        if sl_val is not None:
            base_v = float((-Pnet[sl_val].clamp_min(1e-30).log() * RW[sl_val]).mean().item())
            print(f"[75/25 holdout] weighted NLL: base={base_v:.5f} -> mem={best_val:.5f} ({100*(1-best_val/base_v):.3f}% gain, best_it={best_it})", flush=True)
            return best_it
        return args.iters

    best_it = _fit_and_eval(slice(0, cut), slice(cut, args.cal_rows))
    args.iters = max(75, min(args.iters, best_it))
    _fit_and_eval(slice(0, args.cal_rows), None)

    with torch.no_grad():
        lg_a = g2(F.gelu(g1(X_feat))) + gh(HS)
        w_a = lg_a.masked_fill(~M_mask, float("-inf")).softmax(dim=-1)
        print("Mean gate weights [net, " + ", ".join(tags) + "]:", [round(v, 4) for v in w_a.mean((0, 1)).tolist()], flush=True)

    # Package self-contained HF checkpoint
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    for fn in ("tokenizer.json", "tokenizer_config.json"):
        if (args.ck / fn).is_file():
            shutil.copyfile(args.ck / fn, args.out / fn)

    base_code = (args.ck / "modeling_picaro_v5.py").read_text(encoding="utf-8")
    (args.out / "modeling_picaro_v5_mem.py").write_text(base_code + "\n" + ADDON_CODE, encoding="utf-8")

    cfg = json.loads((args.ck / "config.json").read_text(encoding="utf-8"))
    cfg["model_type"] = "picaro_v5_mem"
    cfg["ng_tags"] = tags
    cfg["ng_sizes"] = ng_sizes
    cfg["ng_gate_hidden"] = args.gate_hidden
    cfg["ng_use_state"] = True
    cfg["use_utf8_dfa"] = not args.no_dfa

    sd = load_file(str(args.ck / "model.safetensors"))
    for k, v in bufs.items():
        sd[k] = v.cpu()
    sd["ng_g1.weight"] = g1.weight.detach().cpu().float()
    sd["ng_g1.bias"] = g1.bias.detach().cpu().float()
    sd["ng_g2.weight"] = g2.weight.detach().cpu().float()
    sd["ng_g2.bias"] = g2.bias.detach().cpu().float()
    sd["ng_gh.weight"] = gh.weight.detach().cpu().float()

    if not args.no_dfa:
        dfa_info = build_utf8_dfa_tables(args.out / "tokenizer.json")
        cfg["dfa_num_states"] = int(dfa_info["next_state"].shape[0])
        cfg["dfa_unknown_idx"] = int(dfa_info["unknown_idx"])
        sd["dfa_next"] = torch.from_numpy(dfa_info["next_state"]).to(torch.int16)
        sd["dfa_allowed"] = torch.from_numpy(dfa_info["allowed"]).to(torch.bool)

    cfg["auto_map"] = {
        "AutoConfig": "modeling_picaro_v5_mem.PicaroV5MemConfig",
        "AutoModelForCausalLM": "modeling_picaro_v5_mem.PicaroV5MemForCausalLM",
    }
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save_file(sd, str(args.out / "model.safetensors"))
    print(f"Saved PicaroV5Mem checkpoint to {args.out} ({time.monotonic() - t0:.1f}s total)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--cache-dir", type=Path, required=True)
    pb.add_argument("--rows", type=str, required=True, help="e.g. 0:498800")
    pb.add_argument("--raw-orders", type=str, default="3,4,5,6,7,8")
    pb.add_argument("--canon-orders", type=str, default="3,4,5,6")
    pb.add_argument("--minc", type=int, default=2)
    pb.add_argument("--out", type=Path, required=True)

    pa = sub.add_parser("attach")
    pa.add_argument("--ck", type=Path, required=True)
    pa.add_argument("--tables", type=Path, required=True)
    pa.add_argument("--cache-dir", type=Path, required=True)
    pa.add_argument("--cal-start", type=int, required=True)
    pa.add_argument("--cal-rows", type=int, default=1200)
    pa.add_argument("--gate-hidden", type=int, default=64)
    pa.add_argument("--iters", type=int, default=300)
    pa.add_argument("--wiki-boost", type=float, default=4.5)
    pa.add_argument("--batch-size", type=int, default=8)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--no-dfa", action="store_true")
    pa.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "build":
        build_tables_cmd(args)
    else:
        attach_cmd(args)


if __name__ == "__main__":
    main()
