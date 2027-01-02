"""Memoria Exacta v3: BPE ilegal + continuaciones léxicas + índice de frases singleton + filtro bayesiano causal.

Obra derivada bajo licencia Apache-2.0 que combina:
- Golfo-Titán v5 + Memoria Exacta v2.1 (`GolfoTitanV5ForCausalLMMemV2`, PR #269/#277, @Javipercor)
- Capa de corrección BPE, continuaciones léxicas, índice jerárquico de frases singleton (4..19 tokens)
  y filtro de persistencia con mezcla bayesiana protegida de Baciyelmo v2 (PR #264/#265, @fj-blanco, Apache-2.0).

0 FLOPs de entrenamiento adicionales; 100 % causal, independiente del lote y estrictamente dentro del
prefijo oficial de <= 500.000 filas de `shard 0`.
"""
from __future__ import annotations

import hashlib
import json
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch

TOKEN_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
VOCAB = 16384
LENS = (4, 5, 7, 11, 19)
SHIFT = (24, 21, 18, 16, 14)
MASK = VOCAB - 1


def byte_words_and_merges(tok_path: Path) -> tuple[list[bytes], list[tuple[int, int, int]]]:
    raw = Path(tok_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKEN_SHA:
        raise ValueError(f"Tokenizador inesperado: {tok_path}")
    model = json.loads(raw)["model"]
    v = model["vocab"]
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    inv = {chr(i): i for i in visible}
    inv.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in visible)})
    words = [b""] * len(v)
    for token, j in v.items():
        if j > 1:
            words[j] = bytes(inv[c] for c in token)
    merges = [(v[a], v[b], v[a + b]) for a, b in model["merges"]]
    return words, merges


def _tok_category(token: bytes, leading: bool) -> int:
    try:
        s = token.decode("utf8")
    except UnicodeDecodeError:
        return 0
    if leading:
        s = s.removeprefix(" ")
    chars = {unicodedata.category(c)[0] for c in s}
    if chars == {"L"}:
        return 1
    return 2 if chars == {"N"} else 0


def _merge_edges(merges: list[tuple[int, int, int]], side_idx: int) -> list[list[tuple[int, int]]]:
    users: list[list[tuple[int, int]]] = [[] for _ in range(VOCAB)]
    for i in range(2, VOCAB):
        node = i
        death = VOCAB
        while True:
            users[node].append((i, death))
            if node < 258:
                break
            death = node
            node = merges[node - 258][side_idx]
    return users


def compute_bpe_safe_conflicts(merges: list[tuple[int, int, int]], words: list[bytes]) -> np.ndarray:
    """Devuelve máscara booleana [V, V] de pares (i, j) imposibles en BPE dentro de segmentos seguros."""
    ends = _merge_edges(merges, 1)
    starts = _merge_edges(merges, 0)
    out = np.zeros((VOCAB, VOCAB), dtype=np.uint8)
    lhs = np.array([_tok_category(tok, True) for tok in words], dtype=np.int8)
    rhs = np.array([_tok_category(tok, False) for tok in words], dtype=np.int8)
    for k, (a, b, _) in enumerate(merges, 258):
        ii = np.array([i for i, death in ends[a] if k < death], dtype=np.int32)
        jj = np.array([j for j, death in starts[b] if k <= death], dtype=np.int32)
        for off in range(0, len(ii), 256):
            I = ii[off : off + 256, None]
            certified = (lhs[I] != 0) & (lhs[I] == rhs[jj])
            out[I, jj] = 1 + certified
    return out == 2


def _utf8_byte_step(s: int, x: int) -> int:
    if s == 0:
        if 0 <= x < 128:
            return 0
        if 194 <= x < 224:
            return 1
        if x == 224:
            return 4
        if x == 237:
            return 5
        if 225 <= x <= 239:
            return 2
        if x == 240:
            return 6
        if x == 244:
            return 7
        if 241 <= x <= 243:
            return 3
        return -1
    lo, hi, after = {
        1: (128, 191, 0),
        2: (128, 191, 1),
        3: (128, 191, 2),
        4: (160, 191, 1),
        5: (128, 159, 1),
        6: (144, 191, 2),
        7: (128, 143, 2),
    }[s]
    return after if lo <= x <= hi else -1


def _utf8_piece_final(s: int, piece: bytes) -> int:
    for x in piece:
        s = _utf8_byte_step(s, x)
        if s < 0:
            return -1
    return s


def build_utf8_dfa_tables(words: list[bytes]) -> dict[str, torch.Tensor | int]:
    """Construye DFA powerset exacto de 12 estados RFC 3629 UTF-8 (auto-sincronizante en <= 3 tokens)."""
    v_size = len(words)
    start = np.full((8, v_size), -1, dtype=np.int16)
    for s in range(8):
        for k, p in enumerate(words):
            start[s, k] = (0 if s == 0 else -1) if k < 2 else _utf8_piece_final(s, p)

    full_nxt = np.zeros((256, v_size), dtype=np.uint8)
    for m in range(1, 256):
        low = m & -m
        st = low.bit_length() - 1
        r = start[st]
        full_nxt[m] = full_nxt[m - low] | np.where(r < 0, 0, 1 << np.maximum(r, 0)).astype(np.uint8)

    closure = {0, 0xFF, 0x01}
    frontier = {0xFF, 0x01}
    while frontier:
        nxt_m: set[int] = set()
        for m in frontier:
            for val in np.unique(full_nxt[m]):
                iv = int(val)
                if iv not in closure:
                    closure.add(iv)
                    nxt_m.add(iv)
        frontier = nxt_m

    ordered = sorted(closure)
    m2i = {m: i for i, m in enumerate(ordered)}
    n_states = len(ordered)
    assert ordered[0] == 0 and ordered[1] == 1 and ordered[-1] == 255
    u0 = m2i[255]
    compact_nxt = np.zeros((n_states, v_size), dtype=np.uint8)
    for i, m in enumerate(ordered):
        src_m = 255 if m == 0 else m
        row = full_nxt[src_m]
        compact_nxt[i] = np.array([m2i[int(v)] for v in row], dtype=np.uint8)
    allowed = compact_nxt > 0
    assert allowed.any(axis=1).all()
    return {
        "mv3_utf8_next": torch.from_numpy(compact_nxt),
        "mv3_utf8_allowed": torch.from_numpy(allowed.astype(np.uint8)),
        "utf8_n_states": n_states,
        "utf8_unknown_idx": u0,
    }


def pack_bpe_and_flags(words: list[bytes], safe_conflict_mask: np.ndarray) -> dict[str, torch.Tensor]:
    letters = np.array([w.decode(errors="replace").removeprefix(" ").isalpha() for w in words], dtype=bool)
    more = letters & np.array([not w.startswith(b" ") for w in words], dtype=bool)
    apostrophe = np.array([b"'" in w for w in words], dtype=bool)
    dfa = build_utf8_dfa_tables(words)
    return {
        "mv3_flags": torch.from_numpy(np.stack([apostrophe, letters, more]).astype(np.uint8)),
        "mv3_bpe": torch.from_numpy(np.packbits(safe_conflict_mask, axis=1)),
        "mv3_utf8_next": dfa["mv3_utf8_next"],
        "mv3_utf8_allowed": dfa["mv3_utf8_allowed"],
        "utf8_n_states": int(dfa["utf8_n_states"]),
        "utf8_unknown_idx": int(dfa["utf8_unknown_idx"]),
    }


def _sorted_unique(a: np.ndarray) -> np.ndarray:
    if a.size == 0:
        return np.empty(0, dtype=np.int64)
    a = np.sort(a)
    keep = np.empty(a.size, dtype=bool)
    keep[0] = True
    keep[1:] = a[1:] != a[:-1]
    return a[keep]


def _lex_keys(x: np.ndarray, letters: np.ndarray, more: np.ndarray) -> np.ndarray:
    cur = np.where(letters[x], x, 0).astype(np.int64)
    key = cur
    for _ in range(3):
        prev = np.pad(key[:, :-1], ((0, 0), (1, 0)))
        key = np.where(more[x], prev * VOCAB + cur, cur)
    return np.where(key < VOCAB**3, key, 0)


def _phrase_marks(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x64 = x.astype(np.uint64)
    h = np.zeros_like(x64)
    key = np.zeros_like(x64)
    age = np.arange(x64.shape[1])[None, :]
    age = age - np.maximum.accumulate(np.where(x64 <= 1, age, -1), axis=1)
    for i in range(1, LENS[-1] + 1):
        if i > x64.shape[1]:
            break
        h[:, i - 1 :] = h[:, i - 1 :] * np.uint64(1000003) + x64[:, : x64.shape[1] - i + 1] + np.uint64(1)
        if i in LENS:
            j = LENS.index(i)
            z = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z ^= z >> np.uint64(31)
            w = (SHIFT[j - 1] if j else 64) - SHIFT[j]
            key |= np.where(age >= i, (z >> np.uint64(64 - w)) << np.uint64(SHIFT[j]), np.uint64(0))
    return key, age


def build_v3_prefix_indices(
    tok_mm: np.ndarray,
    caps: list[int],
    words: list[bytes],
    emit_cb,
) -> None:
    """Una sola pasada secuencial en CPU sobre shard 0 (<= 500.000 filas), emitiendo índice + aristas en cada corte."""
    assert sorted(set(caps)) == list(caps) and 0 < caps[0] <= caps[-1] <= 500_000
    letters = np.array([w.decode(errors="replace").removeprefix(" ").isalpha() for w in words], dtype=bool)
    more = letters & np.array([not w.startswith(b" ") for w in words], dtype=bool)

    max_entries = caps[-1] * (tok_mm.shape[1] - 1)
    table = np.empty(max_entries, dtype=np.uint64)
    ptr = 0
    levels: dict[int, np.ndarray] = {}
    lo = 0
    t0 = time.monotonic()

    for stop in caps:
        while lo < stop:
            hi = min(lo + 512, stop)
            block = np.asarray(tok_mm[lo:hi], dtype=np.int64)
            x, y = block[:, :-1], block[:, 1:]
            key, age = _phrase_marks(x)
            active = (age >= 4) & (y > 1)
            packed = (key | y.astype(np.uint64))[active]
            table[ptr : ptr + packed.size] = packed
            ptr += packed.size

            prefix = _lex_keys(x, letters, more)
            edges = prefix * VOCAB + np.where(more[y], y, 0)
            pool = _sorted_unique(edges[prefix > 0])
            lvl = 0
            while lvl in levels:
                pool = _sorted_unique(np.concatenate([pool, levels.pop(lvl)]))
                lvl += 1
            levels[lvl] = pool

            if (hi // 50_000) > (lo // 50_000) or hi == stop:
                print(
                    f"[MemV3-Index] {hi:,}/{stop:,} filas | ptr={ptr:,} | t={time.monotonic()-t0:.1f}s",
                    flush=True,
                )
            lo = hi

        t_sort = time.monotonic()
        table[:ptr].sort()
        all_edges = _sorted_unique(np.concatenate(list(levels.values()))) if levels else np.empty(0, dtype=np.int64)
        print(
            f"[MemV3-Emit] stop={stop:,}: index={ptr:,} ({ptr*8/1e9:.2f} GB), edges={all_edges.size:,} (sort {time.monotonic()-t_sort:.1f}s)",
            flush=True,
        )
        emit_cb(stop, table[:ptr], all_edges)
        del all_edges


# ================================================================================================
# Bloque autocontenido inyectable en `modeling_v5_memv2.py` -> `modeling_v5_memv3.py`
# ================================================================================================
MEMV3_ADDON_CODE = r'''

import numpy as np

# ================================================================================================
# Memoria Exacta v3: BPE ilegal + continuaciones léxicas + índice frases singleton + filtro bayesiano
# Obra derivada Apache-2.0 incorporando el filtro de frases y protección bayesiana de Baciyelmo v2
# (@fj-blanco, PR #264/#265 de cervanteslabs/parametro-golfo, Apache-2.0) sobre Golfo-Titán v5 +
# Memoria Exacta v2.1 (@Javipercor, PR #269/#277).
# ================================================================================================
_MV3_VOCAB = 16384
_MV3_LENS = (4, 5, 7, 11, 19)
_MV3_SHIFT = (24, 21, 18, 16, 14)
_MV3_MASK = _MV3_VOCAB - 1
_MV3_START_TABLE = np.array([0.0, 0.005, 0.014, 0.055, 0.17, 0.34], dtype=np.float64)


def _mv3_marks(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if x.ndim != 2 or not (x.shape[1] and np.all((0 <= x) & (x < _MV3_VOCAB))):
        raise ValueError("Se necesita una matriz válida de tokens")
    x64 = x.astype(np.uint64)
    h = np.zeros_like(x64)
    key = np.zeros_like(x64)
    age = np.arange(x64.shape[1])[None, :]
    age = age - np.maximum.accumulate(np.where(x64 <= 1, age, -1), axis=1)
    for i in range(1, _MV3_LENS[-1] + 1):
        if i > x64.shape[1]:
            break
        h[:, i - 1 :] = h[:, i - 1 :] * np.uint64(1000003) + x64[:, : x64.shape[1] - i + 1] + np.uint64(1)
        if i in _MV3_LENS:
            j = _MV3_LENS.index(i)
            z = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z ^= z >> np.uint64(31)
            w = (_MV3_SHIFT[j - 1] if j else 64) - _MV3_SHIFT[j]
            key |= np.where(age >= i, (z >> np.uint64(64 - w)) << np.uint64(_MV3_SHIFT[j]), np.uint64(0))
    return key, age


def _mv3_match(table: np.ndarray, x: np.ndarray):
    keys, age = _mv3_marks(x)
    keys = keys.ravel()
    age = age.ravel()
    depth = np.zeros(len(keys), dtype=np.int32)
    lo = np.zeros(len(keys), dtype=np.int64)
    counts = np.zeros(len(keys), dtype=np.int64)
    active = age >= 4
    if table.size > 0:
        for j, (length, shift) in enumerate(zip(_MV3_LENS, _MV3_SHIFT), 1):
            a = np.flatnonzero(active & (age >= length))
            if not len(a):
                break
            sh = np.uint64(shift)
            start = (keys[a] >> sh) << sh
            end = start | ((np.uint64(1) << sh) - np.uint64(1))
            left = table.searchsorted(start)
            right = table.searchsorted(end, side="right")
            good = right > left
            active[a] = good
            rows = a[good]
            lo[rows] = left[good]
            counts[rows] = (right - left)[good]
            depth[rows] = j
    counts[counts > 128] = 0
    depth[counts == 0] = 0
    where = np.repeat(np.arange(len(keys)), counts)
    ix = lo[where] + np.arange(len(where)) - (counts.cumsum() - counts)[where]
    ids = (table[ix] & np.uint64(_MV3_MASK)).astype(np.int64)
    return depth.reshape(x.shape), counts.reshape(x.shape), where, ids


def _mv3_tracker(x, depth, counts, observed_base, observed_other, stay: float = 0.94):
    batch, width = x.shape
    start = _MV3_START_TABLE[depth] / (np.maximum(counts, 1) ** 0.25)
    out = np.empty_like(start)
    state = np.zeros(batch, dtype=np.float64)
    for t in range(width):
        w = np.where(depth[:, t] > 0, start[:, t] + stay * state * (1.0 - start[:, t]), 0.0)
        out[:, t] = w
        if t + 1 == width:
            break
        a = w * observed_other[:, t]
        b = (1.0 - w) * observed_base[:, t]
        state = np.where(x[:, t + 1] > 1, a / np.maximum(a + b, 1e-100), 0.0)
    return out


def _mv3_bayes(x, observed, prior):
    ll = np.log(observed.clip(1e-100))
    ratios = (ll - ll[:, :, :1]) * (x[:, 1:] > 1)[:, :, None]
    accum = np.pad(ratios.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    pos = np.arange(x.shape[1])[None, :]
    resets = np.maximum.accumulate(np.where(x <= 1, pos, 0), axis=1)
    s = accum - accum[np.arange(len(x))[:, None], resets] + np.log(prior)
    z = np.exp(s - s.max(2, keepdims=True))
    return z / z.sum(2, keepdims=True)


class _MV3Lexicon:
    def __init__(self, letters: np.ndarray, more: np.ndarray, edges: np.ndarray):
        self.letters = letters
        self.more = more
        self.edges = edges

    def keys(self, x: np.ndarray) -> np.ndarray:
        cur = np.where(self.letters[x], x, 0).astype(np.int64)
        key = cur
        for _ in range(3):
            prev = np.pad(key[:, :-1], ((0, 0), (1, 0)))
            key = np.where(self.more[x], prev * _MV3_VOCAB + cur, cur)
        return np.where(key < _MV3_VOCAB**3, key, 0)

    def locations(self, x: np.ndarray):
        key = self.keys(x).ravel()
        if self.edges.size == 0:
            return np.zeros(len(key), dtype=bool), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        start = np.searchsorted(self.edges, key * _MV3_VOCAB)
        counts = np.searchsorted(self.edges, (key + 1) * _MV3_VOCAB) - start
        row = np.repeat(np.arange(len(key)), counts)
        col = self.edges[(start + counts - counts.cumsum())[row] + np.arange(len(row))] % _MV3_VOCAB
        stops = np.zeros(len(key), dtype=bool)
        stops[row[col == 0]] = True
        return stops, row[col > 0], col[col > 0]


def _mv3_apply(p: torch.Tensor, ids: torch.Tensor, table: np.ndarray, lex_tuple, bpe_pen: float, lex_boost: float, stay: float) -> torch.Tensor:
    safe, apo, lexicon = lex_tuple
    x = ids.cpu().numpy()
    device = ids.device

    ok = np.zeros_like(x, dtype=bool)
    ok[:, 2:] = ~(apo[x[:, :-2]] | apo[x[:, 1:-1]] | (x[:, :-2] <= 1) | (x[:, 1:-1] <= 1))
    invalid = safe[ids] & torch.from_numpy(ok).to(device)[:, :, None]
    stops, row, col = lexicon.locations(x)
    seen = torch.from_numpy(stops).to(device)[:, None] & torch.from_numpy(~lexicon.more).to(device)[None, :]
    if len(row) > 0:
        seen[torch.from_numpy(row).to(device), torch.from_numpy(col).to(device)] = True
    seen = seen.view_as(invalid)

    q = torch.where(invalid, p * bpe_pen, p)
    q = q / q.sum(-1, keepdim=True)
    q = torch.where(seen, q * lex_boost, q)
    q = q / q.sum(-1, keepdim=True)
    del invalid, seen

    depth, n, where, candidates = _mv3_match(table, x)
    mass = np.pad(x[:, 1:], ((0, 0), (0, 1))).ravel()
    hits = np.bincount(where, weights=(candidates == mass[where]).astype(float), minlength=x.size)
    follow = (hits.reshape(x.shape) / np.maximum(n, 1))[:, :-1]
    indx = torch.from_numpy(where * p.size(-1) + candidates).to(device)

    actual = q[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1).double().cpu().numpy()
    rate = _mv3_tracker(x, depth, n, actual, follow, stay)
    proposal = actual + rate[:, :-1] * (follow - actual)
    weights = _mv3_bayes(x, np.stack([actual, proposal], axis=-1), np.array([0.5, 0.5]))
    w_eff = rate * weights[:, :, 1]

    rate_t = torch.from_numpy(w_eff).to(device, dtype=q.dtype)
    v = (q * (1.0 - rate_t[:, :, None])).contiguous()
    if len(where) > 0:
        add = (w_eff / np.maximum(n, 1)).ravel()[where]
        v.view(-1).scatter_add_(0, indx, torch.from_numpy(add).to(device, dtype=v.dtype))
    return v


def _mv3_apply_utf8_dfa(
    log_probs: torch.Tensor,
    input_ids: torch.Tensor,
    next_state_lut: torch.Tensor,
    allowed_lut: torch.Tensor,
    unknown_idx: int,
) -> torch.Tensor:
    """Autómata RFC 3629 UTF-8 de 12 estados estrictamente causal (sincronización exacta en 3 tokens)."""
    b, t = input_ids.shape
    dev = input_ids.device
    ids = input_ids.long()
    nxt = next_state_lut.long()
    s_u0 = torch.full((b, t), unknown_idx, dtype=torch.long, device=dev)
    if t >= 3:
        x_m2 = torch.cat([torch.zeros((b, 2), dtype=torch.long, device=dev), ids[:, :-2]], dim=1)
        x_m1 = torch.cat([torch.zeros((b, 1), dtype=torch.long, device=dev), ids[:, :-1]], dim=1)
        s1 = nxt[s_u0, x_m2]
        s2 = nxt[s1, x_m1]
        s2[:, 0] = unknown_idx
        s2[:, 1] = nxt[unknown_idx, ids[:, 0]]
        st = nxt[s2, ids]
    elif t == 2:
        st0 = nxt[unknown_idx, ids[:, 0]]
        st1 = nxt[st0, ids[:, 1]]
        st = torch.stack([st0, st1], dim=1)
    else:
        st = nxt[unknown_idx, ids]
    mask = allowed_lut[st] != 0
    lp = log_probs.float().masked_fill(~mask, -1e9)
    lp = lp - lp.logsumexp(dim=-1, keepdim=True)
    return lp.to(log_probs.dtype)


class GolfoTitanV5ConfigMemV3(GolfoTitanV5ConfigMemV2):
    model_type = "golfo_titan_v5_memv3"

    def __init__(
        self,
        mv3_records: int = 0,
        mv3_edges: int = 0,
        mv3_bpe_pen: float = 1.0 / 256.0,
        mv3_lex_boost: float = 1.65,
        mv3_stay: float = 0.94,
        mv3_utf8_states: int = 12,
        mv3_utf8_unknown: int = 11,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.mv3_records = int(mv3_records)
        self.mv3_edges = int(mv3_edges)
        self.mv3_bpe_pen = float(mv3_bpe_pen)
        self.mv3_lex_boost = float(mv3_lex_boost)
        self.mv3_stay = float(mv3_stay)
        self.mv3_utf8_states = int(mv3_utf8_states)
        self.mv3_utf8_unknown = int(mv3_utf8_unknown)


class GolfoTitanV5ForCausalLMMemV3(GolfoTitanV5ForCausalLMMemV2):
    config_class = GolfoTitanV5ConfigMemV3

    def __init__(self, config: GolfoTitanV5ConfigMemV3):
        super().__init__(config)
        v = config.vocab_size
        self.register_buffer("mv3_index", torch.empty(config.mv3_records, dtype=torch.int64), persistent=True)
        self.register_buffer("mv3_edges", torch.empty(config.mv3_edges, dtype=torch.int64), persistent=True)
        self.register_buffer("mv3_bpe", torch.empty((v, (v + 7) // 8), dtype=torch.uint8), persistent=True)
        self.register_buffer("mv3_flags", torch.empty((3, v), dtype=torch.uint8), persistent=True)
        self.register_buffer("mv3_utf8_next", torch.empty((config.mv3_utf8_states, v), dtype=torch.uint8), persistent=True)
        self.register_buffer("mv3_utf8_allowed", torch.empty((config.mv3_utf8_states, v), dtype=torch.uint8), persistent=True)
        self._mv3_ro = None

    def _get_mv3_readonly(self):
        if self._mv3_ro is None or self._mv3_ro[1][0].device != self.mv3_bpe.device:
            raw = np.unpackbits(self.mv3_bpe.cpu().numpy(), axis=1, count=self.config.vocab_size).view(np.bool_)
            safe = torch.from_numpy(raw).to(self.mv3_bpe.device)
            apo, letters, more = self.mv3_flags.cpu().numpy().astype(bool)
            lex = _MV3Lexicon(letters, more, self.mv3_edges.cpu().numpy())
            table = self.mv3_index.cpu().numpy().view(np.uint64)
            self._mv3_ro = (table, (safe, apo, lex))
        return self._mv3_ro

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        lp, x_final, mix_probs = self.forward_with_state(input_ids)
        lp = lp.float()
        if self.mv2_orders:
            lp = _mv2_apply_memory(self, input_ids, lp, x_final, mix_probs)
        probs = _mv3_apply(
            lp.exp(),
            input_ids,
            *self._get_mv3_readonly(),
            bpe_pen=self.config.mv3_bpe_pen,
            lex_boost=self.config.mv3_lex_boost,
            stay=self.config.mv3_stay,
        )
        logits = probs.clamp_min(1e-30).log()
        logits = _mv3_apply_utf8_dfa(
            logits,
            input_ids,
            self.mv3_utf8_next,
            self.mv3_utf8_allowed,
            self.config.mv3_utf8_unknown,
        )
        loss = None
        if labels is not None:
            loss = F.nll_loss(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logits)


GolfoTitanV5ConfigMemV3.register_for_auto_class()
GolfoTitanV5ForCausalLMMemV3.register_for_auto_class("AutoModelForCausalLM")
'''


def inject_memv3_into_modeling_file(src_memv2: Path, dst_memv3: Path) -> None:
    txt = src_memv2.read_text(encoding="utf-8")
    dst_memv3.write_text(txt + "\n" + MEMV3_ADDON_CODE, encoding="utf-8")
