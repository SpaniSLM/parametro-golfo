# Apache-2.0. Combines:
# - Paola-Conjunta (#363/#364, pablosanchezcontento-afk) over UltraGolfo-v9 (#347/#348, ikergarcia1996)
# - Wide-route early mixture, causal Ridge error calibration & lexical/topic support (#371, FranciscoAndreo)
# - Probability blend with ck_075 (#329 Greg3001 / #355 Neorichi) & special-token penalty (#325 FranciscoAndreo)
# - Shared offline deduplicated tables__ (including embedded corpus int16) + flat sharded loader (xoelrdgz).
"""100% offline, deduplicated, sharded wrapper for Paola-Conjunta + Afinidad Lexica.

Key properties:
- Zero network calls in inference (strictly self-contained local/embedded buffers).
- Zero temporary staging directories or symbolic links; supports local dir and HF subfolder loading.
- Deduplicates all 29 shared post-hoc tables (25 ng_* + offset + position + bpe_pairs + corpus)
  between ck_100 and ck_075 (single lookup per row, -6.54 GB RAM/VRAM).
- Adapts cleanly to 24 GB (tables_on_cpu=True), 40-48 GB, and 80+ GB GPUs without OOM.
- Applies special-token penalty (ln 256) at most once (configurable via pen_especiales).
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .configuration_golfo_ultra import GolfoUltraConfig
from .modeling_golfo_ultra import (
    GolfoUltraForCausalLM,
    lookup_ng,
    lookup_phrase,
    penalize,
    phrase_pack,
)

SHARED_TABLES_MIN = 29  # 25 ng_* + offset + position + bpe_pairs + corpus


class PaolaAfinidadOfflineConfig(PretrainedConfig):
    model_type = "paola_afinidad_offline"

    def __init__(
        self,
        vocab_size: int = 16384,
        max_position_embeddings: int = 1000,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        use_cache: bool = False,
        torch_dtype: str = "float32",
        alpha: float = 0.05,
        pen_especiales: float = math.log(256.0),
        affinity: dict | None = None,
        lexical_rule: str = "tema-ptv",
        final_prefix: str = "final__",
        prev_prefix: str = "prev__",
        tables_prefix: str = "tables__",
        soporte_file: str = "soporte.safetensors",
        final_config: dict | None = None,
        prev_config: dict | None = None,
        posthoc_table_device: str = "auto",
        soporte_device: str = "auto",
        posthoc_width: int = 1001,
        prefix_length: int = 500_500_000,
        prefix_sha256: str = "cad2cfd4540c490ec3bc729b6ffc3702910699b935aad0b147d9c7de1e6eaa47",
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            max_position_embeddings=max_position_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
            torch_dtype=torch_dtype,
            **kwargs,
        )
        self.alpha = float(alpha)
        self.pen_especiales = float(pen_especiales)
        self.affinity = affinity or {"routes": "w_gain", "early": True, "coeff": [1.5, 1.5, 1.5]}
        self.lexical_rule = str(lexical_rule)
        self.final_prefix = str(final_prefix)
        self.prev_prefix = str(prev_prefix)
        self.tables_prefix = str(tables_prefix)
        self.soporte_file = soporte_file
        self.final_config = final_config or {}
        self.prev_config = prev_config or {}
        self.posthoc_table_device = str(posthoc_table_device)
        self.soporte_device = str(soporte_device)
        self.posthoc_width = int(posthoc_width)
        self.prefix_length = int(prefix_length)
        self.prefix_sha256 = str(prefix_sha256)


# ---------------------------------------------------------------------------
# Causal readout & lexical evidence (adapted from #371 FranciscoAndreo, Apache-2.0)
# ---------------------------------------------------------------------------


def past_similarity(x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Match earlier hidden states after centering and rescaling each prefix."""
    t = torch.arange(x.numel(), device=x.device)
    start = torch.where(x <= 1, t, 0).cummax(0).values
    past = ((t[None] < t[:, None]) & (t[None] >= start[:, None])).float()
    count = past.sum(-1, keepdim=True)
    z = h - (past @ h) / count.clamp_min(1.0)
    variance = (past @ z.square() + z.square()) / (count + 1.0)
    u = F.normalize(z / variance.sqrt().clamp_min(0.01), dim=-1)
    cosine = (u @ u.mT).clamp(0.0, 1.0)
    mean = (past * cosine).sum(-1, keepdim=True) / count.clamp_min(1.0)
    return (cosine - mean) * past, cosine.square() * past


def adjust_field(
    prob: torch.Tensor,
    field: torch.Tensor,
    observed: torch.Tensor,
    kernel: torch.Tensor,
    ridge: float,
) -> torch.Tensor:
    """Transport a bounded, variance-scaled forecasting error to a similar prefix."""
    centered = field - (prob * field).sum(-1, keepdim=True)
    error = centered.gather(1, observed[:, None])
    variance = (prob * centered.square()).sum(-1, keepdim=True)
    weight = (kernel @ error) / (ridge + kernel.square() @ variance)
    return (weight.clamp(-1.0, 1.0) * centered).clamp(-2.5, 2.5)


def affinity_paths(key: str) -> tuple[tuple[tuple[int, float], float], ...]:
    if key != "w_gain":
        raise ValueError(f"Unknown frozen route recipe: {key!r}")
    widths = (6, 10, 14, 19, 26)
    return tuple(((k, 1.125 if i < 3 else 1.25), 0.2) for i, k in enumerate(widths))


def affinity_gate_shared(
    net: GolfoUltraForCausalLM,
    ids: torch.Tensor,
    cached: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    lookup: tuple,
    n_pos: int,
    bpe_pairs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lp, h, branches = cached
    ng, phrase = lookup
    ng_lp, neural = net.gates["ng"](lp, h, branches, ng, expose=True)
    pack = phrase_pack(ids, ng_lp, phrase, n_pos)
    final, phrase_share = net.gates["phrase"](ng_lp, pack, expose=True)
    gen_share = ((lp - ng_lp).exp() * neural.unsqueeze(-1)).clamp_(0.0, 1.0)
    memory = (1.0 - gen_share * (1.0 - phrase_share)).clamp_(0.0, 1.0)
    return penalize(final, ids, bpe_pairs), h, memory


def stack_shared(
    net: GolfoUltraForCausalLM,
    ids: torch.Tensor,
    cached: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    lookup: tuple,
    n_pos: int,
    bpe_pairs: torch.Tensor,
) -> torch.Tensor:
    lp, h, branches = cached
    ng, phrase = lookup
    ng_lp = net.gates["ng"](lp, h, branches, ng)
    pack = phrase_pack(ids, ng_lp, phrase, n_pos)
    final = net.gates["phrase"](ng_lp, pack)
    return penalize(final, ids, bpe_pairs)


def affinity_mix_shared(
    net: GolfoUltraForCausalLM,
    ids: torch.Tensor,
    lookup: tuple,
    n_pos: int,
    bpe_pairs: torch.Tensor,
    key: str,
    early: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run wide MoE routes once with shared lookup tables."""
    total = False
    prob = hidden = other = None
    for route, mass in affinity_paths(key):
        item = net.frozen(ids, route)
        if not early:
            item = affinity_gate_shared(net, ids, item, lookup, n_pos, bpe_pairs)
        lp, h, b = item
        if not total:
            prob = lp + math.log(mass)
            hidden = h * mass
            other = b * mass if early else b * (lp + math.log(mass)).exp()
            total = True
        else:
            prob = torch.logaddexp(prob, lp + math.log(mass))
            hidden.add_(h, alpha=mass)
            if early:
                other.add_(b, alpha=mass)
            else:
                other.addcmul_(b, (lp + math.log(mass)).exp())
        del item, lp, h, b
    if not early:
        other = (other / prob.exp().clamp_min(1e-35)).clamp_(0.0, 1.0)
    prob = prob - prob.logsumexp(-1, keepdim=True)
    if early:
        return affinity_gate_shared(net, ids, (prob, hidden, other), lookup, n_pos, bpe_pairs)
    return prob, hidden, other


def affinity_effects(
    ids: torch.Tensor,
    output: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lp, h, memory = output
    x = ids[0]
    centered, positive = past_similarity(x, h[0])
    observed = F.pad(x[1:], (0, 1))
    q = lp[0]
    p = q.exp()
    conf = 0.05 * adjust_field(p, q, observed, centered, 5.0)
    peak = 0.25 * adjust_field(p, q.clamp_min(-2.0), observed, positive, 3.0)
    mem = 0.5 * adjust_field(p, memory[0], observed, centered, 2.0)
    return conf, peak, mem


def affinity_correct(lp: torch.Tensor, components: tuple, coeff: list | tuple) -> torch.Tensor:
    new = lp[0]
    for v, c in zip(components, coeff, strict=True):
        if c:
            new = new + v * c
    return new.log_softmax(-1)[None]


def pair_observed(x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    """The row at t is the fixed bit vector for x[t]."""
    dev = packed.device
    xs = x.to(dev)
    shifts = torch.arange(8, dtype=torch.uint8, device=dev)
    return ((packed[xs][..., None] >> shifts) & 1).flatten(1).float().to(x.device)


def pair_previous(x: torch.Tensor, v: int) -> torch.Tensor:
    """Occurrences of the ordered pair in the available local prefix."""
    t = torch.arange(len(x), device=x.device)
    start = torch.where(x <= 1, t, 0).cummax(0).values
    gate = (t[None, :] < t[:, None]) & (t[None, :] > start[:, None]) & x[:, None].eq(x[None, :])
    observed = F.pad(x[1:], (0, 1))
    out = torch.zeros((len(x), v), device=x.device)
    return out.scatter_add_(1, observed[None, :].expand_as(gate), gate.float())


def witnessed_triples(x: torch.Tensor, keys: torch.Tensor, vocab: int) -> torch.Tensor:
    """For every candidate j, ask whether the triple (x[t-1], x[t], j) is stored."""
    dev = keys.device
    xs = x.to(dev)
    left = ((xs.long() << 14) | F.pad(xs.long()[:-1], (1, 0)))[:, None]
    alphabet = torch.arange(vocab, device=dev)
    present = []
    for query in alphabet.split(1024):
        code = left | (query << 28)
        at = torch.searchsorted(keys, code).clamp_max(keys.numel() - 1)
        present.append(keys[at].eq(code))
    return torch.cat(present, 1).to(x.device)


def topic_rows(x: torch.Tensor, table: torch.Tensor, vocab: int) -> torch.Tensor:
    """Expand only the rows for tokens in this context from a symmetric triangle."""
    dev = table.device
    xs = x.to(dev)
    alphabet = torch.arange(vocab, device=dev, dtype=torch.int32)
    rows = []
    for symbols in xs.int().split(128):
        hi = torch.maximum(symbols[:, None], alphabet)
        lo = torch.minimum(symbols[:, None], alphabet)
        index = (hi * (hi + 1) >> 1) + lo
        rows.append(torch.index_select(table, 0, index.flatten()).view(index.shape))
    return (torch.cat(rows, 0).float() * (1.0 / 24.0)).to(x.device)


def topic_field(
    x: torch.Tensor,
    q: torch.Tensor,
    table: torch.Tensor,
    minimum: int,
    power: int,
) -> torch.Tensor:
    """Pool positive associations from distinct tokens at least four positions back."""
    t = torch.arange(len(x), device=x.device)
    start = torch.where(x <= 1, t, 0).cummax(0).values
    dist = t[:, None] - t[None, :]
    valid = (t[None, :] > start[:, None]) & (dist >= 0)
    first = (x[:, None].eq(x[None, :]) & valid).sum(-1) <= 1
    w = ((dist >= 4) & valid).float() * first.float()
    surprise = F.pad(-q[:-1].gather(1, x[1:, None])[:, 0], (1, 0)).clamp(0.0, 8.0) / 4.0
    value = topic_rows(x, table, q.size(-1))
    value = (value * (value >= minimum / 24.0).float()).pow(6)
    return ((w * surprise.pow(power)) @ value).clamp_min_(0.0).pow_(1.0 / 6.0)


def lexical_evidence(
    x: torch.Tensor,
    q: torch.Tensor,
    entries: list,
    table: dict[str, torch.Tensor],
    needed: str,
) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    if "p" in needed:
        seen = pair_observed(x, table["flags"])
        missing = (seen - 1.0) * x.gt(1)[:, None]
        local = pair_previous(x, q.shape[-1])
        freq = table["hist"].to(x.device).float().sum(0).clamp_min(1.0)
        expected = freq[x, None] * freq[None] / freq.sum()
        confidence = (expected / (expected + 0.05)).sqrt()
        result["p"] = missing * confidence * local.eq(0.0).float()
        del seen, missing, local, expected, confidence
    if "t" in needed:
        result["t"] = witnessed_triples(x, table["keys"], q.size(-1)).float()
    if "v" in needed:
        mark = torch.zeros_like(q)
        if entries[0] is not None:
            rows, choices, _ = entries[0]
            mark[rows.to(q.device, dtype=torch.long), choices.to(q.device, dtype=torch.long)] = 1.0
        result["v"] = mark
    return result


def with_lexical(
    x: torch.Tensor,
    raw: torch.Tensor,
    evidence: dict[str, torch.Tensor],
    table: dict[str, torch.Tensor],
    name: str,
    pen_especiales: float,
) -> torch.Tensor:
    if name == "original":
        q = raw.clone()
        if pen_especiales > 0.0:
            q[:, :2] -= pen_especiales
            q = q.log_softmax(-1)
        return q
    q = raw.clone()
    if pen_especiales > 0.0:
        q[:, :2] -= pen_especiales
        q = q.log_softmax(-1)
    if name == "separadores":
        return q
    if not name.startswith("tema-") or set(name[5:]) - set("ptv"):
        raise ValueError(f"Unknown lexical_rule: {name!r}")
    suffix = name[5:]
    if "p" in suffix:
        q = q.add(evidence["p"], alpha=0.4).log_softmax(-1)
    if "t" in suffix:
        surprise = ((-q + 2.0) / 6.0).clamp(0.0, 2.0)
        q = q.add(evidence["t"] * surprise, alpha=0.15).log_softmax(-1)
    if "v" in suffix:
        q = q.add(evidence["v"], alpha=0.075).log_softmax(-1)
    topic = topic_field(x, q, table["topics"], 12, 2)
    return q.add(topic, alpha=0.075).log_softmax(-1)


# ---------------------------------------------------------------------------
# Flat sharded offline loader (no temp dirs, no symlinks, subfolder-safe)
# ---------------------------------------------------------------------------


def _resolve_model_dir(pretrained_model_name_or_path, kwargs: dict) -> Path:
    raw = str(pretrained_model_name_or_path)
    sub = str(kwargs.get("subfolder") or "").strip("/")
    p = Path(raw)
    if p.is_dir():
        return (p / sub) if sub else p
    from huggingface_hub import snapshot_download

    pref = f"{sub}/" if sub else ""
    snap = snapshot_download(
        repo_id=raw,
        revision=kwargs.get("revision"),
        cache_dir=kwargs.get("cache_dir"),
        local_files_only=bool(kwargs.get("local_files_only", False)),
        token=kwargs.get("token"),
        allow_patterns=[f"{pref}config.json", f"{pref}*.safetensors*", f"{pref}*.py"],
    )
    return (Path(snap) / sub) if sub else Path(snap)


def _shard_files(root: Path, prefix: str) -> list[Path]:
    index_path = root / f"{prefix}model.safetensors.index.json"
    if index_path.is_file():
        wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(wm.values()))
        return [root / (n if (root / n).is_file() else f"{prefix}{n}") for n in shard_names]
    single = root / f"{prefix}model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(f"Missing {index_path.name} and {single.name} in {root}")
    return [single]


def _load_sharded_dict(root: Path, prefix: str) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for fp in _shard_files(root, prefix):
        with safe_open(str(fp), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in out:
                    raise ValueError(f"Duplicate key {k!r} in shards for {prefix}")
                out[k] = f.get_tensor(k)
    return out


def _build_submodel_streaming(
    sub_cfg_dict: dict,
    root: Path,
    prefix: str,
    dtype: torch.dtype,
) -> GolfoUltraForCausalLM:
    """Instantiate submodel and stream shards tensor-by-tensor via copy_() to avoid 2x host RAM spikes."""
    cfg_clean = {
        k: v
        for k, v in sub_cfg_dict.items()
        if k not in ("posthoc_buffers", "prefix_length", "prefix_sha256")
    }
    sub_cfg = GolfoUltraConfig(**cfg_clean)
    model = GolfoUltraForCausalLM(sub_cfg)
    model.init_gates()
    sd = model.state_dict()
    seen: set[str] = set()
    with torch.no_grad():
        for fp in _shard_files(root, prefix):
            with safe_open(str(fp), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k in seen:
                        raise ValueError(f"Duplicate key {k!r} in shards for {prefix}")
                    if k not in sd:
                        raise RuntimeError(f"Unexpected tensor {k!r} in {fp.name}")
                    t = f.get_tensor(k)
                    dst = sd[k]
                    if dst.shape != t.shape:
                        raise RuntimeError(f"Shape mismatch for {k!r}: {t.shape} != {dst.shape}")
                    dst.copy_(t)
                    del t
                    seen.add(k)
    missing = set(sd.keys()) - seen
    if missing:
        raise RuntimeError(f"Missing tensors in {prefix}: {sorted(missing)[:10]}")
    if dtype != torch.float32:
        for param in model.parameters():
            if param.is_floating_point():
                param.data = param.data.to(dtype=dtype)
    model.eval()
    return model


class PaolaAfinidadOfflineForCausalLM(PreTrainedModel):
    config_class = PaolaAfinidadOfflineConfig
    base_model_prefix = "paola_afinidad_offline"

    def __init__(
        self,
        config: PaolaAfinidadOfflineConfig,
        final: GolfoUltraForCausalLM | None = None,
        prev: GolfoUltraForCausalLM | None = None,
        tables: dict[str, torch.Tensor] | None = None,
        soporte: dict[str, torch.Tensor] | None = None,
    ):
        super().__init__(config)
        self.final = final
        self.prev = prev
        # Keep large integer tables out of Module._buffers so _apply() never causes GPU OOM spikes.
        object.__setattr__(self, "_tables", tables or {})
        object.__setattr__(self, "_soporte", soporte or {})

    def _tables_on_cpu(self, device: torch.device) -> bool:
        pol = self.config.posthoc_table_device
        if pol == "cpu" or device.type == "cpu":
            return True
        if pol == "device":
            return False
        # 23.60 GB total fits comfortably on >=36 GB cards (A100-40GB = 42.95e9 B);
        # on 24 GB cards, keeping tables__ (6.54 GB) on CPU leaves VRAM around ~18.6 GB.
        return device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 36 * 10**9

    def _soporte_on_cpu(self, device: torch.device) -> bool:
        pol = self.config.soporte_device
        if pol == "cpu" or device.type == "cpu":
            return True
        if pol == "device":
            return False
        # soporte.safetensors is only 1.10 GB: keep on GPU for >=20 GB cards (including 24 GB).
        return device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 20 * 10**9

    def _sync_aux_devices(self, target_device: torch.device) -> None:
        t_dev = torch.device("cpu") if self._tables_on_cpu(target_device) else target_device
        for k, v in list(self._tables.items()):
            if v.device != t_dev:
                self._tables[k] = v.to(t_dev, non_blocking=False)
        s_dev = torch.device("cpu") if self._soporte_on_cpu(target_device) else target_device
        for k, v in list(self._soporte.items()):
            if v.device != s_dev:
                self._soporte[k] = v.to(s_dev, non_blocking=False)

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse)
        if self.final is not None:
            dev = self.final.embed_tokens.weight.device
            if dev.type != "meta":
                self._sync_aux_devices(dev)
        return self

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        root = _resolve_model_dir(pretrained_model_name_or_path, kwargs)
        config = kwargs.get("config")
        if not isinstance(config, PaolaAfinidadOfflineConfig):
            config = PaolaAfinidadOfflineConfig.from_pretrained(str(root))

        req_dt = kwargs.get("torch_dtype") or kwargs.get("dtype") or torch.float32
        if isinstance(req_dt, str):
            req_dt = torch.float32 if req_dt == "auto" else getattr(torch, req_dt)

        # Stream submodels first without duplicate state dicts (~8-16 GB lower peak host RAM),
        # then load shared tables__ and soporte last. Ignore accelerate device_map during load.
        final = _build_submodel_streaming(config.final_config, root, config.final_prefix, req_dt)
        gc.collect()

        prev = None
        if config.alpha > 0.0:
            prev = _build_submodel_streaming(config.prev_config, root, config.prev_prefix, req_dt)
            gc.collect()

        tables = _load_sharded_dict(root, config.tables_prefix)
        corpus = tables.get("corpus")
        if corpus is None or corpus.dtype != torch.int16 or corpus.numel() != config.prefix_length:
            raise ValueError(f"Invalid embedded corpus: expected int16[{config.prefix_length}]")
        if len(tables) < SHARED_TABLES_MIN:
            raise ValueError(f"Incomplete shared tables__: {len(tables)} < {SHARED_TABLES_MIN}")

        soporte: dict[str, torch.Tensor] = {}
        if config.soporte_file:
            sf = root / config.soporte_file
            if not sf.is_file():
                raise FileNotFoundError(f"Missing soporte file: {sf}")
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    soporte[k] = f.get_tensor(k)

        model = cls(config, final=final, prev=prev, tables=tables, soporte=soporte)
        model.eval()
        dm = kwargs.get("device_map")
        target = dm.get("") if isinstance(dm, dict) else dm
        if target in ("auto", "balanced", "balanced_low_0", "sequential"):
            target = "cuda" if torch.cuda.is_available() else "cpu"
        if target is not None and str(target) != "cpu":
            model.to(target)
        return model

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **kwargs):
        n = int(self.config.max_position_embeddings)
        if self.training or input_ids.ndim != 2 or not (1 <= input_ids.size(1) <= n):
            raise ValueError(f"Fixed-shape evaluation expects 2D input with 1..{n} tokens")

        dev = self.final.embed_tokens.weight.device
        input_ids = input_ids.to(dev)
        self._sync_aux_devices(dev)

        length = input_ids.size(1)
        a = float(self.config.alpha)
        pen = float(self.config.pen_especiales)
        recipe = self.config.affinity
        rule = self.config.lexical_rule
        need = rule[5:] if rule.startswith("tema-") else ""
        n_pos = self._tables["position"].numel()
        bpe_pairs = self._tables["bpe_pairs"]
        width = int(self.config.posthoc_width)

        # Pre-allocate output tensor upfront: halves peak memory (no torch.cat copy) and
        # lets lm-eval --batch_size auto fail fast on OOM instead of running dozens of probe rows.
        logits = torch.empty(
            (input_ids.size(0), length, int(self.config.vocab_size)),
            dtype=torch.float32,
            device=dev,
        )
        for idx, row in enumerate(input_ids.split(1)):
            ids = F.pad(row, (0, n - length), value=1) if length < n else row
            lookup = (
                lookup_ng(self._tables, ids),
                lookup_phrase(self._tables, ids, width),
            )
            triple = affinity_mix_shared(
                self.final,
                ids,
                lookup,
                n_pos,
                bpe_pairs,
                recipe["routes"],
                bool(recipe["early"]),
            )
            raw = affinity_correct(triple[0], affinity_effects(ids, triple), recipe["coeff"])[0]
            ref = lookup[0][-1]
            del triple

            if self.prev is not None and a > 0.0:
                lp_prev = stack_shared(
                    self.prev,
                    ids,
                    self.prev.frozen(ids, "normal"),
                    lookup,
                    n_pos,
                    bpe_pairs,
                )[0]
                raw = torch.logaddexp(raw + math.log1p(-a), lp_prev + math.log(a))
                raw = raw - raw.logsumexp(-1, keepdim=True)
                del lp_prev

            del lookup
            if self._soporte and need:
                fields = lexical_evidence(ids[0], raw, ref, self._soporte, need)
            else:
                fields = {}
            q = with_lexical(ids[0], raw, fields, self._soporte, rule, pen)
            logits[idx] = q[:length] if length < n else q
            del q, raw, ref, fields

        loss = None
        if labels is not None:
            labels = labels.to(dev)
            loss = F.nll_loss(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutput(loss=loss, logits=logits)
