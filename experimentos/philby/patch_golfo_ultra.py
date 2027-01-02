"""Deterministic patcher for #364 ck_100/modeling_golfo_ultra.py.

Removes all network/dataset download code (restore_prefix / hf_hub_download),
removes global auto-class side-effects, and adds the minimal hooks needed by
PaolaAfinidadOfflineForCausalLM (wide tuple routes + expose=True in gates).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

EXPECTED_BASE_SHA256 = "ad9a287fdbdb5d414207c46d7d5c4e07e7ea8b149e25487468c19b76f23b1772"

FORBIDDEN_PATTERNS = (
    r"\bhf_hub_download\b",
    r"\brestore_prefix\b",
    r"\bmkdtemp\b",
    r"\bos\.symlink\b",
    r"\bcached_file\b",
    r"parametro-golfo-train",
    r"\bsnapshot_download\b",
)


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    n = src.count(old)
    if n != 1:
        raise ValueError(f"Expected 1 occurrence for {label}, found {n}")
    return src.replace(old, new, 1)


def patch_modeling_golfo_ultra(raw_bytes: bytes, verify_sha: bool = True) -> bytes:
    if verify_sha:
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest != EXPECTED_BASE_SHA256:
            raise ValueError(
                f"Unexpected modeling_golfo_ultra.py SHA-256: {digest} != {EXPECTED_BASE_SHA256}"
            )

    s = raw_bytes.decode("utf-8")

    # 1. Support tuple routes (count, gain) in route_pick() (#371 FranciscoAndreo)
    s = _replace_once(
        s,
        "    scores = logits.sigmoid()\n    selection = (logits if raw else scores) + bias",
        "    scores = logits.sigmoid()\n    selection = (logits if raw else scores) + bias\n"
        "    if isinstance(route, tuple):\n"
        "        count, gain = route[:2]\n"
        "        idx = selection.topk(count, dim=-1, sorted=False).indices\n"
        "        w = scores.gather(1, idx)\n"
        "        return scores, idx, (w / w.sum(-1, keepdim=True).clamp_min(1e-6)) * gain",
        "route_pick tuple support",
    )

    # 2. Expose mixture shares in ConcordanceExact.forward() (#371)
    s = _replace_once(
        s,
        "copy: torch.Tensor, lookup: tuple) -> torch.Tensor:",
        "copy: torch.Tensor, lookup: tuple, expose: bool = False):",
        "ConcordanceExact.forward signature",
    )
    s = _replace_once(
        s,
        "        return p.view_as(lp).clamp_min(1e-35).log()",
        "        lp_ng = p.view_as(lp).clamp_min(1e-35).log()\n"
        "        return (lp_ng, net.view(lp.shape[:-1])) if expose else lp_ng",
        "ConcordanceExact.forward return",
    )

    # 3. Expose phrase_share in Gate.forward() (#371)
    s = _replace_once(
        s,
        "    def forward(self, lp: torch.Tensor, pack: tuple) -> torch.Tensor:",
        "    def forward(self, lp: torch.Tensor, pack: tuple, expose: bool = False):",
        "Gate.forward signature",
    )
    s = _replace_once(
        s,
        "        return p.clamp_min(1e-35).log()",
        "        safe = p.clamp_min(1e-35)\n"
        "        if expose:\n"
        "            return safe.log(), (1.0 - core * (1.0 - w) / safe).clamp_(0.0, 1.0)\n"
        "        return safe.log()",
        "Gate.forward return",
    )

    # 4. Fail-closed retrieve(): remove restore_prefix() call completely
    s = _replace_once(
        s,
        '        if "corpus" not in self._buffers:\n'
        "            prefix = restore_prefix(self.config.prefix_length, self.config.prefix_sha256)\n"
        '            self.register_buffer("corpus", prefix.to(self.position.device), persistent=False)\n',
        '        if "corpus" not in self._buffers:\n'
        '            raise RuntimeError("Missing embedded corpus buffer; offline package required.")\n',
        "retrieve fail-closed",
    )

    # 5. Remove register_for_auto_class side effects (wrapper registers via auto_map)
    s = _replace_once(
        s,
        'GolfoUltraConfig.register_for_auto_class()\n',
        "",
        "GolfoUltraConfig.register_for_auto_class",
    )
    s = _replace_once(
        s,
        'GolfoUltraForCausalLM.register_for_auto_class("AutoModelForCausalLM")\n',
        "",
        "GolfoUltraForCausalLM.register_for_auto_class",
    )

    # 6. Strip def restore_prefix(...) completely to EOF
    marker = "\ndef restore_prefix("
    idx = s.find(marker)
    if idx == -1:
        raise ValueError("Could not locate def restore_prefix(")
    s = s[:idx].rstrip() + "\n"

    header = (
        "# UltraGolfo-v9 (ikergarcia1996, Apache-2.0), Paola-Conjunta (pablosanchezcontento-afk),\n"
        "# wide-route/expose hooks (FranciscoAndreo, #371), offline fail-closed patch (xoelrdgz).\n"
    )
    code = header + s

    # Static verification: syntax + zero forbidden patterns
    compile(code, "modeling_golfo_ultra.py", "exec")
    for pat in FORBIDDEN_PATTERNS:
        if re.search(pat, code):
            raise RuntimeError(f"Forbidden pattern {pat!r} remained in patched modeling_golfo_ultra.py")

    return code.encode("utf-8")


if __name__ == "__main__":
    import sys

    src_path = Path(sys.argv[1])
    dst_path = Path(sys.argv[2])
    out = patch_modeling_golfo_ultra(src_path.read_bytes())
    dst_path.write_bytes(out)
    print(f"Patched {src_path} -> {dst_path} ({len(out)} bytes, SHA256={hashlib.sha256(out).hexdigest()[:16]}...)")
