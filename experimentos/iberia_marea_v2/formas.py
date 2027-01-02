"""Immutable lexical attributes, derived only from the provided tokenizer."""
import unicodedata

import torch

from vocabulario import tokens


def populate(focus, tokenizer):
    bb, _ = tokens(tokenizer)
    seen = [{} for _ in range(4)]
    form, tags = [], []
    for i, raw in enumerate(bb):
        decoded = raw.decode("utf8", errors="replace")
        word = decoded.strip()
        alpha = word.isalpha()
        form.append([float(decoded[:1].isspace()), float(alpha), float(word[:1].isupper()),
                     float(word.isdecimal()), float(word.isupper()), float(word.islower()),
                     float(word.isalnum()), float("\ufffd" in decoded), float(not word),
                     float(not decoded.isascii()), min(2., len(raw)/8.), min(2., len(word)/6.)])
        s = ''.join(z for z in unicodedata.normalize("NFD", word.casefold())
                    if unicodedata.category(z) != "Mn").encode("utf-8")
        pieces = (s, s[:3] if len(s) >= 3 else b"", s[-3:] if len(s) >= 3 else b"", s[:1])
        tags.append([d.setdefault(p, len(d)+1) if p and i > 1 and "\ufffd" not in decoded else 0
                     for d, p in zip(seen, pieces)])
    focus.forms.copy_(torch.tensor(form, dtype=torch.float32))
    focus.symbol_ids.copy_(torch.tensor(tags, dtype=torch.int32))
    return focus
