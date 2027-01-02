"""Verify the bundled tokenizer and exact prefix invariance of saved weights."""

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

b = PreTrainedTokenizerFast(
    tokenizer_file="tokenizer/spanislm-16k-baseline/tokenizer.json"
)
for p in sys.argv[1:]:
    a = AutoTokenizer.from_pretrained(p)
    assert a.get_vocab() == b.get_vocab()
    print(p, "vocabulary matches", len(a))
    model = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True).eval()
    with torch.no_grad():
        ids = torch.tensor([[1, 42, 37, 42, 1, 77, 8, 7, 9, 47]])
        ref = model(ids).logits
        for k in range(1, ids.size(1)):
            z = ids.clone()
            z[:, k] = 1 if z[:, k] != 1 else 77
            assert torch.equal(model(z).logits[:, :k], ref[:, :k])
        print("strict causality OK")
