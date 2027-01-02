"""Verify split experts, EMA folding, local HF reload and exact step-keyed restart."""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from check_quijote6 import sample, small
from train import (ClockOptimizer, SEED, TOKEN_SHA, VOCAB, Quijote6, advance, attach,
                   export_hf, restore, save_state, sha256, split_experts, verify_plan)
from q5_data import Resident, vocabulary


def check():
    torch.set_num_threads(1)
    budget = verify_plan()
    print("Verified FLOPs and cuts:", budget["total_flops"], budget["checkpoints"])
    keys, sizes = vocabulary()
    corpus = np.tile(sample().numpy().astype("<u2"), (3, 1))
    data = Resident(corpus, np.arange(6) % 4, np.zeros(6, bool), sizes, 2, "cpu")

    def fresh():
        torch.manual_seed(SEED)
        net = Quijote6(small("echo", VOCAB))
        split_experts(net)
        torch.manual_seed(SEED + 1)
        attach(net)
        net.keys.copy_(keys)
        opt = ClockOptimizer(net, 2)
        return net, opt, {k: v.detach().clone() for k, v in net.named_parameters()}

    net, opt, ema = fresh()
    for i in range(2):
        advance(net, opt, ema, data, i, 3, batch=2)
    assert not torch.equal(net.tokens.weight, ema["tokens.weight"])
    assert not torch.equal(net.bclr.proj.weight, ema["bclr.proj.weight"])
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp)/"checkpoint_v7_test"
        state = Path(tmp)/"resume.pt"
        save_state(state, net, opt, ema, 2, .5, hashlib.sha256(corpus[:4]).hexdigest())
        export_hf(net, ema, checkpoint, {"updates": 2})
        assert net.training and sha256(checkpoint/"tokenizer.json") == TOKEN_SHA
        meta = json.loads((checkpoint/"meta.json").read_bytes())
        assert meta["pesos_sha256"] == sha256(checkpoint/"model.safetensors")
        model = AutoModelForCausalLM.from_pretrained(checkpoint, trust_remote_code=True,
                                                     local_files_only=True).eval()
        tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        assert model.config.topk == 4 and model.config.shared_dim == 64
        assert model.layers[0].expand.shape == (8, 32, 64) and model.layers[0].up.out_features == 64
        assert all(not k.startswith("bclr.") for k in model.state_dict())
        with torch.no_grad():
            net.eval()
            for text in ("Mañana por la mañana", "Llengua i col·legi", "A Coruña", "Egun on!"):
                ids = torch.tensor([[1, *tok.encode(text), 1, 287, 138, 225, 287, 138, 224]])
                reference = torch.func.functional_call(net, ema, (ids,)).logits
                result = model(ids).logits
                torch.testing.assert_close(result, reference, rtol=2e-6, atol=4e-6)
                torch.testing.assert_close(result[:, :-3], model(ids[:, :-3]).logits, rtol=2e-6, atol=4e-6)
                changed = ids.clone()
                changed[:, :-7] = 3
                torch.testing.assert_close(result[:, -7:], model(changed).logits[:, -7:], rtol=2e-6, atol=4e-6)
            net.train()
        # Release the memory-mapped safetensors file before deleting the directory on Windows.
        del model
        print("Offline HF reload: folded EMA, shared width, context and EOS verified")
        resumed = fresh()
        assert restore(state, *resumed, corpus, batch=2) == (2, .5, None)
        advance(net, opt, ema, data, 2, 3, batch=2)
        advance(*resumed, data, 2, 3, batch=2)
        torch.testing.assert_close(net.state_dict(), resumed[0].state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(ema, resumed[2], rtol=0, atol=0)
        print("Restart and uninterrupted update agree exactly, including after export")


if __name__ == "__main__":
    check()
