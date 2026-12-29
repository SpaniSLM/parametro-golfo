# SPDX-License-Identifier: Apache-2.0
"""Pruebas CPU sin corpus y sin acceso a red."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

from .modeling_innovation import Innovation
from .optim import Polar
from .reference import Book, refresh_step
from .train import (
    CUTS,
    SHAPE,
    STEPS,
    TOKEN_SHA,
    TOKENIZER,
    budget,
    checkpoint,
    rate,
    refresh,
    restore,
    save_hf,
    sha,
    update,
)

SMALL = {**SHAPE, "width": 32, "heads": 2, "mlp": 128, "layers": 2}
ROWS = np.array(
    [[7, 3, 7, 3, 7, 5, 7, 4, 7, 5, 1, 7, 3, 7, 2], [8, 3, 8, 3, 8, 3, 8, 3, 1, 9, 7, 5, 7, 3, 2]],
    dtype=np.uint16,
)


def pair():
    net = Innovation(SMALL, "full")
    return net, Polar(net, "cpu")


class BatanTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)

    def test_budget(self):
        with torch.device("meta"):
            net = Innovation(SHAPE, "full")
            opt = Polar(net, "cpu")
        self.assertEqual(net.locations, [3, 7])
        self.assertEqual(net.r, opt.tile)
        cost = budget(net, opt)
        self.assertEqual(cost["parametros"], 97639680)
        self.assertEqual(cost["elementos_safetensors"], 99261696)
        self.assertEqual(cost["tokens"], 499968000)
        self.assertEqual(cost["subtotal"], 295613899723505664)
        self.assertLess(cost["subtotal"], 3 * 10**17)
        self.assertEqual(list(CUTS), [781, 1953, 3906, 5859, 7812])
        self.assertEqual(refresh_step(STEPS - 1), 7680)
        self.assertEqual(rate(0), rate(1))
        self.assertAlmostEqual(rate(STEPS - 1), 0.00006)

    def test_reference(self):
        book = Book()
        book.advance(ROWS, 1)
        ref = book.reference()
        self.assertEqual(book.uni.sum(), 14)
        np.testing.assert_array_equal(ref["ids"][7, :2], [3, 5])
        self.assertAlmostEqual(ref["mass"][7, 0], 2 / 15)
        pi = ref["rest"][7] * ref["u"]
        np.add.at(pi, ref["ids"][7], ref["mass"][7])
        logits = ref["logu"].copy()
        np.add.at(logits, ref["ids"][7], ref["lift"][7])
        np.testing.assert_allclose(np.exp(logits) / np.exp(logits).sum(), pi)
        net, _ = pair()
        net.install(ref)
        net.center()
        z = torch.nn.functional.layer_norm(net.emb.weight.detach(), (net.dim,)).double()
        torch.testing.assert_close(net.mu[7], (torch.from_numpy(pi) @ z).float(), atol=2e-6, rtol=2e-6)

    def test_causality(self):
        net, _ = pair()
        refresh(net, Book(), ROWS, 1, 1)
        net.center()
        x = torch.tensor(ROWS.astype("int64"))
        changed = x.clone()
        changed[:, 8:] = 99
        torch.testing.assert_close(net(x)[:, :8], net(changed)[:, :8])
        err, _ = net.innovation(x, net.emb(x))
        self.assertEqual(err[0, [0, 10, 11]].abs().max().item(), 0)

    def test_resume(self):
        rows = np.tile(ROWS, (4, 1))
        a, opt = pair()
        book = Book()
        for i in range(3):
            refresh(a, book, rows, i, 2)
            update(a, opt, ROWS, 1, i, "cpu")
        cfg = {"shape": SMALL}
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            checkpoint(a, opt, out, cfg, 3, 2.0, 1024)
            b, other = pair()
            self.assertRaises(ValueError, restore, b, other, out, {})
            self.assertEqual(restore(b, other, out, cfg), (3, 2.0, 1024))
        replay = Book()
        for i in (3, 4):
            for net, optimizer, hist in ((a, opt, book), (b, other, replay)):
                refresh(net, hist, rows, i, 2)
                update(net, optimizer, ROWS, 1, i, "cpu")
        for key, tensor in a.state_dict().items():
            torch.testing.assert_close(tensor, b.state_dict()[key], atol=0, rtol=0)

    def test_hf(self):
        self.assertEqual(sha(TOKENIZER), TOKEN_SHA)
        net, opt = pair()
        refresh(net, Book(), ROWS, 1, 1)
        update(net, opt, ROWS, 1, STEPS - 1, "cpu")
        net.center()
        x = torch.tensor(ROWS.astype("int64"))
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "ck_100"
            save_hf(net, SMALL, folder)
            self.assertEqual(sha(folder / "tokenizer.json"), TOKEN_SHA)
            with safe_open(folder / "model.safetensors", framework="pt") as f:
                keys = f.keys()
                count = sum(f.get_tensor(k).numel() for k in keys)
            self.assertEqual(count, budget(net, opt)["elementos_safetensors"])
            hf = AutoModelForCausalLM.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
            out = hf(input_ids=x).logits
            torch.testing.assert_close(net(x), out)
            pad = torch.nn.functional.pad(x, (2, 0), value=1)
            mask = torch.nn.functional.pad(torch.ones_like(x), (2, 0))
            torch.testing.assert_close(out, hf(input_ids=pad, attention_mask=mask).logits[:, 2:])


if __name__ == "__main__":
    unittest.main()
