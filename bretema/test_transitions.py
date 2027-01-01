import tempfile
import unittest

import numpy as np
import torch

from .modeling_bretema import BretemaConfig, BretemaLM
from .transitions import TransitionBank


class TransitionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.bank = TransitionBank(12)
        cfg = BretemaConfig(width=32, heads=2, layers=2, mlp=64, lexical=8,
                            buckets=[64, 32, 16], vocab_size=128, pointer=8,
                            transition_bits=self.bank.bits)
        self.model = BretemaLM(cfg).eval()
        self.x = torch.arange(5, 18).reshape(1,-1)
        self.bank.update(self.x.numpy())
        self.model.transitions.copy_(self.bank.table)

    def test_longest_prefix(self):
        p = torch.full((1,13,128), 1/128.)
        q = self.model.recall(self.x,p)
        torch.testing.assert_close(q[:,:2],p[:,:2])
        for i in range(2,12):
            self.assertEqual(q[0,i].argmax().item(),i+6)
        self.assertGreater(q[0,11,17],q[0,7,13])
        torch.testing.assert_close(q.sum(-1), torch.ones(1,13))
        x = self.x.clone()
        x[:,9] = 1
        torch.testing.assert_close(self.model.recall(x,p)[:,9:12],p[:,9:12])

    def test_order_and_repeat(self):
        x = np.array([[5,6,7,8],[5,6,7,9]],dtype=np.int64)
        self.bank.update(x)
        self.model.transitions.copy_(self.bank.table)
        p = torch.full((1,3,128),1/128.)
        a = self.model.recall(self.x[:,:3],p)
        self.assertEqual(a[0,2].argmax().item(),9)
        self.bank.update(x[-1:])
        self.model.transitions.copy_(self.bank.table)
        b = self.model.recall(self.x[:,:3],p)
        self.assertGreater(b[0,2,9],a[0,2,9])

    def test_independence(self):
        state = self.model.transitions.clone()
        full = self.model(self.x).logits
        for n in range(1,13):
            batch = torch.cat([self.x[:,:n].flip(1),self.x[:,:n]],0)
            torch.testing.assert_close(self.model(batch).logits[1:],full[:,:n],
                                       rtol=2e-5,atol=2e-5)
        torch.testing.assert_close(state, self.model.transitions)
        with tempfile.TemporaryDirectory() as tmp:
            self.model.save_pretrained(tmp)
            other = BretemaLM.from_pretrained(tmp)
            torch.testing.assert_close(other(self.x).logits,full)
