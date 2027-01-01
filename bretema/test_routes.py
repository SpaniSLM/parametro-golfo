import unittest
import torch
from .modeling_bretema import Routes, BretemaConfig, BretemaLM
from . import test_model


class Routed(test_model.ModelTest):
    def setUp(self):
        super().setUp()
        self.model = BretemaLM(BretemaConfig(width=32, heads=2, layers=2, mlp=64,
            lexical=8,buckets=[64,32,16],vocab_size=128,pointer=8,experts=4,expert_width=16))

    def test_reference(self):
        m=Routes(12,8,5)
        m.offset[0]=-100.
        x=torch.randn(2,7,12,requires_grad=True)
        y=m(x)
        scores=m.selector(x)
        ids=(scores+m.offset).topk(2,dim=-1).indices
        weights=2*scores.gather(-1,ids).softmax(-1)
        gates=torch.zeros_like(scores).scatter(-1,ids,weights)
        ref=sum(out(up(x).relu().square())*gates[...,i,None]
                for i,(up,out) in enumerate(zip(m.inputs,m.outputs)))
        torch.testing.assert_close(y,ref)
        params=[x,*m.parameters()]
        for a,b in zip(torch.autograd.grad(y.sum(),params),torch.autograd.grad(ref.sum(),params)):
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
        self.assertEqual(m.counts.sum().item(),28)
        self.assertEqual(m.counts[0].item(),0)

    def test_no_batch_effect(self):
        self.model.eval()
        y=self.model(self.ids).logits
        z=self.model(self.ids[:1]).logits
        torch.testing.assert_close(y[:1],z,rtol=2e-5,atol=2e-5)
