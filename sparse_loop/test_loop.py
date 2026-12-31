"""Pruebas rápidas en CPU con una versión pequeña y el mismo forward."""
import tempfile
import unittest
import torch
from transformers import AutoModelForCausalLM
from pathlib import Path
from train import config, budget, CUTS, restore, save_state
from modeling_cauce import CauceLM
from optim import Optim


def tiny(route):
    c = config(route); c.expert_dim=16
    c.vocab_size, c.hidden_size, c.head_dim = 64, 32, 8
    c.intermediate_size, c.pairs, c.pointer = 48, 128, 8
    torch.manual_seed(101)
    return CauceLM(c)


class Check(unittest.TestCase):
    def test_orders(self):
        x = torch.tensor([[1,2,2,3,7,1,6,9,5,4,6,2]])
        a = tiny("sub")
        b = tiny("block")
        for p,q in zip(a.parameters(),b.parameters(),strict=True):
            self.assertTrue(torch.equal(p,q))
        for route, seq in [("sub","012323454567"),("block","012345234567"),
                           ("conditioned","012323454567"),("shared","012323454567")]:
            m = tiny(route)
            calls = []
            for i, layer in enumerate(m.layers):
                layer.register_forward_hook(lambda *_, i=i: calls.append(i))
            y = m(x).logits
            self.assertEqual(calls, [int(k,16) for k in seq])
            torch.testing.assert_close(y[:,:7],m(x[:,:7]).logits,atol=2e-5,rtol=2e-5)
            loss = m.objective(x[:,:-1], x[:,1:])
            torch.testing.assert_close(loss-.01*m.balance,m(x,labels=x).loss,atol=2e-5,rtol=2e-5)
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
            self.assertTrue(all(l.qkv.weight.grad.norm() > 0 for l in m.layers))
            Optim(m,25).step(0,20000)
        self.assertGreater((a(x).logits-b(x).logits).abs().max().item(), 1e-7)

    def test_condition(self):
        x = torch.tensor([[1,4,6,2,4,8,2,9,3,1,4,2]])
        a,b = tiny("sub"),tiny("conditioned")
        for k,t in a.state_dict().items():
            self.assertTrue(torch.equal(t,b.state_dict()[k]))
        self.assertTrue(torch.equal(a(x).logits,b(x).logits))
        b.objective(x[:,:-1], x[:,1:]).backward()
        self.assertTrue(torch.isfinite(b.lambdas.grad).all() and (b.lambdas.grad!=0).all())
        with torch.no_grad():
            b.lambdas.fill_(2.)
            b.capture=True
            y=b(x).logits
            self.assertEqual(len(b.paired),4)
            self.assertTrue(all(not p.requires_grad for p,q in b.paired.values()))
            torch.testing.assert_close(y[:,:7],b(x[:,:7]).logits,atol=2e-5,rtol=2e-5)
        with torch.device("meta"):
            m=CauceLM(config("conditioned"))
        result=budget(m,Optim(m,25))
        self.assertEqual(result["parametros"],109305588)
        self.assertEqual(result["activos"],93579948)
        self.assertLess(result["flops"],3*10**17)

    def test_split(self):
        x=torch.tensor([[1,2,4,6,8,2,9,1]])
        for route,indices in [("deep",[4,5]),("early",[2,3])]:
            m=tiny(route)
            self.assertEqual([i for i,l in enumerate(m.layers) if hasattr(l.sparse,"extra")],indices)
            torch.testing.assert_close(m(x).logits,tiny("sub")(x).logits,rtol=0,atol=0)
            m.objective(x[:,:-1],x[:,1:]).backward()
            for i in indices:
                s=m.layers[i].sparse
                for a,b in zip(s.bank.parameters(),s.extra.parameters()):
                    self.assertNotEqual(a.data_ptr(),b.data_ptr())
                for bank in (s.bank,s.extra):
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in bank.parameters()))
            with torch.device("meta"):
                full=CauceLM(config(route))
            result=budget(full,Optim(full,25))
            print(route,result)
            self.assertEqual(result["parametros"],130277104)
            self.assertEqual(result["activos"],93579944)

    def test_budget(self):
        self.assertEqual(list(CUTS), [2000,5000,10000,15000,20000])
        for route in ("sub","block","shared"):
            with torch.device("meta"):
                model = CauceLM(config(route))
            result = budget(model, Optim(model,25))
            self.assertEqual(result["parametros"],109264624 if route=="shared" else 109305584)
            self.assertEqual(result["activos"],93579944)
            self.assertEqual(result["flops"],284433121919040000 if route=="shared" else 284433124376640000)

    def test_resume(self):
        def new():
            m = tiny("deep")
            return m, Optim(m,25), {k:v.clone() for k,v in m.state_dict().items()}

        def step(m, opt, ema, i):
            x = torch.tensor([[1,4,2,2,4,6,6,7]])
            m.zero_grad(set_to_none=True)
            m.objective(x[:,:-1], x[:,1:]).backward()
            opt.step(i,20000)
            torch._foreach_lerp_(list(ema.values()),list(m.state_dict().values()),1/(i+1))

        m,o,e = new()
        step(m,o,e,0)
        with tempfile.TemporaryDirectory() as t:
            save_state(Path(t),dict(cfg={},step=1,elapsed=1.,model=m.state_dict(),ema=e,
                adam=o.adam.state_dict(),muon=o.buffers,rows=o.rows,history=[],cpu_rng=torch.get_rng_state(),gpu_rng=None))
            step(m,o,e,1)
            b,z,f = new()
            self.assertEqual(restore(Path(t),{},b,f,z)[0],1)
            step(b,z,f,1)
            for k,v in m.state_dict().items():
                self.assertTrue(torch.equal(v,b.state_dict()[k]) and torch.equal(e[k],f[k]))

    def test_export(self):
        m = tiny("deep").eval()
        x = torch.tensor([[1,4,8,2,8]])
        with tempfile.TemporaryDirectory() as d:
            m.save_pretrained(d)
            reload = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            self.assertEqual(reload.config.execution_order,m.config.execution_order)
            torch.testing.assert_close(m(x).logits,reload(x).logits)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
