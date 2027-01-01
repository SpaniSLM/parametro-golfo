import copy
import unittest
import torch
from .train import shards, update_stage, BretemaConfig, BretemaLM, VARIANTS


class Stages(unittest.TestCase):
    def test_schedule(self):
        for step in (0, 2499, 2500, 6249, 6250, 12499, 12500, 24999, 25000, 37499):
            for world in (1, 2, 4):
                parts = [range(s.start,s.stop,s.step) for rank in range(world)
                         for s in shards(step,rank,world)]
                self.assertEqual(len(parts),4)
                self.assertEqual([len(x) for x in parts],[10]*4)
                self.assertEqual(sorted(i for p in parts for i in p),list(range(40*(step%12500),40*(step%12500)+40)))
        with self.assertRaises(ValueError):
            shards(0,0,3)

    def test_stages(self):
        stages = []
        for start,end,world in [(0,2500,1),(2500,6250,2),(6250,25000,4)]:
            stages = update_stage(stages,start,end,world,3600,8.)
        self.assertEqual(sum(t['segundos']*t['gpus'] for t in stages)/3600,7)
        with self.assertRaises(ValueError):
            update_stage(stages,6250,25000,4,0,0)

    def test_gradients(self):
        torch.manual_seed(101)
        ids = torch.randint(2,128,(40,12))
        for n in {v[0] for v in VARIANTS.values()}:
            base = BretemaLM(BretemaConfig(width=32,heads=2,layers=2,mlp=64,
                lexical=8,buckets=[64,32,16],vocab_size=128,pointer=8,experts=n,expert_width=16))
            results = []
            for world in (1,2,4):
                counts = torch.zeros(2,n)
                gradients = []
                for rank in range(world):
                    net = copy.deepcopy(base)
                    parts = shards(0,rank,world)
                    for sl in parts:
                        loss = net(ids[sl,:-1], labels=ids[sl,1:],row_weights=torch.ones(10))
                        ((loss+.005*sum(m.routes.balance for m in net.blocks))/len(parts)).backward()
                        counts += torch.stack([m.routes.counts for m in net.blocks])
                    gradients.append(torch.cat([p.grad.flatten() for p in net.parameters()]))
                self.assertTrue((counts.sum(1)==880).all())
                results.append((torch.stack(gradients).mean(0),counts))
            for result in results[1:]:
                torch.testing.assert_close(results[0],result,rtol=1e-5,atol=1e-6)

    def test_views(self):
        from .modeling_bretema import lexical_view
        ids = torch.arange(80).view(2,40)
        a,b,c = [lexical_view(ids,i) for i in range(3)]
        self.assertTrue(a.all(-1).logical_not().any())
        self.assertTrue(torch.equal(a.flip(-1),b))
        self.assertTrue((a.all(-1) | c.all(-1)).all())
        self.assertTrue((a.sum(-1) >= 1).all())
        self.assertTrue(torch.equal(c[:,:20],lexical_view(ids[:,:20],2)))
        net = BretemaLM(BretemaConfig(width=32,heads=2,layers=2,mlp=64,
            lexical=8,buckets=[64,32],vocab_size=128,pointer=8,double_pair=True))
        net.eval()
        ref = net(ids).logits
        net.lexical_pass = 1
        torch.testing.assert_close(net(ids).logits,ref)
        net.train()
        self.assertFalse(torch.equal(net(ids).logits,ref))

    def test_budget(self):
        from .train import initialize, audit, STEPS, checkpoints, batch_rows
        with torch.device("meta"):
            for name in VARIANTS:
                info=audit(initialize(101,name),STEPS)
                self.assertEqual(info["tokens"],749_600_000)
                self.assertEqual(list(checkpoints(STEPS)),[1874,4685,9370,14055,18740])
                self.assertEqual(batch_rows(STEPS-1),slice(249560,249600))
                self.assertLess(max(info["flops_6nd"],info["flops_matriciales"]),3*10**17)

    def test_trust(self):
        from .modeling_bretema import trust_history
        x=torch.tensor([[1,4,2,4,1,2,3,2],[4,2,3,1,3,2,1,2]])
        a,b=[torch.randn(2,8,7).softmax(-1) for _ in range(2)]
        y=trust_history(x,a,b)
        torch.testing.assert_close(y.sum(-1),torch.ones(2,8))
        for t in range(1,9):
            torch.testing.assert_close(y[:,:t],trust_history(x[:,:t],a[:,:t],b[:,:t]))
        for i in range(len(x)):
            logodds=0.
            for j in range(x.size(1)):
                if x[i,j]==1:
                    logodds=0.
                elif j:
                    tok=x[i,j]
                    logodds+=.5*float((b[i,j-1,tok]/a[i,j-1,tok]).log())
                w=torch.tensor(logodds).sigmoid()
                torch.testing.assert_close(y[i,j],w*b[i,j]+(1-w)*a[i,j])
