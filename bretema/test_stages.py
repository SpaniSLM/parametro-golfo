import copy
import unittest
import torch
from .train import shards, update_stage, BretemaConfig, BretemaLM, VARIANTS


class Stages(unittest.TestCase):
    def test_schedule(self):
        for step in (0, 2499, 2500, 6249, 6250, 24999):
            for world in (1, 2, 4):
                parts = [range(s.start,s.stop,s.step) for rank in range(world)
                         for s in shards(step,rank,world)]
                self.assertEqual(len(parts),4)
                self.assertEqual([len(x) for x in parts],[5]*4)
                self.assertEqual(sorted(i for p in parts for i in p),list(range(20*step,20*step+20)))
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
        ids = torch.randint(2,128,(20,12))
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
                        loss = net(ids[sl,:-1], labels=ids[sl,1:],row_weights=torch.ones(5))
                        ((loss+.005*sum(m.routes.balance for m in net.blocks))/len(parts)).backward()
                        counts += torch.stack([m.routes.counts for m in net.blocks])
                    gradients.append(torch.cat([p.grad.flatten() for p in net.parameters()]))
                self.assertTrue((counts.sum(1)==440).all())
                results.append((torch.stack(gradients).mean(0),counts))
            for result in results[1:]:
                torch.testing.assert_close(results[0],result,rtol=1e-5,atol=1e-6)
