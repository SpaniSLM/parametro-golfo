"""CUDA parity of a real Marea attention block on packed and dense batches."""
from pathlib import Path
import unittest
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from modeling_marea import IberiaMareaConfig, IberiaMareaForCausalLM
from flops_audit_w7 import cumulative_lengths


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda is not None
                     and torch.backends.cuda.is_flash_attention_available(),
                     "Requires FlashAttention on a CUDA training GPU")
class SegmentedAttention(unittest.TestCase):
    def test_packed(self):
        torch.manual_seed(101)
        cfg = IberiaMareaConfig(
            vocab_size=256, hidden_size=512, num_hidden_layers=4, attn_dim=384, head_dim=64,
            num_kv_heads=2, moe_experts=8, moe_topk=6, moe_expert_dim=32, moe_shared_dim=64,
            readout_layers=(1,2), backout_layer=2, value_embeds=2, lex_buckets=512,
            lex_dim=16, lex_ple_rank=16, engram_layers=(1,2), engram_buckets=512,
            engram_dim=8, morph_dim=16, morph_vocab_size=256, morph_nnz=256, mos_rank=16,
            delta_dim=32, pointer_dim=32, max_position_embeddings=1000)
        model=IberiaMareaForCausalLM(cfg).cuda().train()
        layer=model.layers[0]
        ids=np.full((8,1000),2,dtype=np.int64)
        ids[0,[0,1,2,63,511,999]]=1
        ids[3,[32,65,123,128,134]]=1
        ids[5,487]=1
        doc=torch.from_numpy((ids==1).cumsum(-1)).cuda()
        dense=(doc[:,None,:,None]==doc[:,None,None,:])
        dense &= torch.ones(1000,1000,dtype=torch.bool,device="cuda").tril()
        cu=torch.from_numpy(cumulative_lengths(ids,40)).cuda()
        z=torch.randn(8,1000,512,requires_grad=True,device="cuda")
        grad=torch.randn_like(z)
        def run(mask):
            with torch.autocast("cuda",torch.bfloat16):
                out=layer._attention(z,model.cos,model.sin,None,None,mask)[0]
            grads=torch.autograd.grad(out,(z,layer.qkv.weight),grad)
            return [out.detach(),*grads]
        a,b=run(dense),run(cu)
        for tag,lhs,rhs in zip(("forward","dx","dqkv"),a,b):
            error=float((lhs.float()-rhs.float()).norm()/lhs.float().norm().clamp_min(1.e-8))
            print(tag,"relative error",error,flush=True)
            self.assertTrue(torch.isfinite(rhs).all())
            self.assertLess(error,.035)
        with torch.no_grad():
            z[:,532:]=torch.randn_like(z[:,532:])
        changed=run(cu)[0]
        torch.testing.assert_close(b[0][:,:532],changed[:,:532],atol=0.,rtol=0.)


if __name__=="__main__":
    unittest.main(verbosity=2)
