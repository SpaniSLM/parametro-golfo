"""Verificación local en CPU con una red reducida e IDs sintéticos."""
import json
from pathlib import Path
import tempfile
import torch
from transformers import AutoModelForCausalLM
from train_w7 import (build_tokenizer_tables, ensure_tokenizer, Gen27W7ForCausalLM,
                      make_w7_config, NorMuonW7Optim, save_hf_checkpoint_w7,
                      save_snapshot, load_snapshot, audit_flops_w7)


def main():
    torch.manual_seed(101)
    from compact import CompactSpline, apply_spline_kan7
    for dtype in (torch.float32, torch.bfloat16):
        z = (torch.randn(3, 80, 160) * 2).to(dtype).requires_grad_()
        coeff = torch.randn(9, 160, requires_grad=True)
        g = torch.randn_like(z)
        a, b = apply_spline_kan7(z, coeff), CompactSpline.apply(z, coeff)
        assert torch.equal(a, b)
        ga, gb = [torch.autograd.grad(y, (z, coeff), g) for y in (a, b)]
        for old, new in zip(ga, gb):
            assert (old.float() - new.float()).norm() <= old.float().norm() * 1e-4
    tok = ensure_tokenizer(Path("resultados/ns5-path4-cache"))
    tables = build_tokenizer_tables(json.loads(tok.read_text())["model"]["vocab"])
    c = make_w7_config("alberti_v4_b_moe128g", tables["morph_vocab_size"], tables["morph_nnz"])
    c.path_group, c.moe_experts, c.moe_expert_dim = 4, 8, 32
    c.lex_buckets = c.engram_buckets = 256
    net = Gen27W7ForCausalLM(c).train()
    net.load_tokenizer_tables(tables)
    routers = [l.router for l in net.layers if l.router is not None]
    assert len(routers) == 5
    opt = NorMuonW7Optim(net, use_ademamix=True, expert_ns_iters=5)
    opt.sa_max = 5
    audit = audit_flops_w7(net, opt, 64, 1, 200, 32, "cpu")
    assert audit["parametros"]["reuso_router"] == 13 * 512 * 8
    assert audit["breakdown"]["spectral_in_optimizer"] > 0
    x = torch.randint(2, 16000, (1, 72))
    loss, _, _ = net.objective(x, x.roll(-1, 1), use_grouped_mm=False)
    loss.backward()
    assert all(r.weight.grad.norm() > 0 for r in routers)
    opt.step(100, 200)
    assert opt.sa_gamma == 5 and all(p.isfinite().all() for p in net.parameters())
    net.zero_grad(set_to_none=True)
    net.eval()
    with tempfile.TemporaryDirectory() as d, torch.no_grad():
        state = Path(d) / 'state.pt'
        save_snapshot(state, 101, 30, net, None, opt)
        expected = torch.rand(3)
        assert load_snapshot(state, net, None, opt, "cpu") == (101, 30)
        assert torch.equal(expected, torch.rand(3))
        ck = Path(d) / "ck_010"
        save_hf_checkpoint_w7(net, net.state_dict(), tok, ck)
        y = net(x).logits
        model = AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True, local_files_only=True)
        assert len([l for l in model.layers if l.router is not None]) == 5
        torch.testing.assert_close(y, model(x).logits, rtol=0, atol=1e-6)
        x[:, 50:] = 3
        torch.testing.assert_close(y[:, :50], model(x).logits[:, :50], rtol=0, atol=1e-6)
        torch.testing.assert_close(y.logsumexp(-1), torch.zeros_like(y[..., 0]), rtol=0, atol=3e-6)
    print("OK routers, optimizador, auditoría, reanudación, HF y causalidad")


if __name__ == "__main__":
    main()
