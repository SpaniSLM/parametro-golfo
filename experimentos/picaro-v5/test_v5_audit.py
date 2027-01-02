"""Unit test (PR #149 causality, batch independence, logsumexp) + full-scale FLOPs audit for Picaro V5."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flops_audit_v5 import audit_flops_v5
from modeling_picaro_v5 import PicaroV5Config, PicaroV5ForCausalLM, build_tokenizer_tables, make_v5_config
from optim_picaro_v5 import PicaroV5Optim


def main() -> None:
    torch.manual_seed(0)
    cases = [
        ("A0_baseline", dict(), dict()),
        (
            "A1_head_attn_pack",
            dict(
                use_fp32_head_hygiene=True,
                use_attn_sinks=True,
                use_ssmax=True,
                use_ple_to_v=True,
                use_sgfb=True,
                use_bov=True,
                use_mem_mosaic=True,
            ),
            dict(),
        ),
        (
            "A2_parglu_polar",
            dict(ffn_act="parglu"),
            dict(use_polar_trunk=True, normuon_mlp_only=True, full_q_ortho=True),
        ),
        (
            "A3_clb_xielu",
            dict(use_clean_clb=True, clb_streams=2, ffn_act="xielu", use_fp32_head_hygiene=True),
            dict(),
        ),
    ]

    for name, m_kw, o_kw in cases:
        cfg = PicaroV5Config(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=4,
            attn_dim=64,
            head_dim=32,
            num_kv_heads=2,
            moe_experts=8,
            moe_topk=2,
            moe_expert_dim=32,
            moe_shared_dim=64,
            value_embeds=2,
            lex_tables=10,
            lex_buckets=128,
            lex_dim=16,
            lex_ple_rank=16,
            engram_layers=(1, 2),
            engram_buckets=64,
            engram_dim=8,
            morph_dim=16,
            morph_vocab_size=128,
            morph_nnz=256,
            mos_rank=16,
            delta_dim=32,
            pointer_dim=32,
            readout_layers=(1, 2),
            backout_layer=2,
            max_position_embeddings=32,
            **m_kw,
        )
        net = PicaroV5ForCausalLM(cfg).cuda().train()
        net.morph_indices.copy_(torch.randint(0, 128, (256,), device="cuda"))
        net.morph_offsets.copy_(torch.arange(257, device="cuda"))
        net.morph_tok_ids.copy_(torch.arange(256, device="cuda"))
        net.morph_inv_cnt.fill_(1.0)

        opt = PicaroV5Optim(net, batch=4, use_ademamix=True, **o_kw)
        ids = torch.randint(2, 256, (2, 16), device="cuda")
        y = torch.randint(2, 256, (2, 16), device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            loss, _tok_nll, loads = net.objective(ids, y, use_grouped_mm=True)
        loss.backward()
        opt.step(0, 100)
        net.apply_router_bias_update(loads, 0.005)
        assert torch.isfinite(loss), f"{name}: non-finite loss!"

        net.eval()
        with torch.no_grad():
            x1 = torch.randint(2, 256, (1, 16), device="cuda")
            x1_mut = x1.clone()
            x1_mut[0, 10:] = (x1_mut[0, 10:] + 7) % 254 + 2
            l_orig = net(x1).logits
            l_mut = net(x1_mut).logits
            fut_diff = (l_orig[:, :10] - l_mut[:, :10]).abs().max().item()
            lse_err = l_orig.logsumexp(dim=-1).abs().max().item()
            x2 = torch.randint(2, 256, (1, 16), device="cuda")
            l_b = net(torch.cat([x1, x2], dim=0)).logits
            batch_diff = (l_b[:1] - l_orig).abs().max().item()
        print(
            f"PASS {name:18s}: loss={loss.item():.4f} fut_diff={fut_diff:.2e} "
            f"batch_diff={batch_diff:.2e} lse_err={lse_err:.2e}",
            flush=True,
        )
        assert fut_diff < 1e-5 and batch_diff < 1e-4 and lse_err < 1e-4

    tok_json = json.loads(Path("tokenizer/spanislm-16k-baseline/tokenizer.json").read_text(encoding="utf-8"))
    tbls = build_tokenizer_tables(tok_json["model"]["vocab"])
    for name, m_kw, o_kw in cases:
        cfg = make_v5_config("picaro_v5_moe128", morph_vocab_size=tbls["morph_vocab_size"], morph_nnz=tbls["morph_nnz"])
        for k, v in m_kw.items():
            setattr(cfg, k, v)
        net = PicaroV5ForCausalLM(cfg).cuda().train()
        net.load_tokenizer_tables(tbls)
        opt = PicaroV5Optim(net, batch=64, use_ademamix=True, **o_kw)
        b = audit_flops_v5(net, opt, batch=64, micro=16, steps=11900, seq_len=1000, device="cuda", use_ema=True)
        act_m = b["parametros"]["activos"] / 1e6
        tot_m = b["parametros"]["totales"] / 1e6
        f6 = b["flops_6nd_active"] / 1e15
        fext = b["flops_extended_causal"] / 1e15
        fopt = b["breakdown"]["optimizer"] / 1e15
        print(f"AUDIT {name:18s}: act={act_m:.2f}M tot={tot_m:.2f}M 6ND={f6:.2f}PF EXT={fext:.2f}PF OPT={fopt:.2f}PF", flush=True)
        del net, opt
        torch.cuda.empty_cache()

    # Quick 10-step compiled speed & VRAM benchmark on A0_baseline (micro=16)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = make_v5_config("picaro_v5_moe128", morph_vocab_size=tbls["morph_vocab_size"], morph_nnz=tbls["morph_nnz"])
    net = PicaroV5ForCausalLM(cfg).cuda().train()
    net.load_tokenizer_tables(tbls)
    opt = PicaroV5Optim(net, batch=64, use_ademamix=True)
    obj_fn = torch.compile(net.objective, dynamic=False)
    ids = torch.randint(2, 16384, (16, 1000), device="cuda")
    y = torch.randint(2, 16384, (16, 1000), device="cuda")
    z_t = torch.tensor(1.0, device="cuda")
    d0 = torch.tensor(0.08, device="cuda")
    d1 = torch.tensor(0.02, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for it in range(5):
        if it == 2:
            torch.cuda.synchronize()
            t0 = time.monotonic()
        net.zero_grad(set_to_none=True)
        for _ in range(4):
            with torch.autocast("cuda", torch.bfloat16):
                loss, _, _ = obj_fn(ids, y, z_loss_scale=z_t, lex_drop=d0, engram_drop=d0, resid_drop=d1, routed_drop=d1, use_grouped_mm=True)
            (loss * 0.25).backward()
        opt.step(it, 11900)
    torch.cuda.synchronize()
    sec_per_step = (time.monotonic() - t0) / 3.0
    vram_gb = torch.cuda.max_memory_allocated() / (1 << 30)
    print(f"SPEED A0_baseline (B=64 micro=16 compiled): {sec_per_step:.2f} s/step ({64000/sec_per_step/1e3:.1f}k tok/s), VRAM={vram_gb:.2f} GiB, 11900 steps={11900*sec_per_step/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
