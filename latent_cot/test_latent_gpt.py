"""Comprehensive CPU unit & regression tests for LatentCoTGPT v3."""
from __future__ import annotations

import copy
import shutil
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from latent_cot.audit import audit_config
from latent_cot.configuration_latent_gpt import LatentGPTConfig
from latent_cot.modeling_latent_gpt import LatentGPTForCausalLM
from latent_cot.recipes import RECIPES
from latent_cot.train import NorMuonBackboneOptimizer


def _small_cfg(**overrides) -> LatentGPTConfig:
    kw = dict(
        vocab_size=128,
        hidden_size=64,
        num_prelude_layers=1,
        num_core_layers=2,
        num_coda_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        max_position_embeddings=64,
        max_latent_steps=2,
        target_latent_rates=[0.60, 0.20],
        max_slots_per_row=[18, 8],
        latent_attn_mode="causal_all",
        rope_thought_offset=0,
        router_mode="gain",
        k0_dropout_prob=0.10,
        probe_rows=1,
    )
    kw.update(overrides)
    return LatentGPTConfig(**kw)


def test_backbone_init_isolation():
    """Adding/removing latent modules MUST NOT shift the backbone RNG stream."""
    torch.manual_seed(101)
    c0 = _small_cfg(max_latent_steps=0, target_latent_rates=[], max_slots_per_row=[], probe_rows=0, k0_dropout_prob=0.0)
    m0 = LatentGPTForCausalLM(c0)

    torch.manual_seed(101)
    c2 = _small_cfg(max_latent_steps=2, target_latent_rates=[0.60, 0.20], max_slots_per_row=[18, 8])
    m2 = LatentGPTForCausalLM(c2)

    assert torch.equal(m0.emb.weight, m2.emb.weight), "emb.weight shifted!"
    assert torch.equal(m0.blocks[0].q_proj.weight, m2.blocks[0].q_proj.weight), "block 0 shifted!"
    print("[PASS] backbone RNG init isolation (emb & q_proj bit-identical across K=0 vs K=2)")


def test_strict_eval_causality_and_prefix_equivalence():
    torch.manual_seed(42)
    configs = [
        ("dense_control", dict(num_prelude_layers=4, num_core_layers=0, num_coda_layers=0, max_latent_steps=0, target_latent_rates=[], max_slots_per_row=[], probe_rows=0)),
        ("dense_latent", dict(max_latent_steps=2, target_latent_rates=[1.0, 1.0], max_slots_per_row=[0, 0])),
        ("sparse_gain", dict(router_mode="gain")),
        ("sparse_uncertainty", dict(router_mode="uncertainty")),
        ("sparse_random", dict(router_mode="random")),
        ("no_cross_pos_kv", dict(eval_disable_cross_pos_latent_kv=True)),
        ("rope_offset_1", dict(rope_thought_offset=1)),
    ]
    for name, overrides in configs:
        cfg = _small_cfg(**overrides)
        model = LatentGPTForCausalLM(cfg).eval()
        x1 = torch.randint(0, 128, (2, 24))
        x2 = x1.clone()
        cut = 13
        x2[:, cut + 1 :] = (x2[:, cut + 1 :] + 7) % 128

        with torch.no_grad():
            y1 = model(x1).logits
            y2 = model(x2).logits
            y_pref = model(x1[:, : cut + 1]).logits

        diff = (y1[:, : cut + 1] - y2[:, : cut + 1]).abs().max().item()
        diff_pref = (y1[:, : cut + 1] - y_pref).abs().max().item()
        assert diff < 1e-5, f"Eval causality violation in {name}: {diff}"
        assert diff_pref < 1e-5, f"Eval prefix violation in {name}: {diff_pref}"
        print(f"[PASS] eval causality + prefix: {name:18s} (diff={diff:.2e}, pref={diff_pref:.2e})")


def test_training_mode_causality_regression():
    """In train() mode with identical RNG, perturbing future tokens MUST NOT alter prefix decisions/logits."""
    for name, router_mode, exp_p in [
        ("train_gain_exp0", "gain", 0.0),
        ("train_gain_exp02", "gain", 0.2),
        ("train_unc_exp02", "uncertainty", 0.2),
        ("train_random_exp1", "random", 1.0),
    ]:
        torch.manual_seed(77)
        cfg = _small_cfg(router_mode=router_mode)
        m1 = LatentGPTForCausalLM(cfg).train()
        m2 = copy.deepcopy(m1).train()
        m1.set_explore_prob(exp_p)
        m2.set_explore_prob(exp_p)

        x1 = torch.randint(0, 128, (4, 24))
        y1 = torch.randint(0, 128, (4, 24))
        x2 = x1.clone()
        y2 = y1.clone()
        cut = 13
        x2[:, cut + 1 :] = (x2[:, cut + 1 :] + 5) % 128
        y2[:, cut + 1 :] = (y2[:, cut + 1 :] + 3) % 128

        rng_state = torch.get_rng_state()
        o1 = m1(x1, labels=y1, pre_aligned_labels=True, return_latent_stats=True)
        st1 = m1._last_stats["steps_taken"][:, : cut + 1].clone()

        torch.set_rng_state(rng_state)
        o2 = m2(x2, labels=y2, pre_aligned_labels=True, return_latent_stats=True)
        st2 = m2._last_stats["steps_taken"][:, : cut + 1].clone()

        changed = int((st1 != st2).sum().item())
        diff = (o1.logits[:, : cut + 1] - o2.logits[:, : cut + 1]).abs().max().item()
        assert changed == 0, f"Training decision leak in {name}: {changed}"
        assert diff < 1e-5, f"Training logit leak in {name}: {diff}"
        assert torch.equal(m1.tau, m2.tau)
        print(f"[PASS] training-mode causality: {name:18s} (changed={changed}, diff={diff:.2e})")


def test_gradient_isolation_and_normuon_multistep():
    """Verify router loss never touches backbone, LM loss never touches router, and NorMuon trains cleanly."""
    torch.manual_seed(123)
    cfg = _small_cfg(router_mode="gain", probe_rows=2, k0_dropout_prob=0.25)
    model = LatentGPTForCausalLM(cfg).train()
    model.set_explore_prob(1.0)

    x = torch.randint(0, 128, (4, 32))
    y = torch.randint(0, 128, (4, 32))
    out = model(x, labels=y, pre_aligned_labels=True)

    # 1. Router loss alone -> ONLY router_proj gets gradients!
    model.zero_grad(set_to_none=True)
    model._last_router_loss.backward(retain_graph=True)
    for p in model.backbone_parameters():
        assert p.grad is None or p.grad.abs().max().item() == 0.0
    assert any(p.grad is not None and p.grad.abs().max().item() > 0 for p in model.router_parameters())

    # 2. LM loss alone -> ONLY backbone gets gradients!
    model.zero_grad(set_to_none=True)
    out.loss.backward()
    for p in model.router_parameters():
        assert p.grad is None or p.grad.abs().max().item() == 0.0
    print("[PASS] strict gradient isolation (backbone <-> router 100% disjoint)")

    # 3. Full multi-step NorMuon + decoupled router training
    opt_b = NorMuonBackboneOptimizer(model, peak_muon=0.012)
    opt_r = torch.optim.AdamW(model.router_parameters(), lr=0.005, weight_decay=0.01)
    init_w = [p.detach().clone() for p in model.router_parameters()]

    for step in range(8):
        model.set_explore_prob(1.0 if step < 4 else 0.1)
        model.clear_pending_controllers()
        opt_b.zero_grad()
        opt_r.zero_grad(set_to_none=True)
        xb = torch.randint(0, 128, (4, 32))
        yb = torch.randint(0, 128, (4, 32))
        o = model(xb, labels=yb, pre_aligned_labels=True)
        (o.loss + model._last_router_loss).backward()
        if step == 7:
            missing = [
                n for n, p in model.named_parameters()
                if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().max().item() == 0.0
            ]
            assert not missing, f"Missing/zero grad params: {missing}"
        torch.nn.utils.clip_grad_norm_(model.backbone_parameters(), 1.0)
        opt_b.step(scale=1.0, momentum=0.90)
        torch.nn.utils.clip_grad_norm_(model.router_parameters(), 1.0)
        opt_r.step()
        model.step_controllers()

    cos_move = [
        round(float(torch.nn.functional.cosine_similarity(p.detach().reshape(1, -1), w0.reshape(1, -1)).item()), 3)
        for p, w0 in zip(model.router_parameters(), init_w)
    ]
    assert all(c < 0.90 for c in cos_move), f"Router stayed frozen! cos={cos_move}"
    print(f"[PASS] NorMuon multi-step + router freedom (8 steps => cos_init={cos_move}, tau={[round(v, 3) for v in model.tau.tolist()]})")


def test_hf_save_reload_and_regressions():
    torch.manual_seed(99)
    cfg = _small_cfg(router_mode="gain")
    cfg.auto_map = {
        "AutoConfig": "configuration_latent_gpt.LatentGPTConfig",
        "AutoModelForCausalLM": "modeling_latent_gpt.LatentGPTForCausalLM",
    }
    m = LatentGPTForCausalLM(cfg).eval()
    x = torch.randint(0, 128, (2, 20))
    with torch.no_grad():
        ref = m(x, return_latent_stats=True).logits
        masks = [t.clone() for t in m._last_stats["active_masks"]]
        counts_norm = list(m._last_stats["step_counts"])

        # Exact mask replay under no_cross_pos_kv
        m.config.eval_disable_cross_pos_latent_kv = True
        _ = m(x, return_latent_stats=True, forced_active_masks=masks)
        assert list(m._last_stats["step_counts"]) == counts_norm
        assert all(torch.equal(a, b) for a, b in zip(masks, m._last_stats["active_masks"]))
        m.config.eval_disable_cross_pos_latent_kv = False

    here = Path(__file__).parent
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        m.save_pretrained(out_dir)
        shutil.copy2(here / "configuration_latent_gpt.py", out_dir / "configuration_latent_gpt.py")
        shutil.copy2(here / "modeling_latent_gpt.py", out_dir / "modeling_latent_gpt.py")
        reloaded = AutoModelForCausalLM.from_pretrained(out_dir, trust_remote_code=True).eval()
        with torch.no_grad():
            got = reloaded(x).logits
        assert (ref - got).abs().max().item() < 1e-6

    from latent_cot.diagnose import load_exam_docs
    assert sum(len(v) for v in load_exam_docs().values()) == 600
    print("[PASS] HF trust_remote_code round-trip, mask replay, and real exam loader")


def test_recipe_flop_audits():
    for name, cfg in RECIPES.items():
        rep = audit_config(cfg, batch=32)
        assert rep["under_limit_6nd"], f"{name} 6ND > 3e17"
        assert rep["under_limit_exact"], f"{name} exact_total > 3e17: {rep['flops_exact_total']}"
        print(
            f"[PASS] audit {name:24s} | layout={rep['layers_layout']} | uniq={rep['params_unique']/1e6:5.2f}M "
            f"| max_exec={rep['params_exec_total']/1e6:5.2f}M | steps={rep['steps']} (tok={rep['tokens']/1e6:.1f}M) "
            f"| 6ND={rep['flops_6nd_exec']/1e17:.3f}e17 | EXACT={rep['flops_exact_total']/1e17:.3f}e17"
        )


if __name__ == "__main__":
    test_backbone_init_isolation()
    test_strict_eval_causality_and_prefix_equivalence()
    test_training_mode_causality_regression()
    test_gradient_isolation_and_normuon_multistep()
    test_hf_save_reload_and_regressions()
    test_recipe_flop_audits()
    print("\nALL V3 TESTS PASSED!")
