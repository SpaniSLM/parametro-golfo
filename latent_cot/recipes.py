"""Iso-FLOP v3 recipes: Adaptive Horizontal-Latent Core + Dense Coda vs Matched Dense Control.

Every recipe stays strictly <= 2.93e17 FLOPs on full 500M Minigolfo tokens under BOTH
6ND accounting AND full conservative exact accounting (including rectangular latent attention,
detached coda probes, and 5-step NorMuon Newton-Schulz orthogonalization!).
"""
from __future__ import annotations

from .configuration_latent_gpt import LatentGPTConfig

RECIPES: dict[str, LatentGPTConfig] = {
    # 1. Matched modern dense control (12 dense layers, 0 latent steps, exact same GQA/SwiGLU/RMSNorm/NorMuon)
    #    79.84M unique & executed params -> 2.395e17 (6ND) / ~2.80e17 (exact incl. attn + Muon).
    "v3_dense_12L_muon": LatentGPTConfig(
        hidden_size=768,
        num_prelude_layers=12,
        num_core_layers=0,
        num_coda_layers=0,
        num_attention_heads=12,
        num_key_value_heads=6,
        intermediate_size=1664,
        max_latent_steps=0,
        target_latent_rates=[],
        max_slots_per_row=[],
        router_mode="random",
        k0_dropout_prob=0.0,
        probe_rows=0,
    ),
    # 2. Primary Star Candidate: 2 Prelude + 4 Shared Adaptive Horizontal-Latent Core + 2 Dense Coda
    #    57.45M unique params (28% fewer than dense control!) -> 8L (38%) / 12L (50%) / 16L (12%) eff depth!
    #    Worst-case padded exec = 77.78M -> 2.333e17 (6ND) / <= 2.90e17 (exact incl. rect attn + probes + Muon).
    "v3_adaptive_gain": LatentGPTConfig(
        hidden_size=768,
        num_prelude_layers=2,
        num_core_layers=4,
        num_coda_layers=2,
        num_attention_heads=12,
        num_key_value_heads=6,
        intermediate_size=1664,
        max_latent_steps=2,
        target_latent_rates=[0.60, 0.11],
        max_slots_per_row=[640, 128],
        latent_attn_mode="causal_all",
        rope_thought_offset=0,
        router_mode="gain",
        router_init_std=0.01,
        k0_dropout_prob=0.10,
        probe_rows=2,
    ),
    # 3. Routing ablation: identical 2+4x(adaptive)+2 architecture with uncertainty router
    "v3_adaptive_uncertainty": LatentGPTConfig(
        hidden_size=768,
        num_prelude_layers=2,
        num_core_layers=4,
        num_coda_layers=2,
        num_attention_heads=12,
        num_key_value_heads=6,
        intermediate_size=1664,
        max_latent_steps=2,
        target_latent_rates=[0.60, 0.11],
        max_slots_per_row=[640, 128],
        latent_attn_mode="causal_all",
        rope_thought_offset=0,
        router_mode="uncertainty",
        router_init_std=0.01,
        k0_dropout_prob=0.10,
        probe_rows=2,
    ),
    # 4. Random routing control on identical 2+4x(adaptive)+2 architecture
    "v3_adaptive_random": LatentGPTConfig(
        hidden_size=768,
        num_prelude_layers=2,
        num_core_layers=4,
        num_coda_layers=2,
        num_attention_heads=12,
        num_key_value_heads=6,
        intermediate_size=1664,
        max_latent_steps=2,
        target_latent_rates=[0.60, 0.11],
        max_slots_per_row=[640, 128],
        latent_attn_mode="causal_all",
        rope_thought_offset=0,
        router_mode="random",
        router_init_std=0.01,
        k0_dropout_prob=0.10,
        probe_rows=0,
    ),
    # 5. Full 500M Minigolfo recipe: same proven 2+4+2 architecture as v3_adaptive_gain,
    #    with slightly higher step-2 exposure ([0.56, 0.15], caps [608, 160]) and 8% K=0 dropout.
    #    57.44M unique / 75.64M max exec -> 2.269e17 (6ND) / 2.897e17 (EXACT incl. 3.5x SDPA + Muon)!
    "v3_adaptive_gain_full": LatentGPTConfig(
        hidden_size=768,
        num_prelude_layers=2,
        num_core_layers=4,
        num_coda_layers=2,
        num_attention_heads=12,
        num_key_value_heads=6,
        intermediate_size=1664,
        max_latent_steps=2,
        target_latent_rates=[0.56, 0.15],
        max_slots_per_row=[608, 160],
        latent_attn_mode="causal_all",
        rope_thought_offset=0,
        router_mode="gain",
        router_init_std=0.01,
        k0_dropout_prob=0.08,
        probe_rows=2,
    ),
}
