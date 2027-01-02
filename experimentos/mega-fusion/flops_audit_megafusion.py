"""Conservative Minigolfo ledger for the entire five-cut Mega-Fusion NS5 run."""

from __future__ import annotations

import json

from recipe import BATCH, CUTS, EPOCHS, SPLITS, WINDOW

CAP = 300_000_000_000_000_000
# The published submission (#255) declares 299411184023320000 FLOPs.
# Round up to the next thousandth of a PFLOP before charging our work.
INHERITED = 299_412_000_000_000_000
NEURAL_PARAMETERS = 714_224_790
GATE_PARAMETERS = 4_744
CONFIDENCE_PARAMETERS = 664_653
ACTIVE_BASE = 65_169_054
# br_index, br_edges, br_bpe, br_flags. Read only at inference.
PHRASE_BUFFERS = 495_375_439 + 6_422_737 + 16_384 * (2_048 + 3)
# One MoME read uses three 8-vectors. The dual banks use four of eight
# pairs of 8x16 and 16x8 matrices. Count all other weights as active.
ACTIVE_HEAD = CONFIDENCE_PARAMETERS - (16_384 * 5 - 3) * 8 - 4 * (8 * 16 + 16 * 8)
# B=1 features. Charge full dense attention and up to 63 unused slots per
# expert in each packed FP32 GEMM, including both linear transformations.
DENSE_ATTN = 4 * 18 * 384 * WINDOW
PADDED_EXPERT = 4 * 18 * 128 * 63 * 512 * 160 // WINDOW + 1
# Reserve a further ~44M/token for the lookup features, vocabulary projections,
# nonlinearities, suffixes, pointer operations and other non-standard work.
FROZEN_PER_TOKEN = 250_000_000
# Includes the head's forward, WY triangular systems, backward and AdamW.
FIT_PER_TOKEN = 2_000_000


def ledger() -> dict:
    by_cut = {}
    seen_rows = 0
    for cut in CUTS:
        tables, first, end, seen = SPLITS[cut]
        if not (0 < tables <= first < end <= seen <= 500_000):
            raise ValueError(f"{cut} uses invalid row ranges")
        rows = end - first
        seen_rows += rows
        by_cut[cut] = {
            "tables": [0, tables],
            "features": [first, end],
            "distinct_limit": seen,
            "steps": EPOCHS * ((rows + BATCH - 1) // BATCH),
            "frozen_forward": rows * WINDOW * FROZEN_PER_TOKEN,
            "confidence_fit": rows * WINDOW * EPOCHS * FIT_PER_TOKEN,
            "interpolation": 3 * NEURAL_PARAMETERS if cut == "ck_100" else 0,
        }
    reserve = FROZEN_PER_TOKEN - (2 * ACTIVE_BASE + DENSE_ATTN + PADDED_EXPERT)
    total = INHERITED + sum(
        item["frozen_forward"] + item["confidence_fit"] + item["interpolation"] for item in by_cut.values()
    )
    if reserve <= 0 or total > CAP:
        raise ValueError("The fixed recipe would exceed the reserved compute")
    return {
        "cap": CAP,
        "inherited_ceiling": INHERITED,
        "cuts": by_cut,
        "flops_ceiling": total,
        "remaining": CAP - total,
        "frozen_extra_reserve_per_token": reserve,
        "fit_epochs": EPOCHS,
        "neural_params_including_gates": NEURAL_PARAMETERS + GATE_PARAMETERS + CONFIDENCE_PARAMETERS,
        "active_params": ACTIVE_BASE + ACTIVE_HEAD,
        "trainable_params": CONFIDENCE_PARAMETERS,
        "count_buffers_final": 600_084_378,
        "phrase_buffers_final": PHRASE_BUFFERS,
        "other_persistent_buffers": 599_131,
        "safetensors_elements_final": NEURAL_PARAMETERS
        + GATE_PARAMETERS
        + CONFIDENCE_PARAMETERS
        + PHRASE_BUFFERS
        + 600_084_378
        + 599_131,
        "inherited_rows": 767_042,
        "new_feature_rows": seen_rows,
        "rows_including_extraction": 767_042 + seen_rows,
        "cached_row_passes": EPOCHS * seen_rows,
        "distinct_rows": 500_000,
        "repeated_rows_including_extraction": 267_042 + seen_rows,
        "tokens_including_cached_passes": (767_042 + seen_rows * (1 + EPOCHS)) * WINDOW,
    }


if __name__ == "__main__":
    print(json.dumps(ledger(), indent=2))
