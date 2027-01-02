# Tapered Language Models for Minigolfo

Run from the repository root using the baseline Python environment. The schedules
and diagnostics follow [Bayat, Behrouz & Courville](https://arxiv.org/abs/2606.23670).
The gated preset is an experimental combination of changes. Compare each preset
with its own uniform control to isolate the effect of tapering.

| Presets | Mean active MLP width | Active parameters | 6ND at 499,968,000 tokens |
| --- | ---: | ---: | ---: |
| `baseline_uniform`, `baseline_tlm` | 3,072 | 97,638,912 | 292,897,989,328,896,000 |
| `tlm_gated_16l_uniform`, `tlm_gated_16l` | 1,984 | 97,671,808 | 292,996,671,012,864,000 |
| `tlm_v2_16l_uniform`, `tlm_v2_16l` | 1,984 | 97,712,798 | 293,119,633,142,784,000 |
| `tlm_moe_16l_uniform`, `tlm_moe_16l` | 1,920 | 95,910,558 | 287,713,259,172,864,000 |

The default taper is cosine from 1.5× to 0.5×. The gated model uses an
element-wise output gate, GQA with ten query and five KV heads, and SwiGLU.
The optional `--use-x0-residual` and `--use-value-residual` blends each add
15 scalars. The default gated optimizer uses Muon at 0.003 and AdamW at
0.001 for embeddings, gates and small parameters. These are starting settings.

## Dense v2 and sparse MoE

Both use independent Q/K/V projections, document-masked Canon, additive input
residuals, sigmoid value blends and NorMuon with μP scaling. `--reverse` mirrors
the taper. `--no-canon-conv` and `--use-unet-skip` control the optional paths.
With `--ema-decay 0.99`, HF checkpoints contain averaged parameters after warmup
and the current router biases. Resume restores live parameters, optimizer and EMA.

The MoE presets store 371,161,758 parameters. Each token uses one shared and
two routed experts of width 640. The count taper goes from 24 to 8 experts,
with 256 across all layers. For a width-only experiment use the uniform control.

```bash
python -m tlm.train --preset tlm_moe_16l_uniform --moe-width-schedule cosine \
  --moe-width-start 1.5 --moe-width-end 0.5 --salida resultados/tlm/moe-width
```

Either taper alone preserves total and active parameters. Combining them
preserves active parameters and 6ND, but total storage depends on the sum
of expert count times width at each layer. The audit reports the difference
in `params_delta_vs_uniform`. The training log records pure CE in `perdida`
and the unweighted sum of the per-layer balancing losses in `aux_loss`.

## Local checks and training

```bash
python -m unittest tlm/test_tlm.py -v
python -m tlm.flops_audit
python -m tlm.train --device cpu --pasos 2 --microbatch 2 --batch 4 --no-compile
python -m tlm.train --preset tlm_gated_16l --salida resultados/tlm/gated
torchrun --nproc_per_node=4 -m tlm.train --preset baseline_tlm --salida resultados/tlm/control
```

Supply shard zero with `--data-path` or `TLM_SHARD`. The loader also checks
`datos/` in this checkout and the neighbouring `parametro-golfo` checkout before
downloading the pinned revision. It verifies the SHA-256 digest in all cases.
The trainer integration test uses a cached shard and skips if none is present.

Repeat the same command to resume. Use a fresh output directory for each recipe.
The global batch defaults to 128, giving 3,906 steps without repetition.
Cuts round to steps 391, 976, 1,953, 2,930 and 3,906 following the reference.
Short runs save all five names even when several cuts share a step.

The competition budget uses 6ND. The separate matrix counts in `flops_audit.json`
include the tied LM projection once, all linear projections, and QK and AV products
under dense, causal and document masks. The latter counts describe the allowed
pairs, independent of how each GPU kernel executes the masking.

## Evaluation

```bash
run=resultados/tlm/gated
python -m tlm.novelty "$run/ck_100" --data-path datos --output "$run/novelty.json"
lm_eval --model hf --model_args pretrained="$run/ck_100",prefix_token_id=1,trust_remote_code=True \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size 8 --output_path "$run/eval/ck_100"
python evals/bpb_heldout/tools/bpb_ponderado.py "$run/eval/ck_100"
```

Novelty uses rows [499968, 500000) of shard zero, dropping continuations before
the first EOS in each row. The CLI rejects runs that trained on those rows.
For other token batches use `measure_novelty(model, input_ids, attention_mask)`.
Undefined correlations are serialized as null.

## Modal

```bash
modal run tlm/modal_app.py::prepare_data
modal run tlm/modal_app.py::run_experiment --preset baseline_tlm --gpu-name H100
modal run tlm/modal_app.py::run_taper_sweep --gpu-name H200
modal run tlm/modal_app.py::run_full_suite --include-uniform --gpu-name H200
```

Each launch prepares the verified cache. The sweep uses 1,000 batches of 125
rows per treatment for exactly 125M tokens. The full suite uses the default
batch size. Each run scores all five checkpoints and downloads JSON results
under `resultados/tlm/`. Weights remain on the `minigolfo-tlm-vol` volume.
