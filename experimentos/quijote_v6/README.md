# Quijote V6 Echo

Echo keeps the official BPE stream intact and learns where to read it at a
second resolution. A 128-channel residual between layers 9 and 10 attends
to selected token states. The other path processes every token. The result
is one prediction at each of the 1,000 positions, including positions between
anchors.

[run.json](run.json) records the seed-101 model, compute breakdown, training
prefixes and SHA-256 digests of the five original FP32 EMA exports. The
[formal submission](../../leaderboard/README.md) carries the evaluations.

## Reproduce from the repository root

Use Linux, Python 3.12 and a single H100 80 GB. The training kernels need
SM90, native `grouped_mm` and variable-length FlashAttention. The exported
[HF model](quijote6.py) and its [backbone](quijote5.py) use ordinary PyTorch.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
Q=experimentos/quijote_v6
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r "$Q/requirements.txt"
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python "$Q/train.py" --plan
python "$Q/check_quijote6.py"
```

The last two commands work offline on CPU. The checks cover prefix
causality, EOS and batch isolation, gradients, matrix FLOPs, compact and
masked attention, exact restart and a small Echo EMA round trip. Add
`--hopper` to check the native kernels. The training command also runs
the GPU checks before initializing the model.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
RUN=resultados/quijote-v6-eco-s101
python "$Q/train.py" --micro 64 --out "$RUN"
python evals/bpb_heldout/tools/evaluar_ejecucion.py "$RUN" --salida "$RUN/examen" \
  --device cuda:0 --batch-size 4 --model-args-extra trust_remote_code=True,dtype=float32
```

Use a fresh output directory. To stop early, add `--steps N` to training;
to continue, omit `--steps` and add `--resume` with the same configuration.
The schedule always uses the full horizon. All five exports were evaluated
after training with the [pinned evaluator](https://github.com/cervanteslabs/parametro-golfo/tree/04fe666a7e6da3d09d16ed24a5031b6695d56711/evals/bpb_heldout),
v1.2, 600 documents, EOS prefix ID 1, context 1,000 and FP32. The model
returns log probabilities in `logits`. Use unpadded sequences. The training
log includes EOS targets and is not an exam score.

## How Echo selects anchors

Project the current state to 128 channels and split it into left and right
halves. The boundary probability at `i` starts at
`(1 - cosine(left[i-1], right[i])) / 2`. Look up previous occurrences of
the **observed** predecessor token in this document:

- If any earlier continuation equals the current token, add 0.125.
- If all earlier continuations differ, subtract 0.125.
- Without an earlier continuation, leave the probability alone.

Clamp the result to [0, 1] and select values strictly above 0.5. Row starts
and EOS always start an anchor. Neither the next token nor the eventual
length of the segment enters this decision. Two attention heads read
anchors causally with RoPE at their original positions. At each position
the latest available anchor updates the residual through a channel gate.
The training path packs anchors by document; the HF implementation masks
non-anchor keys and gathers the corresponding results. A straight-through
gradient and a `0.03 * mean((anchor_fraction_per_row - 0.5)**2)` penalty
train the selection rule. Inference uses no auxiliary loss.

The full path has 18 layers of width 512, GQA 6/3 with 64-channel heads,
32 routed experts (top-2) plus a shared expert, all 512-wide with squared
ReLU. Eight lexical lookups use official IDs, canonical forms and affixes.
Each layer receives a rank-32 hint. A learned gate combines generation,
a copy pointer with abstention and earlier continuations of matching
suffixes up to length 16. Both retrieval paths reset at EOS.

## Data and compute

Read only the first shard of the [fixed corpus](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285)
in order. Each row has 1,001 token IDs, giving 1,000 targets. The first
500,000 rows are followed by rows 0 through 293,727 again. The wrap occurs
inside update 3,907, without skipping the last 32 rows or restarting the
optimizer. Prefix digests cover the ordered rows as little-endian `uint16`.

| Export | Step | Targets | Repeated rows |
|---|---:|---:|---:|
| `ck_010` | 621 | 79,488,000 | 0 |
| `ck_025` | 1,551 | 198,528,000 | 0 |
| `ck_050` | 3,101 | 396,928,000 | 0 |
| `ck_075` | 4,651 | 595,328,000 | 95,328 |
| `ck_100` | 6,201 | 793,728,000 | 293,728 |

Each update processes 128 rows in two BF16 microbatches. From the first
step the router bias uses factors 2/7/7/7 for ES/CA/GL/EU, while dispatch
and the auxiliary loss count physical assignments. The lexical gates have
dropout 0.10, the block increment has dropout 0.03 and the lexical table
has weight decay 0.03. Dropout is seeded by absolute update. The optimizer
uses batched NorMuon (five Newton–Schulz steps, three for routed expert
matrices) and AdamW. EMA covers all parameters; the exports include the
current router bias buffers.

Of 541,516,537 trainable parameters, 57,097,273 count as active per token.
Subtract the 30 unselected experts per layer and unused lexical entries,
counting one row per lookup. Count the token embedding and vocabulary head
in full. [q6_budget.py](q6_budget.py) extends [q5_budget.py](q5_budget.py):

- Take the larger of active `6ND` and the operation estimate. Include
  active matrices, causal attention and its recomputation, softmax,
  pointer, Canon, routing, lexical indices, dropout, elementwise work,
  EMA, AdamW and NorMuon on **all** expert matrices. Charge Echo projections
  at full resolution, full square anchor attention and the observed-pair
  matrix, even where packing saves work.
- Add 54,034,432,000 FLOPs per update for copy, suffix retrieval and
  vocabulary reductions. These are analytical estimates, not device counters.
- 47,231,931,177,027 FLOPs/update × 6,201 = 292,885,205,228,744,427.
  The planning cap is 292,897,989,328,896,000, below the 3 × 10¹⁷ limit.

The run took 3,908.29 seconds of net training at 203,088 targets/s,
excluding setup, snapshots, exports and evaluation. Peak allocated memory
was 47.52 GiB. The release isolates the fixed recipe and translates inherited
code into English. `run.json` retains the model source hashes from before
this packaging. GPU reductions can vary across runs.

## Attribution

The model, optimizer and training utilities derive from ArthurOstapenko's
[Pícaro](https://github.com/ArthurOstapenko/parametro-golfo/tree/b42cb26496d2ceb914bff5284b5f1b9d731e8392/experimentos/picaro)
(`model_frontier.py`, `optim_frontier.py`, `train_frontier.py`, Apache-2.0)
via Quijote V4 and [V5](https://github.com/CarlosMartinD/parametro-golfo/tree/99c8361253fc43de2675dc95d9ce5b6043f4ba1d/experimentos/quijote_v5).
Quijote changes the expert layout, optimizer batching, kernels, lexical
features, suffix retrieval, hierarchy, recovery and export.

- Sukjun Hwang, Brandon Wang and Albert Gu, [Dynamic Chunking for End-to-End
  Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955), §3.3,
  and [H-Net](https://github.com/goombalab/hnet/tree/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2)
  (MIT): inspiration for boundaries over BPE. Echo is an independent single
  residual implementation with an observed-transition prior and causal hold.
- [Pícaro V3](https://github.com/cervanteslabs/parametro-golfo/pull/170)
  informed depth and repeat regularization. Iznardo's
  [Alberti V3](https://github.com/cervanteslabs/parametro-golfo/pull/159)
  informed language balancing; [Machado](https://github.com/cervanteslabs/parametro-golfo/pull/131)
  informed ByteLevel inversion and per-layer lexical features.
- EduardGilM's [Cauce Léxico](https://github.com/cervanteslabs/parametro-golfo/pull/48)
  and rubenfb23's [Brétema](https://github.com/cervanteslabs/parametro-golfo/pull/75)
  and [v2.1](https://github.com/cervanteslabs/parametro-golfo/pull/77):
  lexical pairs, causal copy and continuations.
- Keller Jordan and contributors' [Muon](https://github.com/KellerJordan/Muon),
  maarcoscuesta18's [NorMuon V4](https://github.com/cervanteslabs/parametro-golfo/pull/67)
  and [Cauce-MoE](https://github.com/cervanteslabs/parametro-golfo/pull/108):
  matrix optimization and dispatch. [Pícaro V2](https://github.com/cervanteslabs/parametro-golfo/pull/111)
  informed dual balancing. hsilvosa's [Engram-MoE](https://github.com/cervanteslabs/parametro-golfo/pull/124)
  provided a Hopper engineering reference.
- rubenfb23 provided the training corpus; CervantesLabs provides the
  [tokenizer](../../tokenizer/spanislm-16k-baseline) and
  [evaluation](../../evals/bpb_heldout). All trainable parameters were
  initialized from scratch.
