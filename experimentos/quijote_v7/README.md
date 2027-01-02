# Quijote V7

Quijote V7 learns a spelling-based correction to each input embedding. It
trains a small byte CNN alongside the language model, then folds the CNN
into the input table. The exported model reads the same BPE IDs as the
baseline. Neither tokenization nor the length of the sequence changes.

[Run manifest](run.json) · [Training](train.py) · [Input and routing](q7_training.py) · [HF model](quijote7.py)

## What changed from V6 Echo

**Input.** Invert the official ByteLevel alphabet to get the bytes of each
vocabulary item. Decoding items as individual UTF-8 strings would lose
information: in the NFD sequences `te\u0301` and `te\u0300`, the accent spans
two IDs. The full sequences are `[287, 138, 225]` and `[287, 138, 224]`.
Only the vocabulary table goes through this inversion. The corpus stays
in its original order, with its original targets.

The training-only BCLR branch embeds bytes into 64 channels and applies
parallel 1D convolutions of width 3, 5 and 7 (16, 32 and 16 output channels).
Concatenate, apply GELU, mix with a width-3 convolution and apply GELU
again. Four padding positions between pieces cover the maximum receptive
radius of 3 + 1. Average the valid positions of each piece and project the
result to 512 channels. Add that vector to the learned input embedding.

The CNN and the input table each have their own exponential moving average
(EMA). At export, compute `E_ema[id] + CNN_ema(bytes[id])` once for each
ordinary ID. Leave BOS and EOS alone. This is different from averaging a
sequence of already composed tables. The output head is untied. The 81,984
CNN parameters are absent from all five inference checkpoints.

**Routing.** Initialize the V6 backbone at seed 101, then split each of its
32 routed feed-forward networks into two halves along the hidden axis.
The new router copies the original rows into even slots and initializes
the other rows independently. Each token selects four out of 64 experts.
The routed width stays at `4 × 256 = 2 × 512`, and the shared expert
keeps all 512 channels. This changes which channels can work together and
reduces the cost of the matrix optimizer. The CNN uses a separate seed
(102). No trained V6 parameters are loaded.

**Context and output.** All tokens pass through 18 layers of width 512
with six query heads, three KV heads, causal document attention, width-4
Canon filters, symmetric skips and squared ReLU. Eight lexical lookups use
token IDs, canonical forms and affixes. A rank-32 projection supplies
per-layer features. Lexical and residual dropout rates are 0.10 and 0.03.

After layer 9, [Echo](quijote6.py) attends causally between selected
anchors in 128 channels and returns the latest available anchor through
a gated residual. If the **observed** pair ending at position `i` has
already occurred in this document, add 0.125 to the learned boundary
probability. Subtract 0.125 if its predecessor has only had other
continuations. Otherwise leave the probability alone. Clip to [0, 1],
threshold above 0.5 and force a boundary at row starts and EOS. No
decision reads the target at `i+1`.

The [readout](quijote5.py) mixes vocabulary probabilities, a 64-dimensional
copy pointer with abstention and exact suffix retrieval within the document.
A previous match of length `L` (up to 16 tokens) and distance `d` gets weight
`4**L / sqrt(1+d/8)` for its already observed continuation. HF `logits`
are log probabilities. Use unpadded inputs of at most 1,000 tokens.

## Selection and training

The `64_smooth` recipe was selected on development before the full run.
The pilots used 128 rows per language from the final 20,000 rows of the
first shard, outside all pilot training prefixes. Development BPB includes
EOS loss and uses ES/CA/GL/EU weights 0.4/0.2/0.2/0.2. It is not the held-out
score. The full run later traversed all 500,000 rows, including those
development rows. Neither the separate reserve nor the official examination
was used to select the recipe.

- In four short architecture pilots at one compute ceiling, adding BCLR
  to the 64-expert model changed development EMA BPB from 1.342024 to
  1.339996. With 32 experts it changed 1.362803 to 1.361346. The fine
  experts allowed more rows at this ceiling. At exactly 32,768 rows the
  average effect of splitting the experts was inconclusive.
- A second study compared batches 64 and 128 and two cooldowns on 80,000
  fresh rows and a diagnostic replay of their first 48,000 rows. With EMA
  decay matched per row, batch 64 reduced final development BPB by 0.018755
  on average. Its smooth and clamped variants scored 1.176103 and 1.176199.
  The difference between curves was unresolved. Only the recipe was carried
  forward; training started over from scratch.

The full run uses 64 rows per update in one microbatch. AdamW peaks are
0.007 for tokens, 0.006 for lexical tables, 0.0014 for other weights and
0.008 for the rest. The lexical group has decay 0.03. NorMuon peaks at
0.016 with three Newton–Schulz iterations on routed experts and five on
the other matrices. Clip the global gradient norm at 1. Warm up over 4,096
rows, then decay by `0.005 + 0.995 * (1 - sqrt(p))` as `p` traverses the
last 40% of training. Update the EMA with `max(1/step, 0.002)`.

Training loss weights ramp by language and source over the first 55% of
updates. The router bias counts assignments with language factors 2/7/7/7;
the auxiliary loss uses physical counts in groups of 16 rows. The bias
step starts at 0.005 and fades from 80% to 90% of the run. The data wrap
resets neither the optimizer nor the schedule.

## Data and compute

Use the [first shard](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285/data)
only. Each 1,001-ID row supplies 1,000 input/target pairs. After row 500,000,
step 7,813 continues with the first 32 rows. The full run repeats the first
292,000 rows in order: 792,000,000 targets in 12,375 updates. Checksums cover
the shard, tokenizer, initialization, lexical keys and consumed prefixes.

The training model has 541,893,433 parameters. After folding it has
541,811,449, of which 57,392,185 are counted as active per token. This
counts the full token and output tables, one row per lexical lookup,
the shared expert and four routed experts per layer. BCLR runs once per
microbatch over the vocabulary and is charged separately.

```
cap  = 6 * 97,638,912 * 499,968,000 = 292,897,989,328,896,000
step = max(6 * active * 64,000, sum(operation estimates)) + 27,017,216,000
     = 23,668,135,980,675
run  = 12,375 * step = 292,893,182,760,853,125 FLOPs
```

The [backbone estimate](q5_budget.py) includes the active linear maps, causal
attention without boundary discounts, FlashAttention recomputation, softmax,
pointer, Canon, routing, elementwise allowances, optimizer and EMA. NorMuon
is charged for **all** expert matrices. [Echo](q6_budget.py) pays for full
projections, a full square of attention and transition comparisons even when
training compacts anchors. [BCLR](q7_training.py) costs three forward passes
including padding plus 27 operations per parameter for AdamW and EMA, or
37,874,190,912 FLOPs per step. The extra reserve covers copy, suffix and
vocabulary reductions. These are training estimates, not hardware counters.

The first four checkpoints use the first whole step reaching each fraction
of the cap. The final one uses the last whole step below the cap.

| Checkpoint | Update | Targets | Repeated rows to date |
|---|---:|---:|---:|
| `ck_010` | 1,238 | 79,232,000 | 0 |
| `ck_025` | 3,094 | 198,016,000 | 0 |
| `ck_050` | 6,188 | 396,032,000 | 0 |
| `ck_075` | 9,282 | 594,048,000 | 94,048 |
| `ck_100` | 12,375 | 792,000,000 | 292,000 |

One H100 80 GB, BF16 autocast, 1.20937 net training hours, 181,913 targets/s,
54.100 decimal GB peak allocation. The timer excludes setup, checkpoint
writes and evaluation. The original source hashes in [run.json](run.json)
describe the frozen training files. This release isolates the final recipe
and translates the inherited implementation. The exported weights are the
original FP32 folded EMAs.

## Reproduce from the repository root

Use Linux, Python 3.12 and one full H100. The trainer needs native
`grouped_mm` and variable-length FlashAttention. The HF model needs only
ordinary PyTorch and Transformers. The plan and CPU checks need no dataset.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
Q=experimentos/quijote_v7
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r "$Q/requirements.txt"
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python "$Q/train.py"
python "$Q/check_quijote6.py"
python "$Q/check_quijote7.py"
```

The checks cover the compute manifest, causal boundaries, EOS, batch
isolation, gradients, compact versus masked attention, folded EMA versus
training-time inference, local HF reload and exact restart on a small model.
The training command checks the native kernels before the first update.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
RUN=resultados/quijote-v7-s101
python "$Q/train.py" --out "$RUN"
python evals/bpb_heldout/tools/evaluar_ejecucion.py "$RUN" --salida "$RUN/examen" \
  --device cuda:0 --batch-size 4 --model-args-extra trust_remote_code=True,dtype=float32
```

Start with a fresh output directory and at least 25 GB free in addition
to the dataset and environment. To recover a run, use the same command
with `--resume` and the same environment. Recovery checks the configuration
and prefix checksum. Each update seeds dropout from its absolute index.
Review the local model files before enabling `trust_remote_code`. The
[pinned evaluator](https://github.com/cervanteslabs/parametro-golfo/tree/04fe666a7e6da3d09d16ed24a5031b6695d56711/evals/bpb_heldout)
uses the v1.2 exam, `prefix_token_id=1` and a 1,000-token window. The
separate leaderboard submission contains the five filtered evaluation JSONs.

## Attribution

The model, optimizer and training utilities derive from ArthurOstapenko's
[Pícaro](https://github.com/ArthurOstapenko/parametro-golfo/tree/b42cb26496d2ceb914bff5284b5f1b9d731e8392/experimentos/picaro)
(`model_frontier.py`, `optim_frontier.py`, `train_frontier.py`, Apache-2.0)
via Quijote V4, [V5](https://github.com/cervanteslabs/parametro-golfo/pull/168)
and [V6](https://github.com/cervanteslabs/parametro-golfo/pull/230).
Quijote changes routing, optimizer batching, kernels, lexical features,
suffix retrieval, hierarchy, recovery and export.

- Kim et al., [Character-Aware Neural Language Models](https://arxiv.org/abs/1508.06615):
  prior work on shared convolutional composition. BCLR uses raw bytes of
  fixed BPE items and an additive input residual folded after EMA.
- [DeepSeekMoE](https://arxiv.org/abs/2401.06066) and Neorichi's
  [MoE128](https://github.com/cervanteslabs/parametro-golfo/pull/212):
  fine-grained experts. MoE128 and Iznardo's
  [Alberti V4](https://github.com/cervanteslabs/parametro-golfo/pull/193)
  informed the smooth cooldown.
- Sukjun Hwang, Brandon Wang and Albert Gu, [Dynamic Chunking for End-to-End
  Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955), §3.3,
  and [H-Net](https://github.com/goombalab/hnet/tree/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2)
  (MIT): inspiration for boundaries over BPE. Echo is an independent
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
