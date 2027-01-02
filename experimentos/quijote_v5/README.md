# Quijote V5 Large

Quijote combines a sparse Transformer with two ways to reuse text from the current
document. A learned pointer can copy an earlier token. A second branch looks for
previous occurrences of the current suffix and predicts what followed them.
Both branches share a learned gate with the vocabulary distribution.

[run.json](run.json) records the seed-101 configuration, compute breakdown, input
prefixes and SHA-256 digests of the five original EMA `model.safetensors` files.
The [formal submission](../../leaderboard/README.md) carries the per-language evaluations.

## Reproduce from the repository root

The training run used Linux, Python 3.12 and one NVIDIA H100 80 GB. The native
training path needs SM90, PyTorch 2.10.0+cu128 and Triton 3.6.0. The exported
[HF model](quijote5.py) uses ordinary PyTorch operations and Transformers 4.57.6.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
Q=experimentos/quijote_v5
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r "$Q/requirements.txt"

python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python "$Q/train.py" --plan
python "$Q/check_quijote5.py"
```

The last two commands run on CPU without downloading the corpus. The checks
cover causal prefixes, EOS isolation, suffix weights against a scalar oracle,
empty experts, gradients across microbatches, CPU restart, HF round-trip and
matrix FLOPs. `--audit` additionally reads the first shard and runs one full
row on CPU. `--h100` compares the training kernels and their gradients with
the reference implementation.

```bash
export CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
RUN=resultados/quijote-v5-s101
python "$Q/check_quijote5.py" --h100
python "$Q/train.py" --out "$RUN" --micro 64 --steps 100
python "$Q/train.py" --out "$RUN" --micro 64 --resume --evaluate
```

The first invocation stops at update 100 on the full schedule. The second
restores the same model, optimizer, EMA and input prefix. The loader downloads
only the first Parquet shard. Use a fresh output directory and allow 40 GiB
of free disk space for the corpus, snapshots and exports. The driver checks
the source hashes and environment before resuming.

`--evaluate` launches the [official evaluator](../../evals/bpb_heldout/tools/evaluar_ejecucion.py)
in a subprocess at each scheduled export. The architecture and schedule were
fixed before evaluation. For a separate scoring pass, omit `--evaluate` and run:

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py "$RUN" \
  --salida "$RUN/eval" --device cuda:0 --batch-size 4 \
  --model-args-extra trust_remote_code=True,dtype=float32
```

The evaluator matches [revision 04fe666](https://github.com/cervanteslabs/parametro-golfo/tree/04fe666a7e6da3d09d16ed24a5031b6695d56711).
It uses the frozen v1.2 tasks, 600 documents, `prefix_token_id=1` and a window
of 1,000 tokens. `train_eos` in `log.jsonl` is an interval training metric
that includes EOS. Use the five lm-eval JSON files for leaderboard scores.

## Model and training

- **Backbone.** 16 layers, width 640, GQA 10/5, head dimension 64, QK normalization,
  RoPE, XSA, gated attention, first-layer value residuals, symmetric skips and
  causal width-4 Canon filters. EOS resets attention, lags, lexical history and copy.
- **Experts.** Each layer has 16 routed ReLU² experts and one shared expert,
  all 832 channels wide. Every token selects two routed experts. The router
  adds a balancing bias for selection and computes weights from the original
  logits. A 0.005 auxiliary loss uses groups of 16 rows. The bias uses raw
  assignment counts over all 128 rows, with its step fading to zero by 90%.
- **Lexical memory.** Eight 96-channel lookups combine raw bigrams and trigrams,
  canonical 2–4-grams, a skip pair and two affix features. Each layer receives
  a gated rank-32 projection. Keys come from the official vocabulary by reversing
  ByteLevel, decoding strict UTF-8, case folding and applying NFC. Incomplete
  fragments keep distinct keys. Input and target IDs stay unchanged.
- **Output.** The 64-dimensional pointer has a null key whose mass returns to
  the generator. Suffix matches of lengths 1–16 have weights proportional to
  `4**length / sqrt(1 + distance/8)`. The gate sees the hidden state, longest
  match, its frequency, peak mass, continuation agreement and distance. Only
  earlier matches in the same document contribute. Training evaluates target
  mass directly; the HF path returns the full log distribution.
- **Optimization.** NorMuon V4 uses five Newton–Schulz iterations on backbone
  matrices and three on routed experts, with peak LR 0.016. Fused AdamW handles
  embeddings, the router, the output head and remaining parameters. The schedule
  warms up for 32 steps and decays as `1 - sqrt(progress)` over the last 40%,
  with a 3% floor. Language and source loss weights ramp up over 55% of training.
  EMA uses `max(1 / step, 0.002)`. Router biases and lexical keys are saved as buffers.

## Data and compute

The [training set](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285)
is read in order: 3,833 updates × 128 rows × 1,000 targets = 490,624,000
predictions, 490,624 distinct rows and zero repeated rows. Each row has 1,001
IDs. Prefix digests cover the ordered rows as little-endian `uint16`.

| Export | Step | Targets |
|---|---:|---:|
| `ck_010` | 384 | 49,152,000 |
| `ck_025` | 959 | 122,752,000 |
| `ck_050` | 1,917 | 245,376,000 |
| `ck_075` | 2,875 | 368,000,000 |
| `ck_100` | 3,833 | 490,624,000 |

Of 532,854,141 trainable parameters, 92,999,357 count as active per token.
Subtract 238,551,040 unselected expert parameters and 201,303,744 unused
lexical entries from the total. Count the token embedding and vocabulary head
in full. The serialized state also contains 113,424 buffer elements.

[q5_budget.py](q5_budget.py) takes the larger of active `6ND` and an operation
estimate, then adds a copy, suffix and vocabulary allowance. The estimate
includes active matrix products, causal attention with FlashAttention
recomputation, softmax, the full pointer, Canon, routing, indexing, elementwise
work, EMA, AdamW and NorMuon on **all** expert matrices. It takes no credit
for document boundaries. These are analytical estimates; `FlopCounterMode`
checks the matrix terms only.

- Active `6ND`: 273,766,299,172,608,000 FLOPs.
- Estimated total: 76,409,071,856,687 FLOPs/update × 3,833 = 292,875,972,426,681,271.
- Planning cap: 292,897,989,328,896,000 (baseline `6ND`), below the 3 × 10¹⁷ limit.

The original run took 2,904.05 seconds of training time at 168,945 targets/s,
excluding setup, snapshots, exports and evaluation. Peak allocated memory was
54.69 GiB. This release translates the source into English and packages the
fixed recipe separately from exploratory runs. The original source digest in
`run.json` predates the translation. The parameter layout and numerical model
are unchanged. GPU reductions can vary across runs.

## Attribution

**Adapted code.** The model, optimizer and training utilities derive from
ArthurOstapenko's [Pícaro](https://github.com/cervanteslabs/parametro-golfo/pull/82)
via Quijote V4: [`model_frontier.py`, `optim_frontier.py` and `train_frontier.py`](https://github.com/ArthurOstapenko/parametro-golfo/tree/b42cb26496d2ceb914bff5284b5f1b9d731e8392/experimentos/picaro)
at `b42cb26` ([Apache-2.0](https://github.com/ArthurOstapenko/parametro-golfo/blob/b42cb26496d2ceb914bff5284b5f1b9d731e8392/LICENSE)).
Quijote changes the expert layout and optimizer batching, lexical features,
suffix retrieval, training kernels, recovery and export.

**Design references.**

- EduardGilM's [Cauce Léxico](https://github.com/cervanteslabs/parametro-golfo/pull/48)
  and rubenfb23's [Brétema](https://github.com/cervanteslabs/parametro-golfo/pull/75)
  and [v2.1](https://github.com/cervanteslabs/parametro-golfo/pull/77): lexical pairs,
  causal copy and continuations. The progressive loss weights follow Pícaro.
- Keller Jordan and contributors' [Muon](https://github.com/KellerJordan/Muon),
  maarcoscuesta18's [NorMuon V4](https://github.com/cervanteslabs/parametro-golfo/pull/67)
  and [Cauce-MoE](https://github.com/cervanteslabs/parametro-golfo/pull/108):
  projection-wise optimization and unpadded dispatch. ArthurOstapenko's
  [Pícaro V2](https://github.com/cervanteslabs/parametro-golfo/pull/111) informed dual balancing.
- Iznardo's *Generación del 27*, [Machado](https://github.com/cervanteslabs/parametro-golfo/pull/131)
  ([ByteLevel reference](https://github.com/Iznardo/parametro-golfo/blob/6bc8f6b001deac1ac307c62affd6899d773fbb9c/experimentos/machado/train_gen27.py#L214-L273))
  and [Alberti V2](https://github.com/cervanteslabs/parametro-golfo/pull/115):
  per-layer lexical features, ByteLevel inversion and active capacity under the data cap.
  hsilvosa's [Engram-MoE](https://github.com/cervanteslabs/parametro-golfo/pull/124)
  provided a Hopper engineering reference.
- rubenfb23 provided the training corpus. CervantesLabs provides the official
  [tokenizer](../../tokenizer/spanislm-16k-baseline) and [evaluation](../../evals/bpb_heldout).
  All trainable parameters were initialized from scratch.
