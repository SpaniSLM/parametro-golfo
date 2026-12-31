# Compact MoE + Pointer-Generator with original NorMuon

This experiment keeps the architecture, context, tokenizer and ordered training prefix of the earlier MoE + Pointer-Generator run. It uses the unmodified `SingleDeviceNorMuon` at [the authors' commit `c6989a8`](https://github.com/zichongli5/NorMuon/tree/c6989a8354730695d9f5a9faa6c55eeb24865209), with the MIT license in `LICENSE-NORMUON`, and PyTorch AdamW for embeddings, router, pointer and normalization parameters. All hidden matrices use the upstream five Newton–Schulz iterations. The adapter passes the expert bank as a batch of independent matrices, without changing the upstream update rule.

The training batch is 96 (microbatch 8). The last batch contains 32 rows, so the complete run consumes all 500,000 MiniGolfo rows, in order, exactly once. The cost estimate is approximately 2.940 × 10¹⁷ FLOPs including the 2% allowance. Relative to the earlier run, both the optimizer and the batch size changed; this is not a matched comparison against the earlier score.

Three calibration candidates run on 49.92M tokens each, at matrix peak learning rates 0.006, 0.012, and 0.020. All use WSD, momentum 0.95, beta2 0.95, matrix weight decay 0.01 and auxiliary AdamW peak LR 0.0003. The winner has the lowest weighted approximate BPB on the same internal validation rows and no unused experts in the last recorded window. The full run starts from scratch. The official exam is evaluated only after selection and full training, at the same five cumulative compute fractions as before. No files are published.

```bash
PYTHON=/path/to/.venv/bin/python bash experiments/moe_copy/run_original.sh resultados/original-normuon
```

See `status.log`, `selection.json`, and `eval/tabla_bpb.md` within the output directory. Model components and the balancing setup use the same network implementation as the earlier run: [Pointer Sentinel](https://arxiv.org/abs/1609.07843) for the probabilistic output mixture and [Cauce-MoE](https://github.com/cervanteslabs/parametro-golfo/pull/108) as a precedent for the dual balancing recipe.
