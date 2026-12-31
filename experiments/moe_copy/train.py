"""Run one arm of the matched MiniGolfo MoE × copy experiment on one CUDA GPU."""

import argparse
from bisect import bisect_left
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import PreTrainedTokenizerFast

from .data import CONTEXT, DATASET, LANG_WEIGHTS, REVISION, TOKENIZER, VOCAB, training_prefix, validation_rows
from .network import Decoder
from .optimizer import AUX_PEAK, NS_STEPS, UPSTREAM_COMMIT, WEIGHT_DECAY, build_optimizers, set_schedule

ARMS = {'A': (False, False), 'B': (False, True), 'C': (True, False), 'D': (True, True)}
BATCH, SEED, PILOT_STEPS = 96, 101, 520
MINIGOLFO_ROWS = 500_000
OFFICIAL_CUTS = (10, 25, 50, 75, 100)
ROUTER_AUX, ROUTER_RATE = 0.005, 0.005
MAX_FLOPS = 3 * 10**17
DIMS = dict(vocab=VOCAB, context=CONTEXT, width=640, layers=12, heads=10, kv_heads=5,
            dense_width=3712, expert_width=1152, shared_width=1024, experts=16, top_k=2, copy_dim=64)


def atomic_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def estimate_flops(model, config, steps, rows=None):
    """Dense/active matrix cost, tiled causal attention and full optimizer banks.

    This is an analytical estimate with a separately reported scalar-work allowance,
    not a hardware counter. Rematerialized attention logits are counted once.
    """
    d, layers, heads = config['width'], config['layers'], config['heads']
    kv = (d // heads) * config['kv_heads']
    active_ffn = (config['shared_width'] + config['top_k'] * config['expert_width']
                  if config['moe'] else config['dense_width'])
    vocab_mats = config['vocab'] * d
    router = d * config['experts'] if config['moe'] else 0
    copy = config['copy_dim'] if config['copy'] else 0
    n = math.ceil(CONTEXT / 128)
    tiles = n * (n + 1) // 2 * 128**2
    active_mats = vocab_mats + layers * (2 * d * (d + kv + active_ffn) + router) + d * (2 * copy + bool(copy))
    main_per_token = 6 * (active_mats + CONTEXT * copy) + math.ceil(14 * layers * d * tiles / CONTEXT)
    newton = 0
    for name, p in model.named_parameters():
        if p.ndim >= 2 and name.startswith('blocks.') and '.router.' not in name:
            r, c = sorted(p.shape[-2:])
            multiplier = p.shape[0] if p.ndim == 3 else 1
            newton += multiplier * NS_STEPS * (4 * r * r * c + 2 * r**3)
    rows = steps * BATCH if rows is None else rows
    row_cost = main_per_token * CONTEXT
    mats = row_cost * rows + newton * steps
    # Reserve 2% for elementwise work, dispatch and other operations not itemized.
    allowance = (mats + 49) // 50
    return dict(training_matrices=row_cost * rows, optimizer_newton_schulz=newton * steps,
                modeled_flops=mats, other_allowance=allowance, total_estimated=mats + allowance,
                active_linear_weights=active_mats, matrix_flops_per_row=row_cost,
                newton_flops_per_step=newton)


def flops_at_step(step, rows, audit):
    mats = (audit['matrix_flops_per_row'] * min(step * BATCH, rows)
            + audit['newton_flops_per_step'] * step)
    return mats + (mats + 49) // 50


def official_cuts(steps, rows, audit):
    cumulative = [flops_at_step(s, rows, audit) for s in range(steps + 1)]
    return {bisect_left(cumulative, (cumulative[-1] * pct + 99) // 100): f'ck_{pct:03d}'
            for pct in OFFICIAL_CUTS}


def export_hf(model, config, out):
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / 'config.json', dict(model_type='golfo-compact-moe-copy', decoder=config,
                architectures=['CompactForCausalLM'], max_position_embeddings=CONTEXT, vocab_size=VOCAB,
                auto_map=dict(AutoConfig='modeling_compact.CompactConfig',
                              AutoModelForCausalLM='modeling_compact.CompactForCausalLM'),
                bos_token_id=0, eos_token_id=1, use_cache=False, dtype='float32'))
    for name in ('network.py', 'modeling_compact.py'):
        shutil.copyfile(Path(__file__).with_name(name), out / name)
    PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token='<bos>', eos_token='<eos>',
                            clean_up_tokenization_spaces=False).save_pretrained(out)
    temp = out / 'model.safetensors.tmp'
    save_file({f'decoder.{name}': tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()},
              str(temp), metadata={'format': 'pt'})
    temp.replace(out / 'model.safetensors')


def cuda_rows(rows):
    return torch.as_tensor(rows.astype(np.int64), device='cuda')


@torch.inference_mode()
def evaluate(model, rows_by_language, microbatch):
    model.eval()
    by_language = {}
    for lang, (rows, byte_count) in rows_by_language.items():
        nll_sum = torch.zeros((), device='cuda', dtype=torch.float64)
        for start in range(0, len(rows), microbatch):
            x = cuda_rows(rows[start:start + microbatch])
            with torch.autocast('cuda', torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                nll, _, _ = model(x[:, :-1], x[:, 1:])
            nll_sum += nll.double() * (len(x) * CONTEXT)
        by_language[lang] = dict(rows=len(rows), decoded_bytes=byte_count,
                                 approximate_bpb=float(nll_sum) / (math.log(2) * byte_count))
    model.train()
    return dict(languages=by_language, approximate_weighted_bpb=sum(
        LANG_WEIGHTS[lang] * data['approximate_bpb'] for lang, data in by_language.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm', choices=ARMS, required=True)
    ap.add_argument('--output', type=Path, required=True)
    duration = ap.add_mutually_exclusive_group()
    duration.add_argument('--steps', type=int, help='Calibration steps; defaults to 520')
    duration.add_argument('--full', action='store_true', help='Use every row of the first official shard')
    ap.add_argument('--microbatch', type=int, default=8)
    ap.add_argument('--validation-rows', type=int, default=128)
    ap.add_argument('--matrix-lr', type=float, default=0.02, help='NorMuon peak learning rate')
    ap.add_argument('--aux-lr', type=float, default=AUX_PEAK, help='AdamW peak learning rate')
    ap.add_argument('--eager', action='store_true')
    args = ap.parse_args()
    if (args.steps is not None and not 1 <= args.steps <= MINIGOLFO_ROWS // BATCH
            or not 1 <= args.validation_rows <= 1000 or args.microbatch <= 0):
        ap.error('Invalid number of steps, validation rows or microbatch')
    if not all(math.isfinite(lr) and lr > 0 for lr in (args.matrix_lr, args.aux_lr)):
        ap.error('Learning rates must be positive and finite')
    row_count = MINIGOLFO_ROWS if args.full else (args.steps or PILOT_STEPS) * BATCH
    steps = math.ceil(row_count / BATCH)
    moe, copy = ARMS[args.arm]
    dimensions = dict(DIMS, moe=moe, copy=copy, seed=SEED)
    config = dict(arm=args.arm, model=dimensions, steps=steps, training_rows=row_count, full=args.full,
                  batch=BATCH, microbatch=args.microbatch, validation_rows=None if args.full else args.validation_rows,
                  dataset=DATASET, revision=REVISION, optimizer='original-normuon',
                  optimizer_upstream_commit=UPSTREAM_COMMIT, matrix_lr=args.matrix_lr, aux_lr=args.aux_lr,
                  newton_schulz_steps=NS_STEPS, matrix_weight_decay=WEIGHT_DECAY,
                  router_aux=ROUTER_AUX, router_rate=ROUTER_RATE, compile=not args.eager,
                  source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(Path(__file__).parent.glob('*.py')) if p.name != 'compare.py'})
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary_path, resume = out / 'summary.json', out / 'resume.pt'
    if summary_path.exists():
        if json.loads(summary_path.read_text())['config'] != config:
            raise ValueError(f'{summary_path} belongs to a different configuration')
        if args.full and (not (out / 'resumen.json').is_file() or not all(
                (out / f'ck_{pct:03d}' / 'model.safetensors').is_file() for pct in OFFICIAL_CUTS)):
            raise ValueError(f'{out}: incomplete official exports')
        print(f'{out}: already complete', flush=True)
        return

    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('high')
    model = Decoder(**dimensions).cuda()
    params = sum(p.numel() for p in model.parameters())
    cost = estimate_flops(model, dimensions, steps, row_count)
    if cost['total_estimated'] > MAX_FLOPS:
        raise ValueError('Analytical training estimate exceeds MiniGolfo budget')
    opts = build_optimizers(model, args.matrix_lr, args.aux_lr)
    start, prev_seconds = 0, 0.0
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state['config'] != config:
            raise ValueError(f'{resume} belongs to a different configuration')
        model.load_state_dict(state['model'])
        for opt, saved in zip(opts, state['optimizers']):
            opt.load_state_dict(saved)
        start, prev_seconds = state['step'], state['seconds']
        del state
    forward = model if args.eager else torch.compile(model)
    rows = training_prefix(row_count)
    dev = None if args.full else validation_rows(args.validation_rows)
    cuts = official_cuts(steps, row_count, cost) if args.full else {}
    interval_cuts = cuts if args.full else {round(steps * f) for f in (0.25, 0.5, 0.75, 1.0)}
    print(json.dumps(dict(config=config, parameters=params, estimated_flops=cost, checkpoint_steps=cuts)), flush=True)
    accumulators = torch.zeros(5, device='cuda').unbind()
    nll_sum, balance_sum, grad_sum, max_grad, clipped = accumulators
    load_window = torch.zeros((dimensions['layers'], dimensions['experts']), device='cuda', dtype=torch.int64) if moe else None
    n_steps = window_tokens = 0
    t0 = mark = time.monotonic()
    with (out / 'metrics.jsonl').open('a') as log:
        def record(row):
            line = json.dumps(row)
            print(line, file=log, flush=True)
            print(line, flush=True)

        for step in range(start, steps):
            lr = set_schedule(opts, step, steps, args.matrix_lr, args.aux_lr)
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            batch = cuda_rows(rows[step * BATCH:(step + 1) * BATCH])
            loads = torch.zeros_like(load_window) if moe else None
            for x in batch.split(args.microbatch):
                weight = len(x) / len(batch)
                with torch.autocast('cuda', torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    nll, aux, counts = forward(x[:, :-1], x[:, 1:])
                    loss = (nll + ROUTER_AUX * aux) * weight
                loss.backward()
                nll_sum.add_(nll.detach() * weight)
                balance_sum.add_(aux.detach() * weight)
                if moe:
                    loads.add_(counts)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opts[0].step()
            opts[1].step()
            if moe:
                load_window.add_(loads)
                if step < int(steps * 0.9):
                    model.update_router(loads, ROUTER_RATE)
            grad_sum.add_(grad)
            max_grad.copy_(torch.maximum(max_grad, grad))
            clipped.add_(grad > 1)
            done = step + 1
            n_steps += 1
            window_tokens += len(batch) * CONTEXT
            consumed_tokens = min(done * BATCH, row_count) * CONTEXT
            if done == 1 or done % 25 == 0 or done == steps:
                nll_mean, balance_mean, grad_mean, grad_peak, clip_count = torch.stack(accumulators).tolist()
                if not (math.isfinite(nll_mean) and math.isfinite(grad_peak)):
                    raise RuntimeError(f'Non-finite training loss or gradient at step {done}')
                now = time.monotonic()
                row = dict(step=done, tokens=consumed_tokens, train_nll=nll_mean / n_steps, lr=lr,
                           balance_loss=balance_mean / n_steps, mean_grad_norm=grad_mean / n_steps,
                           max_grad_norm=grad_peak, clipped_step_fraction=clip_count / n_steps,
                           tokens_per_second=round(window_tokens / (now - mark)))
                if moe:
                    relative = load_window.float() / load_window.float().mean(dim=-1, keepdim=True).clamp_min(1)
                    row.update(expert_load_min=float(relative.min()), expert_load_max=float(relative.max()),
                               unused_experts=int((load_window == 0).sum()))
                    load_window.zero_()
                record(row)
                for accumulator in accumulators:
                    accumulator.zero_()
                n_steps, window_tokens, mark = 0, 0, now
            if done in interval_cuts:
                if args.full:
                    export_hf(model, dimensions, out / cuts[done])
                    record(dict(checkpoint=cuts[done], step=done, tokens=consumed_tokens,
                                estimated_flops=flops_at_step(done, row_count, cost)))
                temp = resume.with_suffix('.tmp')
                torch.save(dict(config=config, model=model.state_dict(), step=done,
                                optimizers=[opt.state_dict() for opt in opts],
                                seconds=prev_seconds + time.monotonic() - t0), temp)
                temp.replace(resume)
        training_seconds = prev_seconds + time.monotonic() - t0
        validation = None if args.full else evaluate(model, dev, args.microbatch)
        if validation is not None:
            record(dict(step=steps, validation=validation))
    tokens = row_count * CONTEXT
    max_vram = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if args.full:
        atomic_json(out / 'resumen.json', dict(etapa='minigolfo', variante=f'compact-moe-pointer-original-normuon-{args.arm}',
                    semilla=SEED, parcial=False, parametros=params, parametros_activos=cost['active_linear_weights'],
                    tokens=tokens, flops=cost['total_estimated'], flops_6nd=6 * cost['active_linear_weights'] * tokens,
                    gpu=torch.cuda.get_device_name(), gpus=1, horas_gpu=training_seconds / 3600,
                    segundos=round(training_seconds), tokens_por_s=round(tokens / training_seconds),
                    vram_max_gb=max_vram, dataset=DATASET, revision=REVISION, torch=torch.__version__,
                    checkpoint_tokens={cut: min(step * BATCH, row_count) * CONTEXT for step, cut in cuts.items()},
                    audit=cost, config=config))
    else:
        export_hf(model, dimensions, out / 'pilot-final')
    atomic_json(summary_path, dict(config=config, partial=not args.full, parameters=params, tokens=tokens,
                                  estimated_flops=cost, seconds=round(training_seconds), validation=validation,
                                  max_vram_gib=max_vram))


if __name__ == '__main__':
    main()
