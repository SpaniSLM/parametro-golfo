"""Use the NorMuon authors' unmodified single-device optimizer."""

import torch

from .normuon_upstream import SingleDeviceNorMuon

UPSTREAM_COMMIT = 'c6989a8354730695d9f5a9faa6c55eeb24865209'
NS_STEPS = 5
AUX_PEAK = 3e-4
WARMUP = 0.02
DECAY = 0.40
AUX_DECAY = 0.50
FLOOR = 0.1
WEIGHT_DECAY = 0.01


def build_optimizers(model, matrix_peak, aux_peak):
    hidden, aux_decay, aux_no_decay = [], [], []
    for name, p in model.named_parameters():
        if p.ndim >= 2 and name.startswith('blocks.') and '.router.' not in name:
            # The upstream implementation accepts a bank of independent 2D matrices.
            hidden.append(p)
        elif p.ndim == 2:
            aux_decay.append(p)
        else:
            aux_no_decay.append(p)
    groups = [dict(params=aux_decay, weight_decay=WEIGHT_DECAY), dict(params=aux_no_decay, weight_decay=0)]
    return (SingleDeviceNorMuon(hidden, lr=matrix_peak, momentum=0.95, beta2=0.95,
                                weight_decay=WEIGHT_DECAY),
            torch.optim.AdamW(groups, lr=aux_peak, betas=(0.9, 0.95), fused=True))


def set_schedule(opts, step, steps, matrix_peak, aux_peak):
    warm = max(int(WARMUP * steps), 1)

    def lr(peak, fraction):
        if step < warm:
            return peak * (step + 1) / warm
        decay = max(1, round(steps * fraction))
        remaining = steps - step - 1
        return peak * (FLOOR + (1 - FLOOR) * min(remaining / decay, 1))

    for group in opts[0].param_groups:
        group['lr'] = lr(matrix_peak, DECAY)
    for group in opts[1].param_groups:
        group['lr'] = lr(aux_peak, AUX_DECAY)
    return opts[0].param_groups[0]['lr']
