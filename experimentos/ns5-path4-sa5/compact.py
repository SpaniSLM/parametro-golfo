"""Gradiente analítico de la activación del MoE. Solo para entrenamiento."""
import torch
from modeling_w7 import apply_spline_kan7


class CompactSpline(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeff):
        ctx.save_for_backward(x, coeff)
        return apply_spline_kan7(x, coeff)

    @staticmethod
    def backward(ctx, grad):
        x, coeff = ctx.saved_tensors
        z = x.float().flatten(0, -2)
        g = grad.float().flatten(0, -2)
        rows = [(g * z).sum(0)]
        slope = coeff[0].expand_as(z).clone()
        neg = -z
        for i, (src, sign, offset) in enumerate((
            (z, 1, 0), (neg, -1, 0),
            (z, 1, .75), (z, 1, 1.75), (z, 1, 3.),
            (neg, -1, .75), (neg, -1, 1.75), (neg, -1, 3.),
        ), start=1):
            t = (src - offset).relu_()
            rows.append((g * t.square()).sum(0) * sign)
            slope.addcmul_(t, coeff[i], value=2)
        return (g * slope).view_as(x).to(x.dtype), torch.stack(rows).to(coeff.dtype)
