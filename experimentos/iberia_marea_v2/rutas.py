"""Independent implementation of VictorUceda's output mixture (#304 and #306).

The three runs share all weights and none of their activations or histories.
Route selection is a regular function argument, never mutable module state.
"""
import math

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput


def route_indices(scores, k, route):
    """Choose indices using biased scores. Weight them later with the original logits."""
    if route == 0:
        return scores.topk(k, dim=-1).indices
    if route not in (1, 2):
        raise ValueError("Invalid inference route")
    top = scores.topk(k + 1, dim=-1).indices
    if route == 1:
        return torch.cat((top[..., :k-1], top[..., -1:]), dim=-1)
    return top


class RouteReadout:
    """Mix complete predictions, including the archive and any final calibration."""

    def forward(self, input_ids, labels=None, neural_only=False, **kwargs):
        if self.training:
            raise RuntimeError("The multi-route reader is for evaluation only")
        total = None
        for route, weight in enumerate((0.5, 0.25, 0.25)):
            out = super().forward(input_ids, neural_only=neural_only, route=route)
            current = out.logits + math.log(weight)
            total = current if total is None else torch.logaddexp(total, current)
            del out, current
        loss = None
        if labels is not None:
            loss = F.nll_loss(total[:, :-1].reshape(-1, total.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=total)
