"""Batched NorMuon V4 and fused AdamW for Quijote V5.

Adapted from FrontierOptim (ArthurOstapenko, b42cb26, Apache-2.0),
NorMuon V4 (maarcoscuesta18, PR 67) and Muon (Keller Jordan et al.).
Changes include 3D expert weights, separate Q/K/V and per-group FLOP counts.
"""
import math
import torch


def matrix_groups(net):
    matrices, adam = {}, {}
    c = net.config
    for name, p in net.named_parameters():
        role = name.split(".")[-1]
        if role in ("expand", "reduce"):
            group = role, *p.shape[-2:]
        elif name.startswith("layers.") and name.endswith(".weight") and ".router." not in name:
            role = name.split(".")[-2]
            group = role, *p.shape
        else:
            if name == "tokens.weight":
                key = .007, 0.
            elif name == "lexicon.weight":
                key = .006, 0.
            elif name.endswith(".weight"):
                key = .0014, .1
            else:
                key = .008, 0.
            adam.setdefault(key, []).append(p)
            continue
        if role == "qkv":
            # Split Q into two blocks, each as wide as K and V.
            if c.num_attention_heads != 2*c.num_key_value_heads:
                raise ValueError("V5 NorMuon requires 2:1 GQA")
            group = role, c.head_dim*c.num_key_value_heads, p.shape[-1]
        matrices.setdefault(group, []).append(p)
    return matrices, adam


def iterations(role):
    return 3 if role in ("expand", "reduce") else 5


def optim_flops(net):
    matrices, adam = matrix_groups(net)
    cost = elements = 0
    for (role, m, n), params in matrices.items():
        count = sum(p.numel() for p in params) // (m*n)
        elements += count*m*n
        a, b = sorted((m, n))
        cost += count * 2 * iterations(role) * a*a * (2*b+a)
    return cost, 64*elements, 24 * sum(p.numel() for ps in adam.values() for p in ps)


def orthogonalize(x, iters):
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if x.is_cuda:
        x = x.bfloat16()
    for k in range(iters):
        a, b, c = (1.875, -1.25, .375) if k == iters-1 else (3.4445, -4.775, 2.0315)
        gram = x @ x.mT
        correction = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, correction, x, beta=a)
    return (x.mT if transposed else x).float()


def update_matrices(w, grad, buf, variance, lr, beta, role):
    """Skip both momentum and weight decay for experts with no assignments."""
    dims = (-2, -1)
    scale = lr * max(1., math.sqrt(w.size(-2)/w.size(-1)))
    gnorm = grad.norm(dim=dims, keepdim=True)
    active = gnorm > 0
    dot = (grad*buf).sum(dims, keepdim=True)
    cosine = dot / (gnorm * buf.norm(dim=dims, keepdim=True)).clamp_min(1e-30)
    momentum = beta + .05*cosine.clamp(-1., 0.)
    buf.copy_(torch.where(active, buf.lerp(grad, 1.-momentum), buf))
    step = orthogonalize(grad.lerp(buf, momentum), iterations(role))
    axis = -2 if role in ("up", "expand") else -1
    stats = grad.square().mean(axis, keepdim=True)
    variance.copy_(torch.where(active, variance.lerp(stats, .05), variance))
    floor = 1e-4*stats.mean(dims, keepdim=True)
    limit = .02*w.norm(dim=dims, keepdim=True)
    target = scale * step.norm(dim=dims, keepdim=True)
    target = torch.where(limit > 0, target.minimum(limit), target)
    step = step / variance.maximum(floor).clamp_min(1e-30).pow(.25)
    step = step * (target / step.norm(dim=dims, keepdim=True).clamp_min(1e-30))
    return torch.where(active, step + (.02*lr)*w*(w*step > 0), 0.)


class Optim5:
    @torch.no_grad()
    def __init__(self, net, batch, compile_step=False):
        matrices, adam = matrix_groups(net)
        self.adam = torch.optim.AdamW(
            [dict(params=ps, peak=lr, lr=lr, weight_decay=wd) for (lr, wd), ps in adam.items()],
            betas=(.9, .96**(batch/100)), fused=net.head.weight.is_cuda)
        self.groups = matrices
        self.weights = {}
        self.state = {}
        self.update = torch.compile(update_matrices, fullgraph=True) if compile_step else update_matrices
        for key, params in matrices.items():
            role, m, n = key
            count = sum(p.numel() for p in params) // (m*n)
            # Pack once on the target device. Parameters retain their identity
            # and gradient, with disjoint views of the packed tensor.
            packed = torch.stack(params)
            for param, view in zip(params, packed.unbind(), strict=True):
                param.set_(view)
            self.weights[key] = packed.view(count, m, n)
            vshape = (1, n) if role in ("up", "expand") else (m, 1)
            self.state[key] = (params[0].new_zeros(count, m, n), params[0].new_zeros(count, *vshape))

    def scale(self, i, steps):
        progress = i / max(1, steps-1)
        return min(1., (i+1)/32) * max(.03, 1.-math.sqrt(max(0., (progress-.6)/.4)))

    @torch.no_grad()
    def step(self, i, steps):
        scale = self.scale(i, steps)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale
        self.adam.step()
        # Device scalars avoid recompiling on schedule changes.
        anchor = self.adam.param_groups[0]["params"][0]
        lr = anchor.new_full((), .016*scale)
        beta = anchor.new_full((), .85 + .1*min(1., i/500))
        for key, params in self.groups.items():
            role = key[0]
            w = self.weights[key]
            grad = torch.stack([p.grad for p in params]).view_as(w)
            delta = self.update(w, grad, *self.state[key], lr, beta, role)
            torch._foreach_sub_(params, delta.view(len(params), *params[0].shape).unbind())
        return .016*scale

    def state_dict(self):
        return dict(adam=self.adam.state_dict(), muon=self.state)

    def load_state_dict(self, saved):
        self.adam.load_state_dict(saved["adam"])
        if saved["muon"].keys() != self.state.keys():
            raise ValueError("Optimizer state does not match the model")
        for key, pair in self.state.items():
            for dest, src in zip(pair, saved["muon"][key], strict=True):
                dest.copy_(src)
