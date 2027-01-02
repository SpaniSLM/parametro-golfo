"""Causal readout for Iker/UltraGolfo-v9, appended by construir.py.

The five routes share the same neural tensors, n-gram and phrase retrieval.
At position t a past prediction j only uses its outcome if j < t.
All statistical lookups are frozen before the evaluation starts.
"""
import math
import os

import torch
import torch.nn.functional as F


def past_similarity(x, h):
    """Match earlier hidden states after centering and rescaling each prefix."""
    t = torch.arange(x.numel(), device=x.device)
    start = torch.where(x <= 1, t, 0).cummax(0).values
    past = ((t[None] < t[:, None]) & (t[None] >= start[:, None])).float()
    count = past.sum(-1, keepdim=True)
    z = h - (past @ h) / count.clamp_min(1.)
    variance = (past @ z.square() + z.square()) / (count + 1.)
    u = F.normalize(z / variance.sqrt().clamp_min(.01), dim=-1)
    cosine = (u @ u.mT).clamp(0., 1.)
    mean = (past * cosine).sum(-1, keepdim=True) / count.clamp_min(1.)
    return (cosine - mean) * past, cosine.square() * past


def adjust_field(prob, field, observed, kernel, ridge):
    """Transport a bounded, variance-scaled forecasting error to a similar prefix."""
    centered = field - (prob * field).sum(-1, keepdim=True)
    error = centered.gather(1, observed[:, None])
    variance = (prob * centered.square()).sum(-1, keepdim=True)
    weight = (kernel @ error) / (ridge + kernel.square() @ variance)
    return (weight.clamp(-1., 1.) * centered).clamp(-2.5, 2.5)


def affinity_scale(i):
    route = ROUTE.get()
    return route[i] if isinstance(route, tuple) else 1.


def affinity_paths(key):
    if key != "w_gain":
        raise ValueError("Unknown frozen recipe")
    widths = (6, 10, 14, 19, 26)
    return tuple(((k, 1.125 if i < 3 else 1.25, 1., 1., 1., 1.), .2)
                 for i, k in enumerate(widths))


def affinity_gate(net, ids, cached, lookup):
    lp, h, branches = cached
    ng, phrase = lookup
    ng_lp, neural = net.gates["ng"](lp, h, branches, ng, expose=True)
    pack = phrase_pack(ids, ng_lp, phrase, net.position.numel())
    final, phrase_share = net.gates["phrase"](ng_lp, pack, expose=True)
    # The temperature and BPE changes are applied at the token level.
    # Preserve the within-token responsibilities of the preceding mixture.
    gen_share = ((lp-ng_lp).exp()*neural.unsqueeze(-1)).clamp_(0,1)
    memory = (1-gen_share*(1-phrase_share)).clamp_(0,1)
    return penalize(final,ids,net.bpe_pairs),h,memory


def affinity_mix(net, ids, lookup, key, early):
    """Retrieve once. Compare sharing the gates to invoking them once per route."""
    total = None
    for route,mass in affinity_paths(key):
        item=net.frozen(ids,route)
        if not early:item=affinity_gate(net,ids,item,lookup)
        lp,h,b=item
        if total is None:
            prob=lp+math.log(mass)
            hidden=h*mass
            other=b*mass if early else b*(lp+math.log(mass)).exp()
        else:
            prob=torch.logaddexp(prob,lp+math.log(mass))
            hidden.add_(h,alpha=mass)
            if early:other.add_(b,alpha=mass)
            else:other.addcmul_(b,(lp+math.log(mass)).exp())
        total=True
        del item,lp,h,b
    if not early:other=(other/prob.exp().clamp_min(1.e-35)).clamp_(0,1)
    prob=prob-prob.logsumexp(-1,keepdim=True)
    if early:return affinity_gate(net,ids,(prob,hidden,other),lookup)
    return prob,hidden,other


def affinity_effects(ids,output):
    lp,h,memory=output
    x=ids[0]
    centered, positive = past_similarity(x, h[0])
    observed = F.pad(x[1:], (0,1))
    q=lp[0]
    p=q.exp()
    conf=.05*adjust_field(p,q,observed,centered,5.)
    peak=.25*adjust_field(p,q.clamp_min(-2.),observed,positive,3.)
    mem=.5*adjust_field(p,memory[0],observed,centered,2.)
    return conf,peak,mem


def affinity_correct(lp,components,coeff):
    new=lp[0]
    for v,c in zip(components,coeff,strict=True):
        if c:new=new+v*c
    return new.log_softmax(-1)[None]


def pair_observed(x, packed):
    """The row at t is the fixed bit vector for x[t]."""
    shifts = torch.arange(8, dtype=torch.uint8, device=x.device)
    return ((packed[x][..., None] >> shifts) & 1).flatten(1).float()


def pair_previous(x, v):
    """Occurrences of the ordered pair in the available local prefix."""
    t = torch.arange(len(x), device=x.device)
    start = torch.where(x <= 1, t, 0).cummax(0).values
    gate = (t[None, :] < t[:, None]) & (t[None, :] > start[:, None]) & x[:, None].eq(x[None, :])
    observed = F.pad(x[1:], (0, 1))
    out = torch.zeros((len(x), v), device=x.device)
    return out.scatter_add_(1, observed[None, :].expand_as(gate), gate.float())


def witnessed_triples(x, keys, vocab):
    """For every candidate j, ask whether the triple x[t-1], x[t], j is stored.

    The concordance orders its keys by the most recent symbol first.
    No successor from the row enters a query. Process the alphabet in tiles.
    """
    left = ((x.long() << 14) | F.pad(x.long()[:-1], (1, 0)))[:, None]
    alphabet = torch.arange(vocab, device=x.device)
    present = []
    for query in alphabet.split(1024):
        code = left | (query << 28)
        at = torch.searchsorted(keys, code).clamp_max(keys.numel()-1)
        present.append(keys[at].eq(code))
    return torch.cat(present, 1)


def topic_rows(x, table, vocab):
    """Expand only the rows for tokens in this context from a symmetric triangle."""
    alphabet = torch.arange(vocab, device=x.device, dtype=torch.int32)
    rows = []
    for symbols in x.int().split(128):
        hi = torch.maximum(symbols[:, None], alphabet)
        lo = torch.minimum(symbols[:, None], alphabet)
        index = (hi*(hi+1) >> 1) + lo
        rows.append(torch.index_select(table, 0, index.flatten()).view(index.shape))
    return torch.cat(rows, 0).float() * (1./24.)


def topic_field(x, q, table, minimum, power):
    """Pool positive associations from distinct tokens at least four positions back."""
    t = torch.arange(len(x), device=x.device)
    start = torch.where(x <= 1, t, 0).cummax(0).values
    dist = t[:, None]-t[None, :]
    valid = (t[None, :] > start[:, None]) & (dist >= 0)
    first = (x[:, None].eq(x[None, :]) & valid).sum(-1) <= 1
    w = ((dist >= 4) & valid).float()*first.float()
    surprise = F.pad(-q[:-1].gather(1, x[1:, None])[:, 0], (1, 0)).clamp(0, 8)/4.
    value = topic_rows(x, table, q.size(-1))
    value = (value*(value >= minimum/24.).float()).pow(6)
    return ((w*surprise.pow(power)) @ value).clamp_min_(0.).pow_(1./6.)


def lexical_evidence(x, q, entries, table, needed):
    result={}
    if "p" in needed:
        seen=pair_observed(x,table["flags"])
        missing=(seen-1.)*x.gt(1)[:,None]
        local=pair_previous(x,q.shape[-1])
        freq=table["hist"].float().sum(0).clamp_min(1.)
        expected=freq[x,None]*freq[None]/freq.sum()
        confidence=(expected/(expected+.05)).sqrt()
        result["p"]=missing*confidence*local.eq(0.).float()
        del seen,missing,local,expected,confidence
    if "t" in needed:
        result["t"]=witnessed_triples(x,table["keys"],q.size(-1)).float()
    if "v" in needed:
        # The upstream list contains the possible next symbols of an observed
        # context of length three. It is independent of the next input.
        mark=torch.zeros_like(q)
        if entries[0] is not None:
            rows,choices,_=entries[0]
            mark[rows.long(),choices.long()]=1.
        result["v"]=mark
    return result


def with_lexical(x, raw, evidence, table, name):
    if name=="original":return raw
    q=raw.clone()
    q[:,:2]-=math.log(256.)
    q=q.log_softmax(-1)
    if name=="separadores":return q
    if not name.startswith("tema-") or set(name[5:])-set("ptv"):
        raise ValueError("Unknown combination")
    suffix=name[5:]
    if "p" in suffix:q=q.add(evidence["p"],alpha=.4).log_softmax(-1)
    if "t" in suffix:
        surprise=((-q+2.)/6.).clamp(0.,2.)
        q=q.add(evidence["t"]*surprise,alpha=.15).log_softmax(-1)
    if "v" in suffix:q=q.add(evidence["v"],alpha=.075).log_softmax(-1)
    topic=topic_field(x,q,table["topics"],12,2)
    return q.add(topic,alpha=.075).log_softmax(-1)


class GolfoUltraAfinidadLexica(GolfoUltraForCausalLM):
    """Fixed shape for every prefix. No state persists across rows except the training index."""
    @torch.no_grad()
    def forward(self,input_ids,attention_mask=None,labels=None,**kwargs):
        active=torch.are_deterministic_algorithms_enabled()
        warn=torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            # CUDA can require this variable before Python starts. Without it
            # keep deterministic kernels where available and let torch warn.
            strict = not input_ids.is_cuda or os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8")
            torch.use_deterministic_algorithms(True, warn_only=not strict and (not active or warn))
            return self.fixed_forward(input_ids,labels)
        finally:
            torch.use_deterministic_algorithms(active,warn_only=warn)

    def _local_index(self, device):
        from pathlib import Path
        from safetensors.torch import load_file
        cache = getattr(self, "_lexical_index", None)
        if cache is None or cache["flags"].device != device:
            root = Path(self.config._name_or_path)
            if root.is_dir():
                path = root / "soporte.safetensors"
            else:
                from transformers.utils.hub import cached_file
                rev = getattr(self.config, "_commit_hash", None)
                if not rev:
                    raise ValueError("Load a local checkpoint or use a pinned HF revision")
                path = cached_file(str(root), "ck_100/soporte.safetensors", revision=rev)
            self._lexical_index = load_file(path, device=str(device))
        return self._lexical_index

    def fixed_forward(self,input_ids,labels):
        n = self.config.max_position_embeddings
        if self.training or input_ids.ndim!=2 or not (1<=input_ids.size(1)<=n==1000):
            raise ValueError("Fixed-shape evaluation expects between 1 and 1000 tokens")
        length=input_ids.size(1)
        outputs=[]
        table=self._local_index(input_ids.device)
        recipe=self.config.affinity
        name=self.config.lexical_rule
        for row in input_ids.split(1):
            ids=F.pad(row,(0,n-length),value=1) if length<n else row
            lookup=self.retrieve(ids)
            triple=affinity_mix(self,ids,lookup,recipe["routes"],recipe["early"])
            raw=affinity_correct(triple[0],affinity_effects(ids,triple),recipe["coeff"])[0]
            ref=lookup[0][-1]
            del lookup,triple
            need=name[5:] if name.startswith("tema-") else ""
            fields=lexical_evidence(ids[0],raw,ref,table,need)
            q=with_lexical(ids[0],raw,fields,table,name)[None]
            outputs.append(q[:,:length].clone() if length<n else q)
            del q,raw,ref,fields
        scores=outputs[0] if len(outputs)==1 else torch.cat(outputs)
        loss=None if labels is None else F.nll_loss(
            scores[:,:-1].reshape(-1,scores.size(-1)),labels[:,1:].reshape(-1))
        return GolfoUltraOutput(loss=loss,logits=scores)
