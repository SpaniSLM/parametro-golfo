"""Minigolfo GPT with routed value memories. No KV cache or external kernels."""

import hashlib
import shutil
from pathlib import Path
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel, PreTrainedTokenizerFast
from transformers.modeling_outputs import CausalLMOutput

from .configuration_mome import MoMEGolfoConfig

TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"


def layout(ids, attention_mask, eos, need_mask):
    """EOS is the prefix of the next document, including at a window boundary."""
    index = torch.arange(ids.size(1), device=ids.device)
    if attention_mask is not None and attention_mask.shape != ids.shape:
        raise ValueError("Expected attention_mask with the same shape as input_ids")
    valid = torch.ones_like(ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
    starts = valid & ids.eq(eos) if eos is not None else torch.zeros_like(valid)
    positions = (valid.long().cumsum(-1) - 1).clamp_min(0)
    positions = positions - (positions * starts).cummax(-1).values
    allow = None
    if need_mask or attention_mask is not None or eos is not None:
        docs = starts.long().cumsum(-1)
        allow = (index[:, None] >= index[None, :]) & valid[:, None, :]
        allow = allow & (docs[:, :, None] == docs[:, None, :])
        # A harmless self edge keeps padded query rows finite in softmax.
        allow = allow | (~valid[:, :, None] & (index[:, None] == index[None, :]))
    return positions, valid, allow


def bigram_hash(ids, valid, buckets, eos):
    """nanochat's two-prime hash, reserving the last row for missing history."""
    prev = F.pad(ids[:, :-1], (1, 0), value=eos)
    boundary = ~valid | ~F.pad(valid[:, :-1], (1, 0)) | ids.eq(eos) | prev.eq(eos)
    keys = ((36313 * ids) ^ (27191 * prev)) % (buckets - 1)
    return keys.masked_fill(boundary, buckets - 1)


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def memory_bank(cfg, rows, slots):
    bank = nn.Parameter(torch.empty(rows, slots, cfg.hidden_size // cfg.num_attention_heads))
    bound = cfg.memory_init or (3 / cfg.hidden_size) ** 0.5
    nn.init.uniform_(bank, -bound, bound)
    return bank


class MoMEValueBlock(nn.Module):
    """One shared slot bank across KV heads, independently routed per head."""

    def __init__(self, cfg, *, bigram=False):
        super().__init__()
        self.heads = cfg.num_key_value_heads
        self.slots = cfg.bigram_slots if bigram else cfg.mome_slots
        self.topk = cfg.bigram_topk if bigram else cfg.mome_topk
        self.router = nn.Linear(cfg.hidden_size, self.heads * self.slots)
        self.value_gate = nn.Linear(min(32, cfg.hidden_size), self.heads, bias=False)
        for p in (self.router.weight, self.router.bias, self.value_gate.weight):
            nn.init.zeros_(p)
        self.memory = None if bigram else memory_bank(cfg, cfg.vocab_size, self.slots)

    def forward(self, h, ids, bank=None):
        bank = self.memory if bank is None else bank
        scores = self.router(h).float().unflatten(-1, (self.heads, self.slots)).sigmoid()
        weights, chosen = scores.topk(self.topk, dim=-1, sorted=False)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-10)
        index = ids[..., None, None] * self.slots + chosen
        selected = F.embedding(index, bank.flatten(0, 1))
        mixture = (weights[..., None] * selected).sum(-2)
        gamma = 2 * self.value_gate(h[..., : self.value_gate.in_features]).float().sigmoid()
        return mixture * gamma[..., None]


class BigramMoMEBlock(MoMEValueBlock):
    """The parent model owns a single network-wide bank for all bigram layers."""

    def __init__(self, cfg):
        super().__init__(cfg, bigram=True)


class CanonConv(nn.Module):
    """Residual depthwise causal convolution with a per-token mask on each tap."""

    def __init__(self, width, kernel):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(kernel, width))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, h, positions, valid):
        out = h + self.weight[0] * h
        for lag in range(1, len(self.weight)):
            past = F.pad(h, (0, 0, lag, 0))[:, : h.size(1)]
            ok = valid & (positions >= lag) & F.pad(valid, (lag, 0))[:, : h.size(1)]
            out = out + past * self.weight[lag] * ok.unsqueeze(-1)
        return out


class CausalCopyPointerHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.query = nn.Linear(cfg.hidden_size, cfg.pointer_dim, bias=False)
        self.key = nn.Linear(cfg.hidden_size, cfg.pointer_dim, bias=False)
        self.gate = nn.Linear(cfg.hidden_size, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -3.0)

    def forward(self, h, logits, ids, allow, targets=None):
        # The current input is visible when predicting the next token.
        scores = self.query(h) @ self.key(h).transpose(1, 2)
        scores = scores.float() * self.query.out_features**-0.5
        copy = scores.masked_fill(~allow, -torch.inf).softmax(-1)
        gate = self.gate(h).float()
        lm = logits.float().log_softmax(-1)
        if targets is None:
            prob = torch.zeros_like(lm).scatter_add_(-1, ids[:, None, :].expand_as(copy), copy)
        else:
            # Training needs only p(y), avoiding a second [B,T,V] allocation.
            lm = lm.gather(-1, targets.unsqueeze(-1))
            prob = (copy * (ids[:, None, :] == targets[..., None])).sum(-1, keepdim=True)
        log_copy = prob.clamp_min(1e-38).log().masked_fill(prob == 0, -torch.inf)
        return torch.logaddexp(lm + F.logsigmoid(-gate), log_copy + F.logsigmoid(gate))


class Block(nn.Module):
    def __init__(self, cfg, i):
        super().__init__()
        d, mid = cfg.hidden_size, cfg.intermediate_size
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = d // self.heads
        self.kv_width = self.kv_heads * self.head_dim
        self.modern = cfg.modern
        norm = nn.RMSNorm if self.modern else nn.LayerNorm
        self.ln1, self.ln2 = norm(d, eps=1e-5), norm(d, eps=1e-5)
        self.qkv = nn.Linear(d, d + 2 * self.kv_width, bias=not self.modern)
        self.proj = nn.Linear(d, d, bias=not self.modern)
        self.up = nn.Linear(d, mid, bias=not self.modern)
        self.down = nn.Linear(mid, d, bias=not self.modern)
        if self.modern:
            self.ff_gate = nn.Linear(d, mid, bias=False)
        self.qk_norm = cfg.use_qk_norm
        self.g_proj = nn.Linear(d, d, bias=False) if cfg.use_gated_attention else None
        self.canon = CanonConv(d, cfg.canon_kernel) if cfg.use_canon else None
        self.x0_mix = nn.Parameter(torch.zeros(())) if i and cfg.use_x0 else None
        self.v0_mix = nn.Parameter(torch.zeros(())) if i and cfg.use_v0 else None
        self.skip = (
            nn.Parameter(torch.tensor(0.1))
            if cfg.use_unet and i >= (cfg.num_hidden_layers + 1) // 2
            else None
        )
        self.mome = self.bigram = None

    def forward(self, x, x0, v0, ids, hashes, bank, positions, valid, mask, cos, sin):
        b, t, d = x.shape
        if self.x0_mix is not None:
            x = x + self.x0_mix * x0
        h = self.ln1(x)
        if self.canon is not None:
            h = self.canon(h, positions, valid)
        q, k, v = (
            z.view(b, t, -1, self.head_dim)
            for z in self.qkv(h).split((d, self.kv_width, self.kv_width), dim=-1)
        )
        if self.v0_mix is not None:
            v = v + self.v0_mix.to(v.dtype) * v0
        if self.mome is not None:
            v = v + self.mome(h, ids).to(v.dtype)
        if self.bigram is not None:
            v = v + self.bigram(h, hashes, bank).to(v.dtype)
        if self.qk_norm:
            q, k = (F.rms_norm(z, (self.head_dim,), eps=1e-6) for z in (q, k))
        q, k = (rotate(z.transpose(1, 2), cos, sin).to(v.dtype) for z in (q, k))
        values = v.transpose(1, 2)
        if self.kv_heads != self.heads:
            repeat = self.heads // self.kv_heads
            k, values = (z.repeat_interleave(repeat, dim=1) for z in (k, values))
        a = F.scaled_dot_product_attention(q, k, values, attn_mask=mask, is_causal=mask is None)
        a = a.transpose(1, 2).reshape(b, t, d)
        if self.g_proj is not None:
            a = a * self.g_proj(h).sigmoid()
        x = x + self.proj(a)
        h = self.ln2(x)
        z = F.silu(self.ff_gate(h)) * self.up(h) if self.modern else F.gelu(self.up(h))
        return x + self.down(z), v


class MoMEGolfoForCausalLM(PreTrainedModel):
    config_class = MoMEGolfoConfig
    _no_split_modules: ClassVar = ["Block"]

    def __init__(self, config):
        super().__init__(config)
        cfg = config
        self.emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.num_hidden_layers))
        self.ln = (nn.RMSNorm if cfg.modern else nn.LayerNorm)(cfg.hidden_size, eps=1e-5)
        self.post_init()
        for name, p in self.named_parameters():
            if name.endswith((".proj.weight", ".down.weight")):
                nn.init.normal_(p, std=0.02 / (2 * cfg.num_hidden_layers) ** 0.5)
        # Construct extras last to preserve the same seeded backbone across ablations.
        # Training constructs on CPU. Keep the memory draws identical with and without a pointer.
        with torch.random.fork_rng(devices=[]):
            self.pointer = CausalCopyPointerHead(cfg) if cfg.use_pointer_head else None
        for i in cfg.mome_layers:
            self.blocks[i].mome = MoMEValueBlock(cfg)
        self.bigram_memory = (
            memory_bank(cfg, cfg.bigram_buckets, cfg.bigram_slots) if cfg.bigram_layers else None
        )
        for i in cfg.bigram_layers:
            self.blocks[i].bigram = BigramMoMEBlock(cfg)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def get_input_embeddings(self):
        return self.emb

    def set_input_embeddings(self, value):
        self.emb = value

    def forward(self, input_ids, attention_mask=None, labels=None, return_dict=None, targets=None, **kwargs):
        """Pass shifted targets for loss-only training, unshifted labels for HF."""
        cfg = self.config
        if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= cfg.max_position_embeddings:
            raise ValueError("Expected [batch, length] within configured context")
        if targets is not None and (labels is not None or targets.shape != input_ids.shape):
            raise ValueError("Expected only shifted targets matching input_ids")
        positions, valid, allow = layout(
            input_ids, attention_mask, cfg.eos_token_id if cfg.use_doc_mask else None, cfg.use_pointer_head
        )
        mask = None if allow is None else allow[:, None]
        hashes = (
            bigram_hash(input_ids, valid, cfg.bigram_buckets, cfg.eos_token_id)
            if self.bigram_memory is not None
            else None
        )
        dim = cfg.hidden_size // cfg.num_attention_heads
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, device=input_ids.device).float() / dim))
        angles = positions[:, None, :, None].float() * inv
        angles = torch.cat((angles, angles), -1)
        cos, sin = angles.cos(), angles.sin()
        x = x0 = self.emb(input_ids)
        v0 = None
        skips = []
        for i, block in enumerate(self.blocks):
            if block.skip is not None:
                x = x + block.skip * skips.pop()
            x, v = block(x, x0, v0, input_ids, hashes, self.bigram_memory, positions, valid, mask, cos, sin)
            if i == 0:
                v0 = v
            if cfg.use_unet and i < len(self.blocks) // 2:
                skips.append(x)
        h = self.ln(x)
        logits = F.linear(h, self.emb.weight)
        if self.pointer is not None:
            logits = self.pointer(h, logits, input_ids, allow, targets)
            if targets is not None:
                return -logits.mean()
        if targets is not None:
            return F.cross_entropy(logits.float().flatten(0, 1), targets.reshape(-1))
        loss = None
        if labels is not None:
            y = labels[:, 1:].masked_fill(~(valid[:, :-1] & valid[:, 1:]), -100)
            loss = F.cross_entropy(
                logits[:, :-1].float().flatten(0, 1), y.reshape(-1), reduction="sum"
            ) / y.ne(-100).sum().clamp_min(1)
        output = CausalLMOutput(loss=loss, logits=logits)
        return output.to_tuple() if return_dict is False else output


def export_hf_checkpoint(model, tokenizer_json_path, out_dir):
    src, out = Path(tokenizer_json_path), Path(out_dir)
    if hashlib.sha256(src.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Unexpected Minigolfo tokenizer digest")
    model.save_pretrained(out, safe_serialization=True)
    for name in ("configuration_mome.py", "modeling_mome.py"):
        shutil.copyfile(Path(__file__).with_name(name), out / name)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(src),
        bos_token="<bos>",
        eos_token="<eos>",
        model_max_length=1000,
        clean_up_tokenization_spaces=False,
    )
    tok.save_pretrained(out)
    shutil.copyfile(src, out / "tokenizer.json")
