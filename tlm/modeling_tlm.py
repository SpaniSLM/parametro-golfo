"""Dense and sparse causal TLMs with a shared input/output matrix and no KV cache."""
import os
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel, PreTrainedTokenizerFast
from transformers.modeling_outputs import CausalLMOutput

from .configuration_tlm import TaperedLMConfig


def positions_and_mask(ids, attention_mask, eos_token_id):
    """Return compact positions and a broadcastable SDPA allow mask. EOS starts a document."""
    length = ids.shape[1]
    index = torch.arange(length, device=ids.device)
    if attention_mask is None and eos_token_id is None:
        return index, None
    if attention_mask is not None and attention_mask.shape != ids.shape:
        raise ValueError("Expected a [batch, length] attention_mask")
    valid = torch.ones_like(ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
    positions = (valid.long().cumsum(-1) - 1).clamp_min(0)
    allow = valid[:, None, :] & (index[:, None] >= index[None, :])
    if eos_token_id is not None:
        starts = valid & ids.eq(eos_token_id)
        docs = starts.long().cumsum(-1)
        allow = allow & (docs[:, :, None] == docs[:, None, :])
        positions = positions - (positions * starts).cummax(-1).values
    return positions, allow[:, None]


def rotary_tables(positions, dim, theta):
    inv = 1.0 / theta ** (torch.arange(0, dim, 2, device=positions.device).float() / dim)
    angles = positions.float().unsqueeze(-1) * inv
    if positions.ndim == 2:
        angles = angles.unsqueeze(1)
    angles = torch.cat((angles, angles), -1)
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


class Block(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.gated = config.arch == "tlm_gated"
        self.heads, self.kv_heads = config.num_attention_heads, config.num_key_value_heads
        d, mid = config.hidden_size, config.mlp_dims[index]
        self.head_dim = d // self.heads
        self.kv_width = self.kv_heads * self.head_dim
        if self.gated:
            self.ln1, self.ln2 = nn.RMSNorm(d, eps=1e-6), nn.RMSNorm(d, eps=1e-6)
            self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
            self.g_proj = nn.Linear(d, d, bias=False)
            self.gate_proj = nn.Linear(d, mid, bias=False)
            self.up_proj = nn.Linear(d, mid, bias=False)
            self.down_proj = nn.Linear(mid, d, bias=False)
        else:
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d + 2 * self.kv_width, bias=not self.gated)
        self.proj = nn.Linear(d, d, bias=not self.gated)
        if not self.gated:
            self.up, self.down = nn.Linear(d, mid), nn.Linear(mid, d)
        # The first block already receives x0 and produces v0.
        self.x0_mix = nn.Parameter(torch.zeros(())) if index and config.use_x0_residual else None
        self.v0_mix = nn.Parameter(torch.zeros(())) if index and config.use_value_residual else None

    def forward(self, x, cos, sin, mask, x0, v0):
        batch, length, d = x.shape
        if self.x0_mix is not None:
            x = torch.lerp(x, x0, self.x0_mix)
        h = self.ln1(x)
        q, k, v = (a.view(batch, length, -1, self.head_dim).transpose(1, 2)
                   for a in self.qkv(h).split((d, self.kv_width, self.kv_width), dim=-1))
        if self.gated:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.v0_mix is not None:
            v = torch.lerp(v, v0, self.v0_mix.to(v.dtype))
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)
        if self.kv_heads != self.heads:
            k = k.repeat_interleave(self.heads // self.kv_heads, dim=1)
            values = v.repeat_interleave(self.heads // self.kv_heads, dim=1)
        else:
            values = v
        a = F.scaled_dot_product_attention(q, k, values, attn_mask=mask, is_causal=mask is None)
        a = a.transpose(1, 2).reshape(batch, length, d)
        if self.gated:
            a = a * self.g_proj(h).sigmoid()
        x = x + self.proj(a)
        z = self.ln2(x)
        if self.gated:
            mlp = self.down_proj(F.silu(self.gate_proj(z)) * self.up_proj(z))
        else:
            mlp = self.down(F.gelu(self.up(z)))
        return x + mlp, v, mlp


def _sorted_swiglu(x, sizes, gate, up, down):
    # Unbind once so backward needn't scatter each slice into a full expert bank.
    parts = zip(x.split(sizes), gate.unbind(), up.unbind(), down.unbind())
    return torch.cat([F.linear(F.silu(F.linear(t, g)) * F.linear(t, u), w)
                      for t, g, u, w in parts])


def _grouped_swiglu(x, counts, gate, up, down):
    # Align every group, including empty ones, without reading counts on the host.
    # The final group absorbs unused padding so all tensor shapes are static.
    size = ((x.size(0) + 15) // 16 + counts.numel()) * 16
    padded = ((counts + 15) // 16).clamp_min(1) * 16
    extra = padded - counts
    shifts = extra.cumsum(0) - extra
    rows = torch.arange(x.size(0), device=x.device) + torch.repeat_interleave(
        shifts, counts, output_size=x.size(0))
    aligned = x.new_zeros(size, x.size(1)).index_copy_(0, rows, x)
    offsets = padded.cumsum(0, dtype=torch.int32)
    offsets[-1] = size

    def project(t, w):
        return torch._grouped_mm(t, w.to(t.dtype).transpose(-1, -2), offs=offsets)

    y = project(F.silu(project(aligned, gate)) * project(aligned, up), down)
    return y.index_select(0, rows)


@torch.compiler.disable
def _dispatch_sorted(x, counts, gate, up, down):
    # Isolate ragged splits and the optional private operator from Dynamo.
    bf16 = x.dtype == torch.bfloat16 or (
        torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16)
    if (not os.environ.get("TLM_DISABLE_GROUPED_MM")
            and x.is_cuda and bf16 and hasattr(torch, "_grouped_mm")
            and torch.cuda.get_device_capability(x.device)[0] >= 9
            and x.size(-1) % 16 == gate.size(1) % 16 == 0):
        try:
            return _grouped_swiglu(x.bfloat16(), counts, gate, up, down)
        except (RuntimeError, TypeError) as error:
            if isinstance(error, torch.cuda.OutOfMemoryError):
                raise
            # Private operator signatures and supported layouts vary by build.
    return _sorted_swiglu(x, counts.tolist(), gate, up, down)


class V2Block(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        d = cfg.hidden_size
        self.head_dim = d // cfg.num_attention_heads
        self.groups = cfg.num_attention_heads // cfg.num_key_value_heads
        self.ln1, self.ln2 = nn.RMSNorm(d, eps=1e-6), nn.RMSNorm(d, eps=1e-6)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d // self.groups, bias=False)
        self.v_proj = nn.Linear(d, d // self.groups, bias=False)
        self.g_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.canon = None
        if cfg.use_canon_conv:
            self.canon = nn.Conv1d(d, d, cfg.canon_kernel_size, groups=d, bias=False)
            nn.init.zeros_(self.canon.weight)
        self.x0_scale = nn.Parameter(torch.zeros(())) if index and cfg.use_x0_residual else None
        self.v0_logit = nn.Parameter(torch.full((), -2.0)) if index and cfg.use_value_residual else None
        self.skip_scale = (nn.Parameter(torch.zeros(()))
                           if cfg.use_unet_skip and index >= cfg.num_hidden_layers // 2 else None)
        self.moe = cfg.arch == "tlm_moe"
        if not self.moe:
            mid = cfg.mlp_dims[index]
            self.gate_proj = nn.Linear(d, mid, bias=False)
            self.up_proj = nn.Linear(d, mid, bias=False)
            self.down_proj = nn.Linear(mid, d, bias=False)
            return
        experts = cfg.moe_expert_counts[index]
        width, shared = cfg.moe_expert_dims[index], cfg.moe_shared_dims[index]
        self.top_k, self.router_act = cfg.moe_top_k, cfg.moe_router_act
        self.w_gate = nn.Parameter(torch.empty(experts, width, d))
        self.w_up = nn.Parameter(torch.empty(experts, width, d))
        self.w_down = nn.Parameter(torch.empty(experts, d, width))
        nn.init.normal_(self.w_gate, std=0.02)
        nn.init.normal_(self.w_up, std=0.02)
        self.shared_gate = nn.Linear(d, shared, bias=False)
        self.shared_up = nn.Linear(d, shared, bias=False)
        self.shared_down = nn.Linear(shared, d, bias=False)
        self.router = nn.Linear(d, experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(experts))
        self.register_buffer("router_counts", torch.zeros(experts, dtype=torch.long), persistent=False)

    def _canon(self, h, mask):
        # The SDPA subdiagonals already encode equal document IDs and valid keys.
        weights = self.canon.weight[:, 0].unbind(-1)
        out = h + h * weights[-1]
        for lag, w in enumerate(reversed(weights[:-1]), 1):
            shifted = h[:, :-lag]
            if mask is not None:
                valid = mask[:, 0].diagonal(-lag, -2, -1)
                shifted = shifted * valid.unsqueeze(-1)
            out = out + F.pad(shifted, (0, 0, lag, 0))[:, :h.size(1)] * w
        return out

    def _run_routed_experts(self, z, indices, weights, counts):
        order = indices.flatten().argsort()
        x = z.flatten(0, 1).index_select(0, order // self.top_k)
        routed = _dispatch_sorted(x, counts, self.w_gate, self.w_up, self.w_down)
        # Each position has exactly one writer. Restore token order before reducing k.
        restored = torch.empty_like(routed).index_copy_(0, order, routed)
        return (restored.view(*indices.shape, -1) * weights.to(routed.dtype).unsqueeze(-1)).sum(-2)

    @torch.compiler.disable
    def _routed_moe(self, z, attention_mask):
        with torch.autocast(device_type=z.device.type, enabled=False):
            logits = F.linear(z.float(), self.router.weight.float())
            scores = logits.sigmoid() if self.router_act == "sigmoid" else logits.softmax(-1)
            indices = (scores + self.router_bias.float()).topk(self.top_k, dim=-1).indices
            weights = scores.gather(-1, indices)
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
        with torch.no_grad():
            counts = torch.bincount(indices.flatten(), minlength=self.router_counts.numel())
        aux = None
        if self.training:
            # Switch-style balance per sequence. Ignore padding in the statistics.
            probs = scores / scores.sum(-1, keepdim=True).clamp_min(1e-6)
            valid = torch.ones_like(scores[..., :1]) if attention_mask is None else attention_mask.bool()[..., None]
            lengths = valid.sum(1).clamp_min(1)
            hits = torch.zeros_like(scores).scatter_(2, indices, 1.0)
            hits = (hits * valid).sum(1)
            with torch.no_grad():
                self.router_counts.add_(counts if attention_mask is None else hits.sum(0).long())
            mean_prob = (probs * valid).sum(1) / lengths
            mean_frac = hits / (lengths * self.top_k)
            aux = scores.size(-1) * (mean_prob * mean_frac).sum(-1).mean()
        return self._run_routed_experts(z, indices, weights, counts), aux

    def _moe(self, z, attention_mask):
        shared = self.shared_down(F.silu(self.shared_gate(z)) * self.shared_up(z))
        routed, aux = self._routed_moe(z, attention_mask)
        return shared + routed, aux

    def forward(self, x, cos, sin, mask, x0, v0, skip, attention_mask):
        if self.skip_scale is not None:
            x = x + self.skip_scale * skip
        if self.x0_scale is not None:
            x = x + self.x0_scale * x0
        h = self.ln1(x)
        if self.canon is not None:
            h = self._canon(h, mask)
        batch, length, d = h.shape
        q, k, v = (proj(h).view(batch, length, -1, self.head_dim).transpose(1, 2)
                   for proj in (self.q_proj, self.k_proj, self.v_proj))
        if self.v0_logit is not None:
            v = torch.lerp(v, v0, self.v0_logit.sigmoid().to(v.dtype))
        q = rotate(self.q_norm(q), cos, sin).to(v.dtype)
        k = rotate(self.k_norm(k), cos, sin).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k.repeat_interleave(self.groups, 1),
                                            v.repeat_interleave(self.groups, 1),
                                            attn_mask=mask, is_causal=mask is None)
        a = a.transpose(1, 2).reshape(batch, length, d) * self.g_proj(h).sigmoid()
        x = x + self.o_proj(a)
        z = self.ln2(x)
        aux = None
        if self.moe:
            mlp, aux = self._moe(z, attention_mask)
        else:
            mlp = self.down_proj(F.silu(self.gate_proj(z)) * self.up_proj(z))
        return x + mlp, v, mlp, aux


class TaperedLMForCausalLM(PreTrainedModel):
    config_class = TaperedLMConfig
    _no_split_modules = ["Block", "V2Block"]

    def __init__(self, config):
        super().__init__(config)
        self.emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.modern = config.arch in ("tlm_v2", "tlm_moe")
        block_cls = V2Block if self.modern else Block
        self.blocks = nn.ModuleList(block_cls(config, i) for i in range(config.num_hidden_layers))
        self.ln = (nn.LayerNorm(config.hidden_size) if config.arch == "baseline"
                   else nn.RMSNorm(config.hidden_size, eps=1e-6))
        self.post_init()
        if self.modern:
            std = 0.02 / (2 * config.num_hidden_layers) ** 0.5
            for block in self.blocks:
                nn.init.normal_(block.o_proj.weight, std=std)
                if block.moe:
                    nn.init.normal_(block.w_down, std=std * (config.moe_expert_dim / block.w_down.size(-1)) ** 0.5)
                    nn.init.normal_(block.shared_down.weight,
                                    std=std * (config.moe_shared_dim / block.shared_down.in_features) ** 0.5)
                else:
                    nn.init.normal_(block.down_proj.weight,
                                    std=std * (config.intermediate_size / block.down_proj.in_features) ** 0.5)
            return
        # Redraw residual projections last, in upstream parameter order.
        for name, p in self.named_parameters():
            if name.endswith((".proj.weight", ".down.weight", ".down_proj.weight")):
                nn.init.normal_(p, 0.0, 0.02 / (2 * config.num_hidden_layers) ** 0.5)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def get_input_embeddings(self):
        return self.emb

    def set_input_embeddings(self, value):
        self.emb = value

    @torch.no_grad()
    def update_router_biases(self):
        if not self.training or self.config.arch != "tlm_moe":
            return
        counts = torch.cat([b.router_counts for b in self.blocks])
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(counts)
        for block, load in zip(self.blocks, counts.split(self.config.moe_expert_counts)):
            delta = (load.float().mean() - load).sign()
            block.router_bias.add_(delta, alpha=self.config.moe_bias_lr)
            block.router_counts.zero_()

    def hidden(self, input_ids, attention_mask=None, observer=None):
        cfg = self.config
        if input_ids.size(1) > cfg.max_position_embeddings:
            raise ValueError("Context length exceeded")
        eos = cfg.eos_token_id if cfg.arch != "baseline" else None
        pos, mask = positions_and_mask(input_ids, attention_mask, eos)
        cos, sin = rotary_tables(pos, cfg.hidden_size // cfg.num_attention_heads, cfg.rope_theta)
        x = x0 = self.emb(input_ids)
        v0 = None
        skips = []
        aux_loss = None
        for i, block in enumerate(self.blocks):
            incoming = x
            if self.modern:
                skip = None
                if block.skip_scale is not None:
                    # For an odd number of layers the middle layer mirrors its input.
                    skip = skips.pop() if i >= (len(self.blocks) + 1) // 2 else x
                x, v, mlp, aux = block(x, cos, sin, mask, x0, v0, skip, attention_mask)
                if cfg.use_unet_skip and i < len(self.blocks) // 2:
                    skips.append(x)
                if aux is not None:
                    aux_loss = aux if aux_loss is None else aux_loss + aux
            else:
                x, v, mlp = block(x, cos, sin, mask, x0, v0)
            if i == 0 and cfg.use_value_residual:
                v0 = v
            if observer is not None:
                observer(i, incoming, x, mlp)
        if cfg.arch == "tlm_moe":
            self._last_aux_loss = aux_loss
        return x

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False,
                return_dict=None, **kwargs):
        h = self.hidden(input_ids, attention_mask)
        # Functional tying preserves the upstream state_dict exactly, with no duplicate key.
        logits = F.linear(self.ln(h), self.emb.weight)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), labels[:, 1:].reshape(-1))
        ce_loss = loss
        moe_training = self.training and self.config.arch == "tlm_moe"
        if moe_training and labels is not None and self.config.moe_aux_loss_coef > 0:
            loss = loss + self.config.moe_aux_loss_coef * self._last_aux_loss
        output = CausalLMOutput(loss=loss, logits=logits)
        if moe_training:
            output["aux_loss"] = self._last_aux_loss
            if ce_loss is not None:
                output["ce_loss"] = ce_loss
        return output.to_tuple() if return_dict is False else output


def export_hf_checkpoint(model, tokenizer_json_path, out_dir, *, state_dict=None):
    out = Path(out_dir)
    model.save_pretrained(out, safe_serialization=True, state_dict=state_dict)
    for name in ("configuration_tlm.py", "modeling_tlm.py", "schedules.py"):
        shutil.copyfile(Path(__file__).with_name(name), out / name)
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_json_path), bos_token="<bos>",
                                 eos_token="<eos>", clean_up_tokenization_spaces=False,
                                 model_max_length=model.config.max_position_embeddings)
    if (len(tok), tok.bos_token_id, tok.eos_token_id) != (16384, 0, 1):
        raise ValueError("Invalid Minigolfo tokenizer")
    tok.save_pretrained(out)
    # Keep the byte-identical official tokenizer, including its JSON formatting.
    shutil.copyfile(tokenizer_json_path, out / "tokenizer.json")
