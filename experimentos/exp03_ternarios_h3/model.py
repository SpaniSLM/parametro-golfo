"""GPT causal ternario (W1.58A16) compatible 100 % con GPTNeoXForCausalLM sin trust_remote_code."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

from ternary import TernaryLinear

ROOT = Path(__file__).resolve().parent.parent.parent


def rope_cache(length: int, head_dim: int, device: str | torch.device, base: float = 10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class TernaryBlock(nn.Module):
    def __init__(self, width: int, heads: int, mlp: int, split_qkv_alpha: bool = True, beta_flip: float = 0.05):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(width)
        self.ln2 = nn.LayerNorm(width)
        qkv_splits = (width, width, width) if split_qkv_alpha else (3 * width,)
        qkv_names = ("Q", "K", "V") if split_qkv_alpha else ("QKV",)
        self.qkv = TernaryLinear(width, 3 * width, bias=True, splits=qkv_splits, split_names=qkv_names, beta_flip=beta_flip)
        self.proj = TernaryLinear(width, width, bias=True, splits=(width,), split_names=("O",), beta_flip=beta_flip)
        self.up = TernaryLinear(width, mlp, bias=True, splits=(mlp,), split_names=("Up",), beta_flip=beta_flip)
        self.down = TernaryLinear(mlp, width, bias=True, splits=(width,), split_names=("Down",), beta_flip=beta_flip)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = (
            y.view(b, t, self.heads, c // self.heads).transpose(1, 2)
            for y in self.qkv(self.ln1(x)).chunk(3, -1)
        )
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, c))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class TernaryGPT(nn.Module):
    def __init__(
        self,
        vocab: int,
        layers: int,
        width: int,
        heads: int,
        mlp: int,
        context: int = 1000,
        split_qkv_alpha: bool = True,
        beta_flip: float = 0.05,
    ):
        super().__init__()
        self.vocab = vocab
        self.layers = layers
        self.width = width
        self.heads = heads
        self.mlp = mlp
        self.context = context
        self.split_qkv_alpha = split_qkv_alpha

        self.emb = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(
            TernaryBlock(width, heads, mlp, split_qkv_alpha=split_qkv_alpha, beta_flip=beta_flip)
            for _ in range(layers)
        )
        self.ln = nn.LayerNorm(width)
        cos, sin = rope_cache(context, width // heads, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "down.weight")):
                nn.init.normal_(p, 0.0, 0.02 / (2 * layers) ** 0.5)
        self.init_ternary_state()

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, TernaryLinear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, (nn.Linear, TernaryLinear)) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def ternary_modules(self) -> list[tuple[str, TernaryLinear]]:
        return [(name, m) for name, m in self.named_modules() if isinstance(m, TernaryLinear)]

    @torch.no_grad()
    def init_ternary_state(self) -> None:
        for _, m in self.ternary_modules():
            m.init_ternary_state()

    @torch.no_grad()
    def refresh_frozen_caches(self) -> None:
        for _, m in self.ternary_modules():
            m.refresh_frozen_cache()

    @torch.no_grad()
    def sync_ternary(self, delta: float = 0.0, diagnostics=None) -> None:
        record = diagnostics is not None
        for name, m in self.ternary_modules():
            st = m.sync_ternary(delta=delta, record_stats=record)
            if record:
                diagnostics.record_step(name, st)
        if record:
            diagnostics.step_done()

    @torch.no_grad()
    def mask_frozen_grads(self) -> None:
        for _, m in self.ternary_modules():
            m.mask_frozen_grads()

    @torch.no_grad()
    def restore_frozen_weights(self) -> None:
        for _, m in self.ternary_modules():
            m.restore_frozen_weights()

    @torch.no_grad()
    def apply_fixing_round(self, target_rho: float, lambda_f: float = 10.0, optimizer=None) -> int:
        total_new = 0
        for _, m in self.ternary_modules():
            total_new += m.apply_fixing_round(target_rho=target_rho, lambda_f=lambda_f, optimizer=optimizer)
        return total_new

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        t = idx.shape[1]
        x = self.emb(idx)
        for block in self.blocks:
            x = block(x, self.cos[:t], self.sin[:t])
        return F.linear(self.ln(x), self.emb.weight)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def n_ternary_params(model: TernaryGPT) -> int:
    return sum(m.weight.numel() for _, m in model.ternary_modules())


def save_hf(net: TernaryGPT, out: str | Path, tokenizer_path: Path | None = None) -> None:
    """Exporta los pesos ternarios efectivos (α·Q) a GPT-NeoX estándar de Hugging Face."""
    out = Path(out)
    cfg = GPTNeoXConfig(
        vocab_size=net.vocab,
        hidden_size=net.width,
        num_hidden_layers=net.layers,
        num_attention_heads=net.heads,
        intermediate_size=net.mlp,
        hidden_act="gelu",
        max_position_embeddings=net.context,
        use_parallel_residual=False,
        tie_word_embeddings=True,
        rope_theta=10000.0,
        rotary_pct=1.0,
        attention_bias=True,
        layer_norm_eps=1e-5,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        bos_token_id=0,
        eos_token_id=1,
    )

    new: dict[str, torch.Tensor] = {
        "gpt_neox.embed_in.weight": net.emb.weight.detach().float().cpu(),
        "gpt_neox.final_layer_norm.weight": net.ln.weight.detach().float().cpu(),
        "gpt_neox.final_layer_norm.bias": net.ln.bias.detach().float().cpu(),
    }

    for i, blk in enumerate(net.blocks):
        b = f"gpt_neox.layers.{i}."
        new[f"{b}input_layernorm.weight"] = blk.ln1.weight.detach().float().cpu()
        new[f"{b}input_layernorm.bias"] = blk.ln1.bias.detach().float().cpu()
        new[f"{b}post_attention_layernorm.weight"] = blk.ln2.weight.detach().float().cpu()
        new[f"{b}post_attention_layernorm.bias"] = blk.ln2.bias.detach().float().cpu()

        for mod, dst in [
            (blk.proj, "attention.dense"),
            (blk.up, "mlp.dense_h_to_4h"),
            (blk.down, "mlp.dense_4h_to_h"),
        ]:
            new[f"{b}{dst}.weight"] = mod.quantized_weight(torch.float32).detach().cpu()
            new[f"{b}{dst}.bias"] = mod.bias.detach().float().cpu()

        # Reordenar [Q|K|V] al formato intercalado por cabeza de GPT-NeoX
        qkv_w = blk.qkv.quantized_weight(torch.float32).detach().cpu()
        qkv_b = blk.qkv.bias.detach().float().cpu()
        head_dim = net.width // net.heads
        qkv_w = qkv_w.reshape(3, net.heads, head_dim, net.width).transpose(0, 1).reshape(3 * net.width, net.width)
        qkv_b = qkv_b.reshape(3, net.heads, head_dim).transpose(0, 1).reshape(3 * net.width)
        new[f"{b}attention.query_key_value.weight"] = qkv_w.contiguous()
        new[f"{b}attention.query_key_value.bias"] = qkv_b.contiguous()

    hf = GPTNeoXForCausalLM(cfg)
    missing, unexpected = hf.load_state_dict(new, strict=False)
    hf.tie_weights()
    assert not unexpected and set(missing) <= {"embed_out.weight", "lm_head.weight"}, (missing, unexpected)
    hf.save_pretrained(out)

    tok = tokenizer_path or (ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json")
    if tok.exists():
        PreTrainedTokenizerFast(
            tokenizer_file=str(tok),
            bos_token="<bos>",
            eos_token="<eos>",
            clean_up_tokenization_spaces=False,
        ).save_pretrained(out)


def verify_hf_ternary(hf_dir: str | Path, split_qkv_alpha: bool = True) -> dict:
    """Verifica que el checkpoint HF exportado sea exactamente ternario en todas las proyecciones."""
    hf = GPTNeoXForCausalLM.from_pretrained(hf_dir)
    cfg = hf.config
    heads = cfg.num_attention_heads
    head_dim = cfg.hidden_size // heads
    max_unique = 0
    zero_count = 0
    total_count = 0

    for i, layer in enumerate(hf.gpt_neox.layers):
        for name, tensor in [
            ("dense", layer.attention.dense.weight.detach()),
            ("up", layer.mlp.dense_h_to_4h.weight.detach()),
            ("down", layer.mlp.dense_4h_to_h.weight.detach()),
        ]:
            uniq = torch.unique(tensor)
            max_unique = max(max_unique, uniq.numel())
            if uniq.numel() > 3:
                raise AssertionError(f"Capa {i}.{name} tiene {uniq.numel()} valores únicos (> 3)")
            zero_count += int((tensor == 0).sum().item())
            total_count += tensor.numel()

        qkv = layer.attention.query_key_value.weight.detach()
        qkv_unpacked = qkv.reshape(heads, 3, head_dim, cfg.hidden_size).transpose(0, 1)
        if split_qkv_alpha:
            for p_idx, p_name in enumerate(("Q", "K", "V")):
                sl = qkv_unpacked[p_idx]
                uniq = torch.unique(sl)
                max_unique = max(max_unique, uniq.numel())
                if uniq.numel() > 3:
                    raise AssertionError(f"Capa {i}.{p_name} tiene {uniq.numel()} valores únicos (> 3)")
                zero_count += int((sl == 0).sum().item())
                total_count += sl.numel()
        else:
            uniq = torch.unique(qkv)
            max_unique = max(max_unique, uniq.numel())
            if uniq.numel() > 3:
                raise AssertionError(f"Capa {i}.QKV tiene {uniq.numel()} valores únicos (> 3)")
            zero_count += int((qkv == 0).sum().item())
            total_count += qkv.numel()

    return {
        "ok": True,
        "max_unique_per_projection": max_unique,
        "ternary_params": total_count,
        "p_0": round(zero_count / max(total_count, 1), 4),
    }
