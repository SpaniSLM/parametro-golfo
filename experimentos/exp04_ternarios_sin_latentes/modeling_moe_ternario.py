"""Modelo Hugging Face autocontenido para el MoE ternario de exp04.

Sin imports relativos para que `transformers` pueda cargarlo desde cualquier carpeta
de checkpoint con `trust_remote_code=True`. Replica en inferencia la arquitectura de
`david_morell` (`baseline/model.py` + `MoE` SwiGLU con rama común y expertos ternarios
`gate/up/down` sin bias).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


def _rope_cache(length: int, head_dim: int, device: torch.device | str, base: float = 10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class MoETernarioConfig(PretrainedConfig):
    model_type = "moe_ternario"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 640,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 10,
        expert_intermediate_size: int = 512,
        shared_intermediate_size: int = 768,
        num_experts: int = 32,
        num_experts_per_tok: int = 2,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        layer_norm_eps: float = 1e-5,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        tie_word_embeddings: bool = True,
        use_cache: bool = False,
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            expert_intermediate_size=expert_intermediate_size,
            shared_intermediate_size=shared_intermediate_size,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            layer_norm_eps=layer_norm_eps,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            use_cache=use_cache,
            **kwargs,
        )


class _SwiGLUExpert(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _MoELayer(nn.Module):
    def __init__(self, cfg: MoETernarioConfig):
        super().__init__()
        self.n = cfg.num_experts
        self.k = cfg.num_experts_per_tok
        d = cfg.hidden_size
        self.router = nn.Linear(d, self.n, bias=True)
        self.comun = _SwiGLUExpert(d, cfg.shared_intermediate_size)
        self.expertos = nn.ModuleList(
            _SwiGLUExpert(d, cfg.expert_intermediate_size) for _ in range(self.n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.reshape(-1, x.shape[-1])
        with torch.autocast(device_type=z.device.type, enabled=False):
            rb = None if self.router.bias is None else self.router.bias.float()
            scores = F.linear(z.float(), self.router.weight.float(), rb)
            val, idx = scores.topk(self.k, dim=-1)
            mezcla = val.softmax(-1)
            carga = torch.bincount(idx.flatten(), minlength=self.n)
        orden = idx.flatten().argsort()
        salida = self.comun(z)
        flat_mezcla = mezcla.flatten()
        for e, posiciones in enumerate(orden.split(carga.tolist())):
            if not posiciones.numel():
                continue
            filas = posiciones // self.k
            resultado = self.expertos[e](z.index_select(0, filas))
            masa = flat_mezcla.index_select(0, posiciones).unsqueeze(1)
            salida = salida.index_add(0, filas, (resultado * masa).to(salida.dtype))
        return salida.reshape_as(x)


class _MoEBlock(nn.Module):
    def __init__(self, cfg: MoETernarioConfig):
        super().__init__()
        d = cfg.hidden_size
        self.heads = cfg.num_attention_heads
        self.ln1 = nn.LayerNorm(d, eps=cfg.layer_norm_eps)
        self.ln2 = nn.LayerNorm(d, eps=cfg.layer_norm_eps)
        self.qkv = nn.Linear(d, 3 * d, bias=True)
        self.proj = nn.Linear(d, d, bias=True)
        self.moe = _MoELayer(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = (
            y.view(b, t, self.heads, c // self.heads).transpose(1, 2)
            for y in self.qkv(self.ln1(x)).chunk(3, -1)
        )
        cos_t = cos.to(dtype=q.dtype)
        sin_t = sin.to(dtype=q.dtype)
        q = _rotate(q, cos_t, sin_t).to(v.dtype)
        k = _rotate(k, cos_t, sin_t).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, c))
        return x + self.moe(self.ln2(x))


class MoETernarioForCausalLM(PreTrainedModel):
    config_class = MoETernarioConfig
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: MoETernarioConfig):
        super().__init__(config)
        self.emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(_MoEBlock(config) for _ in range(config.num_hidden_layers))
        self.ln = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        cos, sin = _rope_cache(
            config.max_position_embeddings,
            config.hidden_size // config.num_attention_heads,
            "cpu",
            base=config.rope_theta,
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.emb

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.emb = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def tie_weights(self) -> None:
        if getattr(self.config, "tie_word_embeddings", True):
            self.lm_head.weight = self.emb.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs,
    ) -> CausalLMOutput:
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("Se requiere relleno a la derecha (primer token válido).")
        t = input_ids.shape[1]
        if t > self.config.max_position_embeddings:
            raise ValueError(
                f"Longitud {t} supera max_position_embeddings={self.config.max_position_embeddings}"
            )
        x = self.emb(input_ids)
        cos = self.cos[:t]
        sin = self.sin[:t]
        for block in self.blocks:
            x = block(x, cos, sin)
        logits = self.lm_head(self.ln(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].float().contiguous().view(-1, logits.size(-1)),
                labels[:, 1:].contiguous().view(-1),
            )
        return CausalLMOutput(loss=loss, logits=logits)


def _load_checkpoint_tensors(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    single = checkpoint_dir / "model.safetensors"
    if single.is_file():
        from safetensors.torch import load_file
        return load_file(str(single), device="cpu")
    idx_file = checkpoint_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        from safetensors.torch import load_file
        idx = json.loads(idx_file.read_text(encoding="utf-8"))
        out: dict[str, torch.Tensor] = {}
        for shard in sorted(set(idx["weight_map"].values())):
            out.update(load_file(str(checkpoint_dir / shard), device="cpu"))
        return out
    bin_file = checkpoint_dir / "pytorch_model.bin"
    if bin_file.is_file():
        return torch.load(bin_file, map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"No se encontraron pesos HF en {checkpoint_dir}")


def verify_hf_ternary(checkpoint_dir: str | Path, tol: float = 1e-5) -> dict:
    """Verifica que todas las matrices de expertos tengan <= 3 valores únicos en {-α, 0, +α}."""
    ckpt = Path(checkpoint_dir)
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    layers = int(cfg["num_hidden_layers"])
    experts = int(cfg["num_experts"])
    sd = _load_checkpoint_tensors(ckpt)

    total = 0
    max_unique = 0
    zeros = 0
    elems = 0
    for i in range(layers):
        for e in range(experts):
            for proj in ("gate", "up", "down"):
                key = f"blocks.{i}.moe.expertos.{e}.{proj}.weight"
                if key not in sd:
                    raise KeyError(f"Falta clave de experto en checkpoint HF: {key}")
                w = sd[key].float()
                uniq = torch.unique(w)
                nu = int(uniq.numel())
                max_unique = max(max_unique, nu)
                if nu > 3:
                    raise AssertionError(
                        f"{key} tiene {nu} valores únicos (> 3): {uniq[:8].tolist()}"
                    )
                nz = uniq[uniq.abs() > tol]
                if nz.numel() > 0:
                    alpha = nz.abs().max()
                    if (nz.abs() - alpha).abs().max().item() > tol:
                        raise AssertionError(
                            f"{key} no es simétrica en {{-α, 0, +α}}: {uniq.tolist()}"
                        )
                zeros += int((w == 0).sum().item())
                elems += int(w.numel())
                total += 1

    expected = layers * experts * 3
    if total != expected:
        raise AssertionError(f"Se verificaron {total} matrices, se esperaban {expected}")

    return {
        "total_matrices": total,
        "max_unique": max_unique,
        "p0_global": zeros / max(elems, 1),
        "es_ternario_puro": True,
    }


MoETernarioConfig.register_for_auto_class()
MoETernarioForCausalLM.register_for_auto_class("AutoModelForCausalLM")
