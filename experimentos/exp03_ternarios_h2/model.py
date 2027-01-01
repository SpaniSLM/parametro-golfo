"""GPT causal ternario H2 compatible 100 % con GPTNeoXForCausalLM sin trust_remote_code."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

from ternary_h2 import H2Diagnostics, TernaryH2Linear

ROOT = Path(__file__).resolve().parent.parent.parent


def rope_cache(length: int, head_dim: int, device: str | torch.device, base: float = 10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class TernaryH2Block(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        mlp: int,
        split_qkv_alpha: bool = True,
        use_dual: bool = False,
        use_discrete_forward: bool = True,
    ):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(width)
        self.ln2 = nn.LayerNorm(width)
        qkv_splits = (width, width, width) if split_qkv_alpha else (3 * width,)
        qkv_names = ("Q", "K", "V") if split_qkv_alpha else ("QKV",)
        self.qkv = TernaryH2Linear(
            width, 3 * width, bias=True, splits=qkv_splits, split_names=qkv_names,
            use_dual=use_dual, use_discrete_forward=use_discrete_forward,
        )
        self.proj = TernaryH2Linear(
            width, width, bias=True, splits=(width,), split_names=("O",),
            use_dual=use_dual, use_discrete_forward=use_discrete_forward,
        )
        self.up = TernaryH2Linear(
            width, mlp, bias=True, splits=(mlp,), split_names=("Up",),
            use_dual=use_dual, use_discrete_forward=use_discrete_forward,
        )
        self.down = TernaryH2Linear(
            mlp, width, bias=True, splits=(width,), split_names=("Down",),
            use_dual=use_dual, use_discrete_forward=use_discrete_forward,
        )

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


class TernaryH2GPT(nn.Module):
    def __init__(
        self,
        vocab: int,
        layers: int,
        width: int,
        heads: int,
        mlp: int,
        context: int = 1000,
        split_qkv_alpha: bool = True,
        use_dual: bool = False,
        use_discrete_forward: bool = True,
        projector: str = "altmin",
    ):
        super().__init__()
        self.vocab = vocab
        self.layers = layers
        self.width = width
        self.heads = heads
        self.mlp = mlp
        self.context = context
        self.split_qkv_alpha = split_qkv_alpha
        self.use_dual = use_dual

        self.emb = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(
            TernaryH2Block(
                width, heads, mlp,
                split_qkv_alpha=split_qkv_alpha,
                use_dual=use_dual,
                use_discrete_forward=use_discrete_forward,
            )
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
        self.init_ternary_state(projector=projector)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, TernaryH2Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, (nn.Linear, TernaryH2Linear)) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def ternary_modules(self) -> list[tuple[str, TernaryH2Linear]]:
        return [(name, m) for name, m in self.named_modules() if isinstance(m, TernaryH2Linear)]

    @torch.no_grad()
    def init_ternary_state(self, projector: str = "altmin", altmin_iters: int = 3) -> None:
        for _, m in self.ternary_modules():
            m.init_ternary_state(projector=projector, altmin_iters=altmin_iters)

    @torch.no_grad()
    def set_discrete_forward(self, enabled: bool) -> None:
        for _, m in self.ternary_modules():
            m.set_discrete_forward(enabled)

    @torch.no_grad()
    def sync_euclidean(
        self,
        projector: str = "altmin",
        altmin_iters: int = 3,
        use_dual_shift: bool = False,
        diagnostics: H2Diagnostics | None = None,
    ) -> None:
        record = diagnostics is not None
        for _, m in self.ternary_modules():
            st = m.sync_euclidean(
                projector=projector,
                altmin_iters=altmin_iters,
                use_dual_shift=use_dual_shift,
                record_flips=record,
            )
            if record:
                diagnostics.record_step(st)
        if record:
            diagnostics.step_done()

    @torch.no_grad()
    def apply_proxquant(
        self,
        tau: float,
        projector: str = "altmin",
        altmin_iters: int = 3,
        diagnostics: H2Diagnostics | None = None,
    ) -> None:
        record = diagnostics is not None
        for _, m in self.ternary_modules():
            st = m.apply_proxquant(tau=tau, projector=projector, altmin_iters=altmin_iters)
            if record:
                diagnostics.record_step(st)
        if record:
            diagnostics.step_done()

    @torch.no_grad()
    def apply_admm_anchor(self, gamma: float) -> None:
        for _, m in self.ternary_modules():
            m.apply_admm_anchor(gamma=gamma)

    @torch.no_grad()
    def update_dual(self, beta_u: float = 1.0, rho_ratio: float = 1.0, u_clip_mult: float = 1.5) -> None:
        for _, m in self.ternary_modules():
            m.update_dual(beta_u=beta_u, rho_ratio=rho_ratio, u_clip_mult=u_clip_mult)

    @torch.no_grad()
    def sync_curvature_from_tokens(
        self,
        token_batch: torch.Tensor,
        mu: float = 0.5,
        hessian_ema: float = 0.7,
        max_tokens: int = 4096,
        block_size: int = 128,
        icd_sweeps: int = 0,
        act_order: bool = True,
        altmin_iters: int = 2,
        diagnostics: H2Diagnostics | None = None,
    ) -> list[dict]:
        """Ejecuta 1 pase forward `no_grad` sobre `net` (sin tocar `torch.compile`), recolecta X^T X
        submuestreado a `max_tokens` y proyecta las 48 matrices con Babai bloqueado + ICD opcional.
        """
        device = next(self.parameters()).device
        use_cuda = device.type == "cuda"
        mods = self.ternary_modules()
        gram_by_name: dict[str, torch.Tensor] = {}
        hooks = []

        def make_hook(mname: str):
            def pre_hook(_mod, inputs):
                x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                ntok = x.shape[0]
                if ntok > max_tokens:
                    stride = max(ntok // max_tokens, 1)
                    x = x[::stride][:max_tokens]
                xf = x.float()
                gram_by_name[mname] = (xf.T @ xf) / float(xf.shape[0])
            return pre_hook

        for name, mod in mods:
            hooks.append(mod.register_forward_pre_hook(make_hook(name)))

        was_training = self.training
        self.eval()
        try:
            inp = token_batch.to(device, non_blocking=use_cuda)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                _ = self(inp)
        finally:
            for h in hooks:
                h.remove()
            if was_training:
                self.train()

        all_infos: list[dict] = []
        for name, mod in mods:
            h_batch = gram_by_name.pop(name)
            st, infos = mod.sync_curvature(
                h_batch=h_batch,
                mu=mu,
                hessian_ema=hessian_ema,
                block_size=block_size,
                icd_sweeps=icd_sweeps,
                act_order=act_order,
                altmin_iters=altmin_iters,
            )
            if diagnostics is not None:
                diagnostics.record_step(st)
                diagnostics.record_curvature(infos)
            for info in infos:
                info["module"] = name
                all_infos.append(info)
        if diagnostics is not None:
            diagnostics.step_done()
        return all_infos

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        t = idx.shape[1]
        x = self.emb(idx)
        for block in self.blocks:
            x = block(x, self.cos[:t], self.sin[:t])
        return F.linear(self.ln(x), self.emb.weight)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def n_ternary_params(model: TernaryH2GPT) -> int:
    return sum(m.weight.numel() for _, m in model.ternary_modules())


def save_hf(net: TernaryH2GPT, out: str | Path, tokenizer_path: Path | None = None) -> None:
    """Exporta los pesos ternarios efectivos Z = α·T a GPT-NeoX estándar de Hugging Face."""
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
    """Verifica estrictamente <= 3 valores únicos por proyección (Q, K, V, O, Up, Down) en HF nativo."""
    hf = GPTNeoXForCausalLM.from_pretrained(hf_dir)
    cfg = hf.config
    heads = cfg.num_attention_heads
    head_dim = cfg.hidden_size // heads
    max_unique = 0
    zero_count = 0
    total_count = 0

    for i, layer in enumerate(hf.gpt_neox.layers):
        for name, tensor in [
            ("O", layer.attention.dense.weight.detach()),
            ("Up", layer.mlp.dense_h_to_4h.weight.detach()),
            ("Down", layer.mlp.dense_4h_to_h.weight.detach()),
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
