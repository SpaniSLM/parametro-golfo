import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_dory2 import Dory2Config
except ImportError:
    from configuration_dory2 import Dory2Config

try:
    import transformers.configuration_utils as _tcu
    if not hasattr(_tcu, "PreTrainedConfig"):
        _tcu.PreTrainedConfig = _tcu.PretrainedConfig
    from fla.ops.gated_delta_product import chunk_gated_delta_product as _fla_chunk_gated_delta_product
except Exception:
    _fla_chunk_gated_delta_product = None


def _chunk_gated_delta_rule_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    chunk_size: int = 64,
) -> torch.Tensor:
    # S_t = exp(g_t) S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
    b, t_len, h, dk = q.shape
    dv = v.shape[-1]
    pad = (chunk_size - t_len % chunk_size) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
    t_pad = q.shape[1]
    n_chunks = t_pad // chunk_size
    orig_dtype = q.dtype

    q = q.float().transpose(1, 2).reshape(b, h, n_chunks, chunk_size, dk)
    k = k.float().transpose(1, 2).reshape(b, h, n_chunks, chunk_size, dk)
    v = v.float().transpose(1, 2).reshape(b, h, n_chunks, chunk_size, dv)
    g = g.float().transpose(1, 2).reshape(b, h, n_chunks, chunk_size)
    beta = beta.float().transpose(1, 2).reshape(b, h, n_chunks, chunk_size)

    g_cum = g.cumsum(dim=-1)
    # A_{i,j} = beta_i * exp(g_cum_i - g_cum_j) * (k_i . k_j) for j < i
    g_diff = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)
    tril_strict = torch.tril(torch.ones(chunk_size, chunk_size, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones(chunk_size, chunk_size, device=q.device, dtype=torch.bool), diagonal=0)
    eye = torch.eye(chunk_size, device=q.device, dtype=torch.float32)

    kkt = torch.matmul(k, k.transpose(-1, -2)) * torch.exp(g_diff) * beta.unsqueeze(-1)
    a_mat = eye + kkt.masked_fill(~tril_strict, 0.0)

    rhs_u = v * beta.unsqueeze(-1)
    rhs_w = k * (beta * torch.exp(g_cum)).unsqueeze(-1)
    rhs = torch.cat([rhs_u, rhs_w], dim=-1)
    sol = torch.linalg.solve_triangular(a_mat, rhs, upper=False, unitriangular=True)
    u_all, w_all = sol.split([dv, dk], dim=-1)

    q_exp = q * torch.exp(g_cum).unsqueeze(-1)
    intra_attn = (torch.matmul(q, k.transpose(-1, -2)) * torch.exp(g_diff)).masked_fill(~tril_incl, 0.0)
    g_end = g_cum[..., -1:]
    k_decay = k * torch.exp((g_end - g_cum).clamp(max=0.0)).unsqueeze(-1)
    decay_end = torch.exp(g_end).unsqueeze(-1)

    state = q.new_zeros(b, h, dv, dk)
    outs = []
    for c in range(n_chunks):
        v_new = u_all[:, :, c] - torch.matmul(w_all[:, :, c], state.transpose(-1, -2))
        o_c = (torch.matmul(q_exp[:, :, c], state.transpose(-1, -2)) + torch.matmul(intra_attn[:, :, c], v_new)) * scale
        outs.append(o_c)
        state = state * decay_end[:, :, c] + torch.matmul(v_new.transpose(-1, -2), k_decay[:, :, c])

    out = torch.cat(outs, dim=2)[:, :, :t_len, :].transpose(1, 2).contiguous()
    return out.to(orig_dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class Dory2Attention(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k[:, :, None, :, :].expand(b, self.num_kv_heads, rep, t, self.head_dim).reshape(b, self.num_heads, t, self.head_dim)
            v = v[:, :, None, :, :].expand(b, self.num_kv_heads, rep, t, self.head_dim).reshape(b, self.num_heads, t, self.head_dim)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))


class Dory2MLP(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).square())


class Dory2GatedDeltaProduct(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_v_dim = config.linear_value_head_dim
        self.head_k_dim = config.linear_key_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.num_householder = config.linear_num_householder
        self.rms_norm_eps = config.rms_norm_eps
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.conv_dim = self.num_householder * self.value_dim + (self.num_householder + 1) * self.key_dim
        self.in_proj = nn.Linear(
            config.hidden_size,
            (self.num_householder + 1) * (self.value_dim + self.key_dim + self.num_v_heads),
            bias=False,
        )
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32))
        self.A_log._no_weight_decay = True
        self.dt_bias._no_weight_decay = True
        self.norm_weight = nn.Parameter(torch.ones(self.value_dim))
        self.out_proj = nn.Linear(self.value_dim, config.hidden_size, bias=False)
        self._init_gdp_params()

    def _init_gdp_params(self) -> None:
        with torch.no_grad():
            a_val = torch.empty(self.num_v_heads, dtype=torch.float32).uniform_(1e-4, 16.0)
            self.A_log.copy_(torch.log(a_val))
            dt = torch.exp(torch.rand(self.num_v_heads, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            dt = dt.clamp(min=1e-4)
            # inv_softplus(dt) = dt + log(1 - exp(-dt))
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        m = self.num_householder
        hv, hk = self.num_v_heads, self.num_k_heads
        dv, dk = self.head_v_dim, self.head_k_dim

        proj = self.in_proj(x)
        dtype = proj.dtype
        z, mixed_qkv, b_raw, a_raw = proj.split(
            [self.value_dim, self.conv_dim, m * hv, hv], dim=-1
        )
        conv_in = F.pad(mixed_qkv.transpose(1, 2), (self.conv_kernel_size - 1, 0))
        conv_out = F.silu(self.conv1d(conv_in)).transpose(1, 2).to(dtype)

        v_raw, k_raw, q_raw = conv_out.split([m * self.value_dim, m * self.key_dim, self.key_dim], dim=-1)
        # g_t = -exp(A_log) * softplus(a_t + dt_bias)
        g = -torch.exp(self.A_log.float()) * F.softplus(a_raw.float() + self.dt_bias.float())
        beta_virt = torch.sigmoid(b_raw.view(b, t, m, hv).float()).reshape(b, t * m, hv)
        scale = dk ** -0.5

        if _fla_chunk_gated_delta_product is not None and x.is_cuda and dtype in (torch.bfloat16, torch.float16):
            v_virt = v_raw.view(b, t, m, hv, dv).reshape(b, t * m, hv, dv)
            k_virt = k_raw.view(b, t, m, hk, dk).reshape(b, t * m, hk, dk)
            q_real = q_raw.view(b, t, hk, dk)
            if hv != hk:
                rep = hv // hk
                k_virt = k_virt[:, :, :, None, :].expand(b, t * m, hk, rep, dk).reshape(b, t * m, hv, dk)
                q_real = q_real[:, :, :, None, :].expand(b, t, hk, rep, dk).reshape(b, t, hv, dk)
            o_real, _ = _fla_chunk_gated_delta_product(
                q_real.contiguous(),
                k_virt.contiguous(),
                v_virt.contiguous(),
                g=g.contiguous(),
                beta=beta_virt.to(dtype).contiguous(),
                num_householder=m,
                scale=scale,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
            )
            core_out = o_real.reshape(b, t, self.value_dim)
        else:
            v_virt = v_raw.view(b, t, m, hv, dv).reshape(b, t * m, hv, dv)
            k_f = k_raw.view(b, t, m, hk, dk).float()
            k_virt = (k_f * torch.rsqrt(k_f.square().sum(dim=-1, keepdim=True) + 1e-6)).to(dtype).reshape(b, t * m, hk, dk)
            q_f = q_raw.view(b, t, hk, dk).float()
            q_norm = (q_f * torch.rsqrt(q_f.square().sum(dim=-1, keepdim=True) + 1e-6)).to(dtype)
            q_virt = q_norm.new_zeros(b, t, m, hk, dk)
            q_virt[:, :, -1] = q_norm
            q_virt = q_virt.reshape(b, t * m, hk, dk)
            if hv != hk:
                rep = hv // hk
                q_virt = q_virt[:, :, :, None, :].expand(b, t * m, hk, rep, dk).reshape(b, t * m, hv, dk)
                k_virt = k_virt[:, :, :, None, :].expand(b, t * m, hk, rep, dk).reshape(b, t * m, hv, dk)
            g_virt = g.new_zeros(b, t, m, hv)
            g_virt[:, :, 0] = g
            g_virt = g_virt.reshape(b, t * m, hv)
            o_virt = _chunk_gated_delta_rule_torch(q_virt, k_virt, v_virt, g_virt, beta_virt, scale)
            core_out = o_virt.view(b, t, m, hv, dv)[:, :, -1].reshape(b, t, self.value_dim)

        # y = rms_norm(core_out * silu(z)) * norm_weight
        y = (core_out.float() * F.silu(z.float())).view(b, t, hk, -1)
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        normed = (y.view(b, t, self.value_dim) * self.norm_weight.float()).to(dtype)
        return self.out_proj(normed)


def _sinusoidal_embedding(value: float, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half, device=device, dtype=torch.float32) / half)
    args = value * freqs * 100.0
    return torch.cat([torch.cos(args), torch.sin(args)]).to(dtype)


class Dory2LoopConditioner(nn.Module):
    def __init__(self, cond_dim: int):
        super().__init__()
        self.cond_dim = cond_dim
        self.mlp = nn.Sequential(
            nn.Linear(2 * cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, progress: float, budget: float) -> torch.Tensor:
        ref = self.mlp[0].weight
        emb = torch.cat([
            _sinusoidal_embedding(progress, self.cond_dim, ref.device, ref.dtype),
            _sinusoidal_embedding(budget, self.cond_dim, ref.device, ref.dtype),
        ])
        return self.mlp(emb)


class Dory2LoopConditioning(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        h = config.hidden_size
        c = config.loop_conditioning_hidden_size
        r = config.loop_adapter_rank
        self.gamma_head = nn.Linear(c, h)
        self.beta_head = nn.Linear(c, h)
        self.gate_head = nn.Linear(c, h)
        self.down_proj = nn.Linear(h, r, bias=False) if r > 0 else None
        self.up_proj = nn.Linear(r, h, bias=False) if r > 0 else None
        self.adapter_gate = nn.Linear(c, r) if r > 0 else None
        self.zero_init_heads()

    def zero_init_heads(self) -> None:
        for mod in (self.gamma_head, self.beta_head, self.gate_head, self.adapter_gate):
            if mod is not None:
                nn.init.zeros_(mod.weight)
                nn.init.zeros_(mod.bias)

    def modulate(self, normed: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x_tilde = (1 + lambda(c)) * normed + mu(c); x_hat = x_tilde + A(g(c) * B x_tilde)
        scale = 1.0 + self.gamma_head(c)
        shift = self.beta_head(c)
        gate = 1.0 + self.gate_head(c)
        y = scale * normed + shift
        if self.up_proj is not None:
            y = y + self.up_proj(self.adapter_gate(c) * self.down_proj(y))
        return y, gate


class Dory2LoopSeam(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        h = config.hidden_size
        c = config.loop_conditioning_hidden_size
        self.exit_prior = getattr(config, "loop_exit_prior", "first_only")
        self.entry_norm = RMSNorm(h, eps=config.rms_norm_eps)
        self.entry_gamma = nn.Linear(c, h)
        self.entry_beta = nn.Linear(c, h)
        self.exit_gate = nn.Linear(c, h)
        self.input_mix = nn.Linear(c, h) if config.loop_input_mixing else None
        self.zero_init_heads()

    def zero_init_heads(self) -> None:
        for mod in (self.entry_gamma, self.entry_beta, self.exit_gate, self.input_mix):
            if mod is not None:
                nn.init.zeros_(mod.weight)
                nn.init.zeros_(mod.bias)

    def entry(self, loop_input: torch.Tensor, input_h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        # z_i = (1 + lambda_e(c)) * RMSNorm(s_tilde_i) + mu_e(c) + eta(c) * h_in
        out = (1.0 + self.entry_gamma(c)) * self.entry_norm(loop_input) + self.entry_beta(c)
        if self.input_mix is not None:
            out = out + self.input_mix(c) * input_h
        return out

    def exit(self, state: torch.Tensor, new_state: torch.Tensor, c: torch.Tensor, loop_idx: int) -> torch.Tensor:
        # s_i = s_{i-1} + (pi_i + g_exit(c)) * (new_state - s_{i-1})
        prior = 1.0 if (self.exit_prior == "ones" or loop_idx == 0) else 0.0
        return state + (prior + self.exit_gate(c)) * (new_state - state)


class Dory2StateUpdate(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.base_alpha_raw = nn.Parameter(torch.zeros(config.hidden_size))
        self.base_alpha_raw._no_weight_decay = True
        self.zero_init()

    def zero_init(self) -> None:
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.base_alpha_raw)

    def forward(self, state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor) -> torch.Tensor:
        # s_i = s_{i-1} + sigmoid(W s_tilde + b) * softplus(gamma) * (r_i - s_{i-1})
        beta = torch.sigmoid(self.proj(loop_input)) * F.softplus(self.base_alpha_raw)
        return state + beta * (new_state - state)


class Dory2DecoderLayer(nn.Module):
    def __init__(self, config: Dory2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.mixer = Dory2GatedDeltaProduct(config)
        elif self.layer_type == "full_attention":
            self.mixer = Dory2Attention(config)
        elif self.layer_type == "mlp":
            self.mixer = Dory2MLP(config)
        else:
            raise ValueError(f"Unknown layer_type: {self.layer_type}")
        has_rec = config.n_recurrent_layers > 0
        self.loop_conditioning = (
            Dory2LoopConditioning(config) if (has_rec and layer_idx >= config.n_input_layers) else None
        )

    def forward(self, x: torch.Tensor, c: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        if c is not None and self.loop_conditioning is not None:
            h, gate = self.loop_conditioning.modulate(h, c)
            return residual + gate * self.mixer(h)
        return residual + self.mixer(h)


class Dory2Model(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            Dory2DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm_f = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if config.n_recurrent_layers > 0:
            self.loop_conditioner = Dory2LoopConditioner(config.loop_conditioning_hidden_size)
            self.loop_seam = Dory2LoopSeam(config)
            self.state_update = Dory2StateUpdate(config)
        else:
            self.loop_conditioner = None
            self.loop_seam = None
            self.state_update = None

    def forward(
        self,
        input_ids: torch.Tensor,
        num_loops: Optional[int] = None,
        use_loop_conditioning: Optional[bool] = None,
        return_loop_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        cfg = self.config
        n_in = cfg.n_input_layers
        n_rec = cfg.n_recurrent_layers

        h = self.embed_tokens(input_ids)
        for i in range(n_in):
            h = self.layers[i](h)

        if n_rec == 0:
            out = self.norm_f(h)
            return (out, [h]) if return_loop_states else out

        k = cfg.n_recurrent_loops if num_loops is None else num_loops
        use_cond = cfg.use_loop_conditioning if use_loop_conditioning is None else use_loop_conditioning
        kmax = cfg.loop_conditioning_max_loops
        budget = min(k, kmax) / kmax

        input_h = h
        state = h
        loop_states = [state.detach()] if return_loop_states else None
        for loop_idx in range(k):
            loop_input = state + input_h
            c = self.loop_conditioner((loop_idx + 1) / k, budget) if use_cond else None
            x = self.loop_seam.entry(loop_input, input_h, c) if (use_cond and loop_idx > 0) else loop_input
            for i in range(n_in, n_in + n_rec):
                x = self.layers[i](x, c)
            new_state = self.state_update(state, x, loop_input)
            state = self.loop_seam.exit(state, new_state, c, loop_idx) if use_cond else new_state
            if return_loop_states:
                loop_states.append(state.detach())

        c_out = self.loop_conditioner(1.0, budget) if use_cond else None
        out = state
        for i in range(n_in + n_rec, cfg.num_hidden_layers):
            out = self.layers[i](out, c_out)
        normed = self.norm_f(out)
        return (normed, loop_states) if return_loop_states else normed


class Dory2ForCausalLM(PreTrainedModel):
    config_class = Dory2Config
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: Dory2Config):
        super().__init__(config)
        self.model = Dory2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def post_init(self) -> None:
        super().post_init()
        res_std = self.config.initializer_range / math.sqrt(2 * self.config.num_hidden_layers)
        with torch.no_grad():
            for layer in self.model.layers:
                if layer.layer_type == "full_attention":
                    nn.init.normal_(layer.mixer.o_proj.weight, 0.0, res_std)
                elif layer.layer_type == "linear_attention":
                    nn.init.normal_(layer.mixer.out_proj.weight, 0.0, res_std)
                    layer.mixer._init_gdp_params()
                    nn.init.ones_(layer.mixer.norm_weight)
                elif layer.layer_type == "mlp":
                    nn.init.normal_(layer.mixer.down_proj.weight, 0.0, res_std)
                if layer.loop_conditioning is not None:
                    layer.loop_conditioning.zero_init_heads()
            if self.model.loop_seam is not None:
                self.model.loop_seam.zero_init_heads()
            if self.model.state_update is not None:
                self.model.state_update.zero_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        num_loops: Optional[int] = None,
        use_loop_conditioning: Optional[bool] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        hidden = self.model(input_ids, num_loops=num_loops, use_loop_conditioning=use_loop_conditioning)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutputWithPast(loss=loss, logits=logits)


def count_unique_params(model: Dory2ForCausalLM) -> int:
    seen = set()
    total = 0
    for p in model.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total += p.numel()
    return total


def active_matmul_params(config: Dory2Config, k: int, use_cond: bool) -> dict[str, int]:
    d = config.hidden_size
    m = config.linear_num_householder
    vdim = config.linear_num_value_heads * config.linear_value_head_dim
    kdim = config.linear_num_key_heads * config.linear_key_head_dim
    hv = config.linear_num_value_heads

    def layer_p(t: str) -> int:
        if t == "linear_attention":
            return ((m + 1) * (vdim + kdim + hv) + vdim) * d + (m * vdim + (m + 1) * kdim) * config.linear_conv_kernel_dim
        if t == "full_attention":
            q = config.num_attention_heads * config.head_dim
            kv = config.num_key_value_heads * config.head_dim
            return (2 * q + 2 * kv) * d
        return 2 * d * config.intermediate_size

    n_in, n_rec = config.n_input_layers, config.n_recurrent_layers
    p_lm_head = config.vocab_size * d
    p_in = sum(layer_p(t) for t in config.layer_types[:n_in])
    if n_rec == 0:
        n_eff = p_lm_head + p_in
        n_gdp_eff = sum(1 for t in config.layer_types[:n_in] if t == "linear_attention")
        n_attn_eff = sum(1 for t in config.layer_types[:n_in] if t == "full_attention")
    else:
        p_rec = sum(layer_p(t) for t in config.layer_types[n_in : n_in + n_rec])
        p_out = sum(layer_p(t) for t in config.layer_types[n_in + n_rec :])
        p_su = d * d
        p_adapt_layer = 2 * d * config.loop_adapter_rank if use_cond else 0
        p_rec_step = p_rec + n_rec * p_adapt_layer + p_su
        p_out_step = p_out + config.n_output_layers * p_adapt_layer
        n_eff = p_lm_head + p_in + k * p_rec_step + p_out_step
        n_gdp_eff = (
            sum(1 for t in config.layer_types[:n_in] if t == "linear_attention")
            + k * sum(1 for t in config.layer_types[n_in : n_in + n_rec] if t == "linear_attention")
            + sum(1 for t in config.layer_types[n_in + n_rec :] if t == "linear_attention")
        )
        n_attn_eff = (
            sum(1 for t in config.layer_types[:n_in] if t == "full_attention")
            + k * sum(1 for t in config.layer_types[n_in : n_in + n_rec] if t == "full_attention")
            + sum(1 for t in config.layer_types[n_in + n_rec :] if t == "full_attention")
        )

    # GDP recurrence per token: (4m + 2) * H_v * d_v * d_k fwd FLOPs, x3 for fwd+bwd
    gdp_flops_per_tok = 3 * n_gdp_eff * (4 * m + 2) * hv * config.linear_value_head_dim * config.linear_key_head_dim
    # Causal attention QK^T + AV per token: 2 * T * H_q * head_dim fwd FLOPs, x3 for fwd+bwd
    attn_flops_per_tok = 3 * n_attn_eff * 2 * config.max_position_embeddings * config.num_attention_heads * config.head_dim

    return {
        "n_eff": n_eff,
        "flops_6nd_per_tok": 6 * n_eff,
        "flops_exact_per_tok": 6 * n_eff + gdp_flops_per_tok + attn_flops_per_tok,
    }
