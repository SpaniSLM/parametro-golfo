"""MoE ternario vectorizado (`F.grouped_mm`) con 3 reglas: votos, STE y Lagrangiano linealizado.

Replica exactamente la matemática del MoE de `david_morell` (`piloto/expertos.py` sobre
`baseline/model.py` commit `23154fc`), pero empaquetando los `n` expertos en tensores 3D
`(n, out, in)` para ejecutar `F.grouped_mm` en CUDA BF16 (idéntico bit a bit y ~4,5x más rápido):
  - `votos`: réplica exacta (`trits int8 + contador int8`, umbral=8, banda=0.25, escala fija).
  - `ste`: réplica exacta con latentes FP32 + AdamW (`absmean` por matriz).
  - `lagrangiano`: Proximal Linearized ADMM sin latentes (`trits int8 + dual_q int8 + log_alpha`).
"""
from __future__ import annotations

import importlib.util
import math
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
BASELINE_MODEL_PATH = ROOT / "baseline" / "model.py"


def _load_baseline_model():
    spec = importlib.util.spec_from_file_location("_parametro_golfo_baseline_model", BASELINE_MODEL_PATH)
    assert spec is not None and spec.loader is not None, f"No se pudo cargar {BASELINE_MODEL_PATH}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_baseline_model = _load_baseline_model()
GPT = _baseline_model.GPT
rotate = _baseline_model.rotate

try:
    from .modeling_moe_ternario import (
        MoETernarioConfig,
        MoETernarioForCausalLM,
        verify_hf_ternary,
    )
except ImportError:
    from modeling_moe_ternario import (  # type: ignore[no-redef]
        MoETernarioConfig,
        MoETernarioForCausalLM,
        verify_hf_ternary,
    )

DEFAULT_CFG = dict(
    d=640,
    capas=12,
    cabezas=10,
    h=512,
    compartido=768,
    k=2,
    n=32,
    vocab=16384,
    contexto=1000,
)


@torch.no_grad()
def actualizar_votos(
    trits: torch.Tensor,
    contador: torch.Tensor,
    grad: torch.Tensor,
    umbral: int = 8,
    banda: float = 0.25,
) -> int:
    """Actualización por votos por matriz (compatible con 2D `(out, in)` y 3D `(n, out, in)`)."""
    if not (1 <= umbral <= 126) or banda < 0:
        raise ValueError("Umbral o banda inválidos")
    if grad.shape != trits.shape or contador.shape != trits.shape:
        raise ValueError("Formas incompatibles")
    if not torch.isfinite(grad).all():
        raise ValueError("Gradiente no finito")
    dims = (-2, -1) if grad.ndim >= 2 else None
    rms = grad.float().square().mean(dim=dims, keepdim=True).sqrt()
    active = rms > 0.0
    voto = (-grad.sign() * (grad.abs() > banda * rms) * active).to(torch.int8)
    s = contador.to(torch.int16) + voto
    cruzado = (s.abs() >= umbral) & active
    prev = trits.clone()
    trits.add_((s.sign() * cruzado).to(torch.int8)).clamp_(-1, 1)
    contador.copy_(torch.where(active, s.masked_fill(cruzado, 0).to(torch.int8), contador))
    return int((trits != prev).sum().item())


class StackedDirectaVotos(nn.Module):
    """`n` matrices ternarias agrupadas en `(n, out, in)` para `votos`."""

    def __init__(self, n: int, entrada: int, salida: int):
        super().__init__()
        self.n, self.entrada, self.salida = n, entrada, salida
        t = torch.randint(-1, 2, (n, salida, entrada), dtype=torch.int8)
        self.register_buffer("trits", t)
        self.register_buffer("contador", torch.zeros_like(t))
        self.register_buffer("escala", torch.full((n, 1, 1), 1.0 / math.sqrt(2 * entrada), dtype=torch.float32))
        self._grad: torch.Tensor | None = None

    @torch.no_grad()
    def _acumular(self, g: torch.Tensor) -> torch.Tensor:
        if self._grad is None:
            self._grad = g.detach().float().clone()
        else:
            self._grad.add_(g.detach().float())
        return g

    def get_weight(self, dtype: torch.dtype) -> torch.Tensor:
        w = self.trits.to(dtype) * self.escala.to(dtype)
        if self.training and torch.is_grad_enabled():
            w.requires_grad_(True).register_hook(self._acumular)
        return w

    @torch.no_grad()
    def effective_weight(self) -> torch.Tensor:
        return self.trits.to(torch.float32) * self.escala

    @torch.no_grad()
    def step(self, umbral: int = 8, banda: float = 0.25) -> int:
        if self._grad is None:
            return 0
        flips = actualizar_votos(self.trits, self.contador, self._grad, umbral=umbral, banda=banda)
        self._grad = None
        return flips

    def descartar(self) -> None:
        self._grad = None


class StackedDirectaLagrangiano(nn.Module):
    """`n` matrices ternarias agrupadas en `(n, out, in)` con Proximal Linearized ADMM en int8."""

    def __init__(self, n: int, entrada: int, salida: int):
        super().__init__()
        self.n, self.entrada, self.salida = n, entrada, salida
        t = torch.randint(-1, 2, (n, salida, entrada), dtype=torch.int8)
        self.register_buffer("trits", t)
        self.register_buffer("dual_q", torch.zeros_like(t))
        self.log_alpha = nn.Parameter(
            torch.full((n, 1, 1), math.log(1.0 / math.sqrt(2 * entrada)), dtype=torch.float32)
        )
        self._grad: torch.Tensor | None = None

    @torch.no_grad()
    def _acumular(self, g: torch.Tensor) -> torch.Tensor:
        gb = g.detach().to(torch.bfloat16)
        if self._grad is None:
            self._grad = gb.clone()
        else:
            self._grad.add_(gb)
        return g

    def get_weight(self, dtype: torch.dtype) -> torch.Tensor:
        w = self.trits.to(dtype) * self.log_alpha.exp().to(dtype)
        if self.training and torch.is_grad_enabled():
            w.register_hook(self._acumular)
        return w

    @torch.no_grad()
    def effective_weight(self) -> torch.Tensor:
        return self.trits.to(torch.float32) * self.log_alpha.exp()

    @torch.no_grad()
    def step(
        self,
        lr_scale: float = 1.0,
        beta: float = 0.98,
        eta_dual: float = 0.20,
        clip_u: float = 3.0,
    ) -> int:
        if self._grad is None:
            return 0
        g = self._grad.float()
        if not torch.isfinite(g).all():
            raise ValueError("Gradiente no finito en StackedDirectaLagrangiano")
        rms = g.square().mean(dim=(-2, -1), keepdim=True).sqrt()
        active = rms > 0.0
        safe_rms = rms.clamp_min(1e-8)
        u = (-g / safe_rms).clamp(-clip_u, clip_u)
        e_tmp = beta * (self.dual_q.float() / 127.0) + (eta_dual * lr_scale) * u
        flip = ((e_tmp >= 1.0).to(torch.int8) - (e_tmp <= -1.0).to(torch.int8)) * active.to(torch.int8)
        t_new = (self.trits + flip).clamp(-1, 1)
        delta = (t_new - self.trits).to(torch.float32)
        flips = int((t_new != self.trits).sum().item())
        e_next = (e_tmp - delta).clamp(-1.0, 1.0)
        qf = e_next * 127.0
        q_floor = qf.floor()
        q_int = (q_floor + (torch.rand_like(qf) < (qf - q_floor)).float()).clamp(-127, 127).to(torch.int8)
        self.trits.copy_(torch.where(active, t_new, self.trits))
        self.dual_q.copy_(torch.where(active, q_int, self.dual_q))
        self._grad = None
        return flips

    @torch.no_grad()
    def clamp_alpha(self) -> None:
        self.log_alpha.clamp_(math.log(1e-4), math.log(1.0))

    def descartar(self) -> None:
        self._grad = None


class StackedConLatentesSTE(nn.Module):
    """`n` matrices con pesos latentes FP32 + STE (`absmean` independiente por experto)."""

    def __init__(self, n: int, entrada: int, salida: int):
        super().__init__()
        self.n, self.entrada, self.salida = n, entrada, salida
        self.weight = nn.Parameter(torch.empty(n, salida, entrada, dtype=torch.float32))
        nn.init.normal_(self.weight, 0.0, 0.02)

    def get_weight(self, dtype: torch.dtype) -> torch.Tensor:
        w = self.weight
        with torch.no_grad():
            a = w.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
            q = (w / a).round().clamp(-1, 1) * a
        return ((w - w.detach()) + q).to(dtype)

    @torch.no_grad()
    def effective_weight(self) -> torch.Tensor:
        w = self.weight
        a = w.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        return (w / a).round().clamp(-1, 1) * a


def _stacked_lineal(n: int, entrada: int, salida: int, modo: str) -> nn.Module:
    if modo == "votos":
        return StackedDirectaVotos(n, entrada, salida)
    if modo == "lagrangiano":
        return StackedDirectaLagrangiano(n, entrada, salida)
    if modo == "ste":
        return StackedConLatentesSTE(n, entrada, salida)
    raise ValueError(f"Modo desconocido: {modo}")


class ExpertoDenso(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.gate = nn.Linear(d, h, bias=False)
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoE(nn.Module):
    """MoE con rama común densa + `n` expertos agrupados (`F.grouped_mm` en CUDA BF16)."""

    def __init__(self, d: int, h: int = 512, compartido: int = 768, n: int = 32, k: int = 2, modo: str = "ste"):
        super().__init__()
        if not (2 <= k < n):
            raise ValueError("Se requiere 2 <= k < n")
        self.n, self.k, self.modo = n, k, modo
        self.router = nn.Linear(d, n, bias=True)
        self.comun = ExpertoDenso(d, compartido)
        self.gate = _stacked_lineal(n, d, h, modo)
        self.up = _stacked_lineal(n, d, h, modo)
        self.down = _stacked_lineal(n, h, d, modo)
        self.aux: torch.Tensor | None = None
        self.carga: torch.Tensor | None = None
        self.sonda_cb = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.reshape(-1, x.shape[-1])
        if not z.size(0):
            raise ValueError("Lote vacío")
        with torch.autocast(device_type=z.device.type, enabled=False):
            rb = None if self.router.bias is None else self.router.bias.float()
            scores = F.linear(z.float(), self.router.weight.float(), rb)
            val, idx = scores.topk(self.k, dim=-1)
            mezcla = val.softmax(-1)
            self.carga = torch.bincount(idx.flatten(), minlength=self.n)
            proporciones = self.carga.float() / idx.numel()
            self.aux = self.n * (proporciones * scores.softmax(-1).mean(0)).sum()

        orden = idx.flatten().argsort()
        filas = orden // self.k
        x_sorted = z.index_select(0, filas)
        salida = self.comun(z)

        use_grouped = z.is_cuda and hasattr(F, "grouped_mm") and (
            z.dtype == torch.bfloat16
            or (torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.bfloat16)
        )
        if use_grouped:
            mm_dtype = torch.bfloat16
            x_in = x_sorted.to(mm_dtype)
            w_g = self.gate.get_weight(mm_dtype)
            w_u = self.up.get_weight(mm_dtype)
            w_d = self.down.get_weight(mm_dtype)
            offs = self.carga.cumsum(0, dtype=torch.int32)
            g_out = F.grouped_mm(x_in, w_g.mT, offs=offs)
            u_out = F.grouped_mm(x_in, w_u.mT, offs=offs)
            h_out = F.silu(g_out) * u_out
            y_sorted = F.grouped_mm(h_out, w_d.mT, offs=offs)
            if self.sonda_cb is not None and y_sorted.requires_grad:
                c0 = int(self.carga[0].item())
                if c0 > 0:
                    self.sonda_cb(h_out[:c0], y_sorted, c0)
        else:
            mm_dtype = z.dtype
            w_g = self.gate.get_weight(mm_dtype)
            w_u = self.up.get_weight(mm_dtype)
            w_d = self.down.get_weight(mm_dtype)
            partes = []
            start = 0
            for e, c in enumerate(self.carga.tolist()):
                if c > 0:
                    xe = x_sorted[start : start + c]
                    he = F.silu(F.linear(xe, w_g[e])) * F.linear(xe, w_u[e])
                    ye = F.linear(he, w_d[e])
                    if e == 0 and self.sonda_cb is not None and ye.requires_grad:
                        self.sonda_cb(he, ye, c)
                    partes.append(ye)
                start += c
            y_sorted = torch.cat(partes, dim=0)

        masa = mezcla.flatten().index_select(0, orden).unsqueeze(1)
        salida = salida.index_add(0, filas, (y_sorted * masa).to(salida.dtype))
        return salida.reshape_as(x)


class BloqueMoE(nn.Module):
    """Adapta un `Block` de `baseline/model.py` sustituyendo el MLP por `MoE`."""

    def __init__(self, base: nn.Module, **kwargs):
        super().__init__()
        self.heads = base.heads
        self.ln1, self.ln2 = base.ln1, base.ln2
        self.qkv, self.proj = base.qkv, base.proj
        self.moe = MoE(base.proj.out_features, **kwargs)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape

        def heads(v: torch.Tensor) -> torch.Tensor:
            return v.reshape(b, t, self.heads, d // self.heads).transpose(1, 2)

        q, k, v = map(heads, self.qkv(self.ln1(x)).chunk(3, -1))
        q = rotate(q, cos, sin).to(v.dtype)
        k = rotate(k, cos, sin).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.moe(self.ln2(x))


def crear_modelo(
    modo: str = "ste",
    d: int = 640,
    capas: int = 12,
    cabezas: int = 10,
    vocab: int = 16384,
    contexto: int = 1000,
    **kwargs,
) -> GPT:
    if d % (2 * cabezas):
        raise ValueError("RoPE necesita dimensión par por cabeza")
    red = GPT(vocab=vocab, layers=capas, width=d, heads=cabezas, mlp=1, context=contexto)
    red.blocks = nn.ModuleList(BloqueMoE(b, modo=modo, **kwargs) for b in red.blocks)
    return red


@torch.no_grad()
def construir_emparejado(modo: str, cfg: dict | None = None, semilla: int = 101) -> GPT:
    """Empareja tronco, rutas, trits y escalas iniciales exactamente entre los 3 modos."""
    cfg = DEFAULT_CFG if cfg is None else cfg
    torch.manual_seed(semilla)
    net = crear_modelo(modo=modo, **cfg)
    gen = torch.Generator().manual_seed(semilla + 1)
    for m in net.modules():
        if isinstance(m, (StackedDirectaVotos, StackedDirectaLagrangiano, StackedConLatentesSTE)):
            amplitud = 1.0 / math.sqrt(2 * m.entrada)
            t = torch.randint(-1, 2, (m.n, m.salida, m.entrada), dtype=torch.int8, generator=gen)
            if isinstance(m, StackedDirectaVotos):
                m.trits.copy_(t)
                m.contador.zero_()
                m.escala.fill_(amplitud)
            elif isinstance(m, StackedDirectaLagrangiano):
                m.trits.copy_(t)
                m.dual_q.zero_()
                m.log_alpha.fill_(math.log(amplitud))
            else:
                p = (t != 0).float().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
                m.weight.copy_(t.float() * (amplitud / p))
        elif isinstance(m, nn.Linear):
            m.weight.uniform_(-1.0 / math.sqrt(m.in_features), 1.0 / math.sqrt(m.in_features), generator=gen)
            if m.bias is not None:
                m.bias.zero_()
    return net


def balance(red: nn.Module) -> torch.Tensor:
    return torch.stack([b.moe.aux for b in red.blocks]).mean()


def finalizar_expertos(
    red: nn.Module,
    modo: str,
    *,
    umbral: int = 8,
    banda: float = 0.25,
    lr_scale: float = 1.0,
    beta_dual: float = 0.98,
    eta_dual: float = 0.20,
    clip_u: float = 3.0,
    cancelar: bool = False,
) -> int:
    """Ejecuta un paso discreto en todas las matrices activas; devuelve total de flips."""
    if modo == "ste":
        return 0
    cls = StackedDirectaVotos if modo == "votos" else StackedDirectaLagrangiano
    capas = [m for m in red.modules() if isinstance(m, cls) and m._grad is not None]
    if cancelar:
        for m in capas:
            m.descartar()
        return 0
    if capas and not torch.stack([torch.isfinite(m._grad).all() for m in capas]).all():
        for m in capas:
            m.descartar()
        raise FloatingPointError("Gradiente no finito en expertos; lote descartado")
    flips = 0
    for m in capas:
        if modo == "votos":
            flips += m.step(umbral=umbral, banda=banda)
        else:
            flips += m.step(lr_scale=lr_scale, beta=beta_dual, eta_dual=eta_dual, clip_u=clip_u)
    return flips


def clamp_lagrangian_alphas(red: nn.Module) -> None:
    for m in red.modules():
        if isinstance(m, StackedDirectaLagrangiano):
            m.clamp_alpha()


def recuento(d: int = 640, capas: int = 12, vocab: int = 16384, h: int = 512, compartido: int = 768, n: int = 32, k: int = 2) -> dict:
    fijo = d * vocab + 2 * d + capas * (4 * d * d + 8 * d + (d + 1) * n + 3 * d * compartido)
    experto = capas * 3 * d * h
    return {
        "totales": fijo + n * experto,
        "activos": fijo + k * experto,
        "ternarizables": n * experto,
        "fijo": fijo,
    }


def recuento_y_memoria(net: nn.Module, cfg: dict | None = None, opt: torch.optim.Optimizer | None = None) -> dict:
    cfg = DEFAULT_CFG if cfg is None else cfg
    counts = recuento(**{k: v for k, v in cfg.items() if k not in ("cabezas", "contexto")})
    param_bytes = sum(p.numel() * p.element_size() for p in net.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in net.buffers())
    opt_bytes = 0
    if opt is not None:
        for state in opt.state.values():
            for v in state.values():
                if isinstance(v, torch.Tensor):
                    opt_bytes += v.numel() * v.element_size()
    emb_and_trunk_bytes = counts["fijo"] * 2
    inf_2b_mb = (emb_and_trunk_bytes + counts["ternarizables"] * 0.25) / 2**20
    inf_16b_mb = (emb_and_trunk_bytes + counts["ternarizables"] * 0.20) / 2**20
    return {
        **counts,
        "param_bytes": param_bytes,
        "buffer_bytes": buffer_bytes,
        "opt_bytes": opt_bytes,
        "estado_estatico_mib": (param_bytes + buffer_bytes + opt_bytes) / 2**20,
        "estado_estatico_gib": (param_bytes + buffer_bytes + opt_bytes) / 2**30,
        "inferencia_empaquetada_2b_mib": round(inf_2b_mb, 2),
        "inferencia_empaquetada_1p6b_mib": round(inf_16b_mb, 2),
    }


def trits_stats(net: nn.Module, init_trits: list[torch.Tensor] | None = None) -> dict:
    directas = [m for m in net.modules() if isinstance(m, (StackedDirectaVotos, StackedDirectaLagrangiano))]
    if directas:
        zeros = 0
        total = 0
        changed = 0 if init_trits is not None else None
        for idx, m in enumerate(directas):
            t = m.trits
            zeros += int((t == 0).sum().item())
            total += int(t.numel())
            if init_trits is not None:
                changed += int((t.cpu() != init_trits[idx]).sum().item())
        return {
            "p0": zeros / max(total, 1),
            "trits_distintos": changed,
            "pct_trits_distintos": None if changed is None else 100.0 * changed / max(total, 1),
        }

    stes = [m for m in net.modules() if isinstance(m, StackedConLatentesSTE)]
    zeros = 0
    total = 0
    changed = 0 if init_trits is not None else None
    with torch.no_grad():
        for idx, m in enumerate(stes):
            w = m.weight
            a = w.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
            codes = (w / a).round().clamp(-1, 1).to(torch.int8)
            zeros += int((codes == 0).sum().item())
            total += int(codes.numel())
            if init_trits is not None:
                changed += int((codes.cpu() != init_trits[idx]).sum().item())
    return {
        "p0": zeros / max(total, 1),
        "trits_distintos": changed,
        "pct_trits_distintos": None if changed is None else 100.0 * changed / max(total, 1),
    }


def snapshot_trits_cpu(net: nn.Module) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, (StackedDirectaVotos, StackedDirectaLagrangiano)):
                out.append(m.trits.detach().cpu().clone())
            elif isinstance(m, StackedConLatentesSTE):
                w = m.weight
                a = w.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
                out.append((w / a).round().clamp(-1, 1).to(torch.int8).cpu().clone())
    return out


def conflicto(votos: torch.Tensor, minimo: int = 8, acuerdo: float = 0.60, oposicion: float = 0.25):
    if votos.ndim != 4 or votos.size(0) < 3 or votos.size(2) < minimo:
        return None
    if not ((votos == -1) | (votos == 0) | (votos == 1)).all():
        raise ValueError("Votos fuera de dominio")
    media = votos.float().mean(2)
    mejor = None
    for i in range(media.size(1)):
        for j in range(i):
            a, b = media[:, i], media[:, j]
            op = ((a >= acuerdo) & (b <= -acuerdo)).all(0) | ((a <= -acuerdo) & (b >= acuerdo)).all(0)
            fraccion = op.float().mean().item()
            if fraccion >= oposicion and (mejor is None or fraccion > mejor[0]):
                mejor = fraccion, i, j
    return mejor


class SondaConflicto:
    """Sonda de conflicto sobre `down` del experto 0 (capa 0) en 3 ventanas con memoria acotada."""

    def __init__(self, moe: MoE, total_pasos: int, max_muestras_ventana: int = 1024):
        self.moe = moe
        self.paso = 0
        self.total_pasos = max(int(total_pasos), 3)
        self.max_muestras_ventana = int(max_muestras_ventana)
        self.win_len = max((self.total_pasos - 1) // 3, 1) if self.total_pasos <= 60 else max(self.total_pasos // 3, 1)
        self.datos: list[list[list[torch.Tensor]]] = [[[], []] for _ in range(3)]
        self.conteos = [[0, 0] for _ in range(3)]
        moe.sonda_cb = self.mirar

    def mirar(self, x_in: torch.Tensor, y_out: torch.Tensor, count: int) -> None:
        if not y_out.requires_grad or self.paso < 1:
            return
        if self.total_pasos <= 60 and self.paso > 3 * self.win_len:
            return
        ventana = min((self.paso - 1) // self.win_len, 2)
        if self.conteos[ventana][0] >= self.max_muestras_ventana and self.conteos[ventana][1] >= self.max_muestras_ventana:
            return
        x = x_in.detach()
        grupo = (x[:, 0] > 0).long()
        x4 = x[:, 1:5].float()

        def registrar(g: torch.Tensor) -> torch.Tensor:
            g0 = g[:count]
            grad = g0[:, :4].detach().float().unsqueeze(2) * x4.unsqueeze(1)
            grad = grad.flatten(1)
            corte = 0.25 * grad.square().mean(1, keepdim=True).sqrt()
            votos = (-grad.sign() * (grad.abs() > corte)).to(torch.int8)
            for i in (0, 1):
                rest = self.max_muestras_ventana - self.conteos[ventana][i]
                if rest <= 0:
                    continue
                sel = votos[grupo == i][: min(16, rest)]
                if sel.numel():
                    self.datos[ventana][i].append(sel.cpu())
                    self.conteos[ventana][i] += int(sel.size(0))
            return g

        y_out.register_hook(registrar)

    def cerrar(self) -> dict:
        self.moe.sonda_cb = None
        c = [
            [torch.cat(v) if v else torch.empty(0, 16, dtype=torch.int8) for v in par]
            for par in self.datos
        ]
        n = min(len(v) for par in c for v in par)
        if n < 8:
            return {"muestras_por_grupo": n, "estado": "insuficiente", "fraccion_si_supera_umbral": None}
        votos = torch.stack([
            torch.stack([v[torch.linspace(0, len(v) - 1, n).long()] for v in par])
            for par in c
        ])
        r = conflicto(votos)
        return {
            "muestras_por_grupo": n,
            "estado": "indicio" if r else "sin indicio",
            "fraccion_si_supera_umbral": None if r is None else round(float(r[0]), 6),
        }


@torch.no_grad()
def exportar_hf(
    net: GPT,
    cfg: dict,
    out_dir: str | Path,
    tok_path: str | Path | None = None,
    verificar: bool = True,
) -> dict | None:
    """Exporta el modelo MoE con pesos efectivos en BF16 (cero pesos latentes FP32)."""
    from transformers import PreTrainedTokenizerFast

    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    hf_cfg = MoETernarioConfig(
        vocab_size=cfg["vocab"],
        hidden_size=cfg["d"],
        num_hidden_layers=cfg["capas"],
        num_attention_heads=cfg["cabezas"],
        expert_intermediate_size=cfg["h"],
        shared_intermediate_size=cfg["compartido"],
        num_experts=cfg["n"],
        num_experts_per_tok=cfg["k"],
        max_position_embeddings=cfg["contexto"],
        rope_theta=10000.0,
        layer_norm_eps=1e-5,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=True,
        use_cache=False,
    )
    hf = MoETernarioForCausalLM(hf_cfg)
    hf.emb.weight.copy_(net.emb.weight.detach().to(torch.bfloat16).cpu())
    hf.ln.weight.copy_(net.ln.weight.detach().to(torch.bfloat16).cpu())
    hf.ln.bias.copy_(net.ln.bias.detach().to(torch.bfloat16).cpu())
    hf.tie_weights()

    for i, blk in enumerate(net.blocks):
        dst = hf.blocks[i]
        dst.ln1.weight.copy_(blk.ln1.weight.detach().to(torch.bfloat16).cpu())
        dst.ln1.bias.copy_(blk.ln1.bias.detach().to(torch.bfloat16).cpu())
        dst.ln2.weight.copy_(blk.ln2.weight.detach().to(torch.bfloat16).cpu())
        dst.ln2.bias.copy_(blk.ln2.bias.detach().to(torch.bfloat16).cpu())
        dst.qkv.weight.copy_(blk.qkv.weight.detach().to(torch.bfloat16).cpu())
        dst.qkv.bias.copy_(blk.qkv.bias.detach().to(torch.bfloat16).cpu())
        dst.proj.weight.copy_(blk.proj.weight.detach().to(torch.bfloat16).cpu())
        dst.proj.bias.copy_(blk.proj.bias.detach().to(torch.bfloat16).cpu())
        dst.moe.router.weight.copy_(blk.moe.router.weight.detach().to(torch.bfloat16).cpu())
        dst.moe.router.bias.copy_(blk.moe.router.bias.detach().to(torch.bfloat16).cpu())
        for proj in ("gate", "up", "down"):
            getattr(dst.moe.comun, proj).weight.copy_(
                getattr(blk.moe.comun, proj).weight.detach().to(torch.bfloat16).cpu()
            )
            w_eff = getattr(blk.moe, proj).effective_weight().to(torch.bfloat16).cpu()
            for e in range(cfg["n"]):
                getattr(dst.moe.expertos[e], proj).weight.copy_(w_eff[e])

    hf = hf.to(dtype=torch.bfloat16)
    hf.tie_weights()
    hf.save_pretrained(out, safe_serialization=True)

    src_modeling = Path(__file__).resolve().parent / "modeling_moe_ternario.py"
    dst_modeling = out / "modeling_moe_ternario.py"
    if not dst_modeling.exists():
        shutil.copy2(src_modeling, dst_modeling)

    tok_file = Path(tok_path) if tok_path is not None else ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    PreTrainedTokenizerFast(
        tokenizer_file=str(tok_file),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out)

    if verificar:
        return verify_hf_ternary(out)
    return None
