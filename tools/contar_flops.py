#!/usr/bin/env python3
"""Cuenta los FLOPs por token y calcula el presupuesto de Parámetro golfo.

Mide un paso completo (forward + backward) con ``torch.utils.flop_counter.FlopCounterMode``
bajo ``SDPBackend.MATH`` para que el resultado sea idéntico en CPU, CUDA y ``meta``, sin
descuentos por cuantización ni recomputación dependiente del backend de atención.

Operadores contabilizados: contracciones tensoriales registradas en ``FlopCounterMode``
(``mm``, ``addmm``, ``bmm``, ``convolution`` y ``scaled_dot_product_attention``). Las
operaciones elemento a elemento (normas, activaciones, RoPE) y recurrencias elemento a
elemento escritas en Python no son contabilizadas por ``FlopCounterMode``.

Desglosa el cómputo en:
- ``sin_atencion``: capas paramétricas (proyecciones lineales, MLP, convoluciones,
  repeticiones de bloques en modelos recurrentes/RLM y expertos activos en MoE). En el
  baseline denso coincide al >99,8 % con ``6 × N`` y es compatible con los presupuestos
  de minigolfo (3 × 10¹⁷) y golfo (1,2 × 10¹⁸).
- ``atencion_causal``: atención SDPA (convención 0,5 en atención causal cuadrada
  ``is_causal=True`` sin máscara externa).
- ``total_causal`` y ``total_bruto``: suma completa con atención.

Ejemplos desde la raíz del repositorio:
  python tools/contar_flops.py --baseline --etapa minigolfo
  python tools/contar_flops.py --baseline --etapa golfo
  python tools/contar_flops.py --modelo ruta/modelo.py:construir_modelo --etapa minigolfo
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.overrides import TorchFunctionMode
from torch.utils.flop_counter import FlopCounterMode, bmm_flop

ROOT = Path(__file__).resolve().parent.parent

VOCAB_OFICIAL = 16384
CTX_DEFECTO = 1000
LOTE_DEFECTO = 128
FILAS_POR_SHARD = 500_000
SHARDS_CORPUS = 4
FILAS_CORPUS = FILAS_POR_SHARD * SHARDS_CORPUS
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)

ETAPAS: dict[str, dict[str, int]] = {
    "minigolfo": {
        "presupuesto_flops": 3 * 10**17,
        "filas_referencia": 500_000,
    },
    "golfo": {
        "presupuesto_flops": 12 * 10**17,
        "filas_referencia": 2_000_000,
    },
}

BASELINE_KWARGS: dict[str, int] = {
    "vocab": VOCAB_OFICIAL,
    "layers": 12,
    "width": 768,
    "heads": 12,
    "mlp": 3072,
    "context": CTX_DEFECTO,
}


def _extraer_logits(salida: Any) -> torch.Tensor:
    """Extrae el tensor de logits de un Tensor, tupla o salida de Hugging Face."""
    if isinstance(salida, torch.Tensor):
        logits = salida
    elif hasattr(salida, "logits") and isinstance(salida.logits, torch.Tensor):
        logits = salida.logits
    elif isinstance(salida, (tuple, list)) and salida and isinstance(salida[0], torch.Tensor):
        logits = salida[0]
    else:
        raise TypeError(
            "El modelo debe devolver un Tensor de logits (B, T, V), una tupla (logits, ...) "
            "o un objeto con atributo .logits."
        )
    if logits.ndim != 3:
        raise ValueError(f"Se esperaban logits 3D (B, T, V), se recibió forma {tuple(logits.shape)}.")
    return logits


def _normalizar_forma_sdpa(t: torch.Tensor) -> tuple[tuple[int, ...], int, int, int]:
    """Devuelve (dims_lote, cabezas, longitud, dim) para tensores SDPA de 2D, 3D o >=4D."""
    if t.ndim == 2:
        return (), 1, t.shape[0], t.shape[1]
    if t.ndim == 3:
        return (), t.shape[0], t.shape[1], t.shape[2]
    if t.ndim >= 4:
        return tuple(t.shape[:-3]), t.shape[-3], t.shape[-2], t.shape[-1]
    raise ValueError(f"Se esperaba tensor SDPA de al menos 2D, se recibió {tuple(t.shape)}.")


def _sdpa_flops_exactos(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Any = None,
) -> tuple[int, int]:
    """Calcula FLOPs exactos de forward y backward de SDPA bajo SDPBackend.MATH.

    Soporta tensores 2D/3D/4D+, GQA, dimensiones distintas de Q/K (``d_q``) y V (``d_v``),
    y máscaras entrenables (``attn_mask.requires_grad``).
    """
    qb, h_q, s_q, d_q = _normalizar_forma_sdpa(query)
    kb, h_k, s_k, d_k = _normalizar_forma_sdpa(key)
    vb, h_v, s_v, d_v = _normalizar_forma_sdpa(value)
    b_qk_dims = torch.broadcast_shapes(qb, kb)
    b_pv_dims = torch.broadcast_shapes(b_qk_dims, vb)
    b_qk = math.prod(b_qk_dims) if b_qk_dims else 1
    b_pv = math.prod(b_pv_dims) if b_pv_dims else 1
    if h_k != h_v or d_q != d_k or s_k != s_v or h_q < h_k or h_q % h_k != 0:
        raise ValueError(
            f"Formas incompatibles en SDPA: q={tuple(query.shape)}, "
            f"k={tuple(key.shape)}, v={tuple(value.shape)}."
        )

    bh_qk = b_qk * h_q
    bh_pv = b_pv * h_q
    fwd = bmm_flop((bh_qk, s_q, d_q), (bh_qk, d_q, s_k)) + bmm_flop((bh_pv, s_q, s_k), (bh_pv, s_k, d_v))

    mask_grad = isinstance(attn_mask, torch.Tensor) and attn_mask.requires_grad
    bwd = 0
    if value.requires_grad:
        bwd += bmm_flop((bh_pv, s_k, s_q), (bh_pv, s_q, d_v))  # dV = P^T dO
    if query.requires_grad or key.requires_grad or mask_grad:
        bwd += bmm_flop((bh_pv, s_q, d_v), (bh_pv, d_v, s_k))  # dP = dO V^T
        if query.requires_grad:
            bwd += bmm_flop((bh_qk, s_q, s_k), (bh_qk, s_k, d_q))  # dQ = dS K
        if key.requires_grad:
            bwd += bmm_flop((bh_qk, d_q, s_q), (bh_qk, s_q, s_k))  # dK = dS^T Q
    return int(fwd), int(bwd)


_FUNCS_MATMUL = frozenset({
    torch.matmul,
    torch.Tensor.matmul,
    torch.Tensor.__matmul__,
    torch.bmm,
    torch.Tensor.bmm,
})
_FUNCS_SOFTMAX = frozenset({
    F.softmax,
    torch.softmax,
    torch.Tensor.softmax,
})
_FUNCS_PROPAGAR_SCORES = frozenset({
    torch.div, torch.Tensor.div, torch.Tensor.__truediv__,
    torch.mul, torch.Tensor.mul, torch.Tensor.__mul__,
    torch.add, torch.Tensor.add, torch.Tensor.__add__,
    torch.sub, torch.Tensor.sub, torch.Tensor.__sub__,
    torch.Tensor.masked_fill, torch.Tensor.masked_fill_,
    torch.where,
    torch.clamp, torch.Tensor.clamp,
    torch.tanh, torch.Tensor.tanh,
    torch.Tensor.to, torch.Tensor.type_as,
    torch.Tensor.float, torch.Tensor.half, torch.Tensor.bfloat16,
    torch.Tensor.contiguous,
})
_FUNCS_PROPAGAR_ATTN = frozenset({
    F.dropout, torch.dropout,
    torch.Tensor.to, torch.Tensor.type_as,
    torch.Tensor.float, torch.Tensor.half, torch.Tensor.bfloat16,
    torch.Tensor.contiguous,
})


def _bmm_flops_par(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int, int]:
    """Devuelve (fwd, bwd_a, bwd_b) en FLOPs para ``a @ b`` con tensores de >=3D."""
    ab, m, k = tuple(a.shape[:-2]), a.shape[-2], a.shape[-1]
    bb, k2, n = tuple(b.shape[:-2]), b.shape[-2], b.shape[-1]
    if k != k2:
        raise ValueError(f"Formas incompatibles en matmul: {tuple(a.shape)} y {tuple(b.shape)}.")
    b_dims = torch.broadcast_shapes(ab, bb)
    batch = math.prod(b_dims) if b_dims else 1
    fwd = int(bmm_flop((batch, m, k), (batch, k, n)))
    bwd_a = int(bmm_flop((batch, m, n), (batch, n, k))) if a.requires_grad else 0
    bwd_b = int(bmm_flop((batch, k, m), (batch, m, n))) if b.requires_grad else 0
    return fwd, bwd_a, bwd_b


class _RastreadorSDPA(TorchFunctionMode):
    """Intercepta SDPA (alias o nn.MultiheadAttention) y atención manual ``(q @ k^T) -> softmax -> @ v``."""

    def __init__(self) -> None:
        self.registros: list[dict[str, Any]] = []
        self._original = F.scaled_dot_product_attention
        self._en_sdpa = False
        self._scores: dict[int, tuple[torch.Tensor, dict[str, Any]]] = {}
        self._attns: dict[int, tuple[torch.Tensor, dict[str, Any]]] = {}

    def limpiar_cache(self) -> None:
        self._scores.clear()
        self._attns.clear()

    def _buscar_en_args(self, tabla: dict[int, tuple[torch.Tensor, dict[str, Any]]], args, kwargs):
        for v in args:
            if isinstance(v, torch.Tensor) and id(v) in tabla:
                return tabla[id(v)][1]
        for v in kwargs.values():
            if isinstance(v, torch.Tensor) and id(v) in tabla:
                return tabla[id(v)][1]
        return None

    def _ejecutar_sdpa(self, args, kwargs):
        query = args[0] if len(args) > 0 else kwargs["query"]
        key = args[1] if len(args) > 1 else kwargs["key"]
        value = args[2] if len(args) > 2 else kwargs["value"]
        attn_mask = args[3] if len(args) > 3 else kwargs.get("attn_mask")
        is_causal = args[5] if len(args) > 5 else kwargs.get("is_causal", False)

        fwd, bwd_potencial = _sdpa_flops_exactos(query, key, value, attn_mask=attn_mask)
        causal_cuadrada = (
            bool(is_causal) and attn_mask is None and query.shape[-2] == key.shape[-2]
        )
        registro: dict[str, Any] = {
            "origen": "sdpa",
            "fwd": fwd,
            "bwd_potencial": bwd_potencial,
            "bwd_ejecutado": 0,
            "factor_causal": 0.5 if causal_cuadrada else 1.0,
            "is_causal": bool(is_causal),
        }
        self.registros.append(registro)

        self._en_sdpa = True
        try:
            out = self._original(*args, **kwargs)
        finally:
            self._en_sdpa = False

        if isinstance(out, torch.Tensor) and out.requires_grad and bwd_potencial > 0:
            def _en_backward(_grad, reg=registro):
                reg["bwd_ejecutado"] += reg["bwd_potencial"]

            out.register_hook(_en_backward)
        return out

    def __enter__(self):
        super().__enter__()

        def _wrapper(*args, **kwargs):
            if self._en_sdpa:
                return self._original(*args, **kwargs)
            return self._ejecutar_sdpa(args, kwargs)

        F.scaled_dot_product_attention = _wrapper
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        F.scaled_dot_product_attention = self._original
        self.limpiar_cache()
        return super().__exit__(exc_type, exc_val, exc_tb)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is self._original and not self._en_sdpa:
            return self._ejecutar_sdpa(args, kwargs)

        out = func(*args, **kwargs)
        if self._en_sdpa or not isinstance(out, torch.Tensor):
            return out

        if func in _FUNCS_MATMUL and len(args) >= 2:
            a, b = args[0], args[1]
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim >= 3 and b.ndim >= 3:
                if id(a) in self._attns:
                    info_qk = self._attns[id(a)][1]
                    fwd_pv, bwd_attn, bwd_v = _bmm_flops_par(a, b)
                    registro: dict[str, Any] = {
                        "origen": "manual",
                        "fwd": info_qk["fwd_qk"] + fwd_pv,
                        "bwd_potencial": info_qk["bwd_qk"] + bwd_attn + bwd_v,
                        "bwd_ejecutado": 0,
                        "factor_causal": 1.0,
                        "is_causal": False,
                    }
                    self.registros.append(registro)

                    scores_t = info_qk["scores_tensor"]
                    bwd_qk = info_qk["bwd_qk"]
                    if isinstance(scores_t, torch.Tensor) and scores_t.requires_grad and bwd_qk > 0:
                        def _en_bwd_qk(_grad, reg=registro, val=bwd_qk):
                            reg["bwd_ejecutado"] += val

                        scores_t.register_hook(_en_bwd_qk)

                    bwd_pv = bwd_attn + bwd_v
                    if out.requires_grad and bwd_pv > 0:
                        def _en_bwd_pv(_grad, reg=registro, val=bwd_pv):
                            reg["bwd_ejecutado"] += val

                        out.register_hook(_en_bwd_pv)
                else:
                    fwd_qk, bwd_q, bwd_k = _bmm_flops_par(a, b)
                    self._scores[id(out)] = (
                        out,
                        {
                            "scores_tensor": out,
                            "fwd_qk": fwd_qk,
                            "bwd_qk": bwd_q + bwd_k,
                        },
                    )
        elif func in _FUNCS_SOFTMAX:
            info = self._buscar_en_args(self._scores, args, kwargs)
            if info is not None:
                self._attns[id(out)] = (out, info)
        elif func in _FUNCS_PROPAGAR_SCORES:
            info = self._buscar_en_args(self._scores, args, kwargs)
            if info is not None:
                self._scores[id(out)] = (out, info)
            elif func in _FUNCS_PROPAGAR_ATTN:
                info_a = self._buscar_en_args(self._attns, args, kwargs)
                if info_a is not None:
                    self._attns[id(out)] = (out, info_a)
        elif func in _FUNCS_PROPAGAR_ATTN:
            info_a = self._buscar_en_args(self._attns, args, kwargs)
            if info_a is not None:
                self._attns[id(out)] = (out, info_a)

        return out


def _tiene_checkpoint_reentrante(tensor: torch.Tensor) -> bool:
    """Comprueba si el grafo de autograd contiene CheckpointFunctionBackward."""
    if tensor.grad_fn is None:
        return False
    pendientes = [tensor.grad_fn]
    vistos: set[int] = set()
    while pendientes:
        fn = pendientes.pop()
        if fn is None or id(fn) in vistos:
            continue
        vistos.add(id(fn))
        if type(fn).__name__ == "CheckpointFunctionBackward":
            return True
        for nxt, _ in getattr(fn, "next_functions", ()):
            if nxt is not None:
                pendientes.append(nxt)
    return False


def contar_parametros(modelo: torch.nn.Module) -> dict[str, int]:
    """Cuenta parámetros totales y entrenables sin duplicar pesos compartidos."""
    vistos: set[int] = set()
    totales = 0
    entrenables = 0
    for p in modelo.parameters():
        pid = id(p)
        if pid in vistos:
            continue
        vistos.add(pid)
        n = p.numel()
        totales += n
        if p.requires_grad:
            entrenables += n
    return {"totales": totales, "entrenables": entrenables}


def _resolver_dispositivo(
    modelo: torch.nn.Module,
    dispositivo: str | torch.device | None,
) -> torch.device:
    """Valida que parámetros y buffers estén en el dispositivo sin mutar el modelo."""
    primer_param = next(modelo.parameters())
    if dispositivo is None:
        dev = primer_param.device
    else:
        dev = torch.device(dispositivo)
        if dev.type == "cuda" and dev.index is None:
            if primer_param.device.type == "cuda":
                dev = primer_param.device
            elif torch.cuda.is_available():
                dev = torch.device("cuda", torch.cuda.current_device())
            else:
                dev = torch.device("cuda", 0)

    for nombre, p in modelo.named_parameters():
        if p.device != dev:
            raise ValueError(
                f"El parámetro '{nombre}' está en {p.device}, pero se pidió medir en {dev}. "
                "Construye o mueve el modelo antes de llamar a medir_flops (evita destruir pesos con meta)."
            )
    for nombre, buf in modelo.named_buffers():
        if buf.device != dev:
            raise ValueError(
                f"El buffer '{nombre}' está en {buf.device}, pero los parámetros están en {dev}. "
                f"Mueve el modelo completo con modelo.to({str(dev)!r}) antes de medir."
            )
    return dev


def medir_flops(
    modelo: torch.nn.Module,
    *,
    contexto: int = CTX_DEFECTO,
    vocab: int = VOCAB_OFICIAL,
    batch_size: int = 1,
    dispositivo: str | torch.device | None = None,
    semilla: int = 101,
) -> dict[str, Any]:
    """Mide los FLOPs de un paso (forward + backward) sin alterar el estado del modelo."""
    if contexto < 1 or vocab < 1 or batch_size < 1:
        raise ValueError("contexto, vocab y batch_size deben ser positivos.")

    params_info = contar_parametros(modelo)
    if params_info["totales"] == 0:
        raise ValueError("El modelo no tiene parámetros.")

    dev = _resolver_dispositivo(modelo, dispositivo)

    # Preserva modos por submódulo, gradientes previos, todos los buffers (BatchNorm,
    # InstanceNorm, spectral_norm, etc.) y pesos de Embedding/EmbeddingBag con max_norm.
    modos_previos = {m: m.training for m in modelo.modules()}
    grads_previos = {p: p.grad for p in modelo.parameters() if p.grad is not None}
    tensores_restaurar: list[tuple[torch.Tensor, torch.Tensor]] = []
    if dev.type != "meta":
        vistos_restore: set[int] = set()
        for buf in modelo.buffers():
            if id(buf) not in vistos_restore:
                vistos_restore.add(id(buf))
                tensores_restaurar.append((buf, buf.detach().clone()))
        for m in modelo.modules():
            if isinstance(m, (torch.nn.Embedding, torch.nn.EmbeddingBag)) and m.max_norm is not None:
                if id(m.weight) not in vistos_restore:
                    vistos_restore.add(id(m.weight))
                    tensores_restaurar.append((m.weight, m.weight.detach().clone()))

    rastreador = _RastreadorSDPA()
    reentrante_detectado = False
    grads_presentes = False

    try:
        modelo.train()
        for p in modelo.parameters():
            p.grad = None

        if dev.type == "meta":
            x = torch.empty((batch_size, contexto), dtype=torch.long, device=dev)
            y = torch.empty((batch_size, contexto), dtype=torch.long, device=dev)
        else:
            gen = torch.Generator(device="cpu").manual_seed(semilla)
            x = torch.randint(0, vocab, (batch_size, contexto), dtype=torch.long, generator=gen).to(dev)
            y = torch.randint(0, vocab, (batch_size, contexto), dtype=torch.long, generator=gen).to(dev)

        with torch.random.fork_rng(devices=None):
            torch.manual_seed(semilla)
            with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
                with rastreador, FlopCounterMode(display=False) as fc_fwd:
                    salida = modelo(x)
                    logits = _extraer_logits(salida)
                fwd_total = int(fc_fwd.get_total_flops())
                fwd_ops = {
                    str(k): int(v) for k, v in fc_fwd.get_flop_counts().get("Global", {}).items()
                }

                if logits.shape[:2] != (batch_size, contexto):
                    raise ValueError(
                        f"Los logits deben tener prefijo {(batch_size, contexto)}, "
                        f"se recibió {tuple(logits.shape)}."
                    )

                if params_info["entrenables"] > 0 and not logits.requires_grad:
                    raise ValueError(
                        "Los logits no tienen grafo de gradientes pese a haber parámetros entrenables "
                        "(comprueba que no haya torch.no_grad() ni tensores desconectados)."
                    )

                reentrante_detectado = _tiene_checkpoint_reentrante(logits)

                if logits.requires_grad:
                    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
                    with FlopCounterMode(display=False) as fc_bwd:
                        loss.backward()
                    bwd_total = int(fc_bwd.get_total_flops())
                    bwd_ops = {
                        str(k): int(v)
                        for k, v in fc_bwd.get_flop_counts().get("Global", {}).items()
                    }
                else:
                    bwd_total = 0
                    bwd_ops = {}

        grads_presentes = any(p.grad is not None for p in modelo.parameters() if p.requires_grad)
    finally:
        for p in modelo.parameters():
            p.grad = grads_previos.get(p)
        for mod, was_training in modos_previos.items():
            mod.train(was_training)
        with torch.no_grad():
            for tensor, copia in tensores_restaurar:
                tensor.copy_(copia)

    if params_info["entrenables"] > 0 and not grads_presentes:
        raise ValueError("El backward no produjo gradientes en ningún parámetro entrenable.")
    if fwd_total <= 0:
        raise ValueError(
            "El forward registró 0 FLOPs. Comprueba que las operaciones usen contracciones "
            "de PyTorch estándar (los kernels custom de Triton/CUDA no los detecta FlopCounterMode)."
        )
    if params_info["entrenables"] > 0 and bwd_total <= 0:
        raise ValueError(
            "El backward registró 0 FLOPs pese a haber parámetros entrenables. "
            "Comprueba que el grafo no esté desconectado ni use kernels opacos."
        )

    tokens_medidos = batch_size * contexto
    total_bruto = fwd_total + bwd_total

    sdpa_fwd_bruto = sum(c["fwd"] for c in rastreador.registros)
    sdpa_bwd_bruto = sum(c["bwd_ejecutado"] for c in rastreador.registros)
    if sdpa_fwd_bruto > fwd_total or sdpa_bwd_bruto > bwd_total:
        raise ValueError(
            "Inconsistencia al desglosar SDPA: los FLOPs de atención exceden el total medido "
            f"(fwd: {sdpa_fwd_bruto} > {fwd_total}, bwd: {sdpa_bwd_bruto} > {bwd_total})."
        )

    sdpa_bruto = sdpa_fwd_bruto + sdpa_bwd_bruto
    sdpa_causal = int(
        round(
            sum((c["fwd"] + c["bwd_ejecutado"]) * c["factor_causal"] for c in rastreador.registros)
        )
    )
    sin_atencion = total_bruto - sdpa_bruto
    total_causal = sin_atencion + sdpa_causal

    llamadas_sdpa = sum(1 for c in rastreador.registros if c["origen"] == "sdpa")
    llamadas_atencion_manual = sum(1 for c in rastreador.registros if c["origen"] == "manual")
    bmm_total = fwd_ops.get("aten.bmm", 0) + bwd_ops.get("aten.bmm", 0)
    bmm_sin_clasificar = max(bmm_total - sdpa_bruto, 0)

    avisos: list[str] = []
    if logits.shape[-1] != VOCAB_OFICIAL:
        avisos.append(
            f"El vocabulario de salida es {logits.shape[-1]}, distinto del tokenizador oficial ({VOCAB_OFICIAL})."
        )
    if reentrante_detectado or (fwd_total > 0 and bwd_total > 2 * fwd_total):
        avisos.append(
            f"Se detectó recomputación de activaciones / gradient checkpointing "
            f"(backward={bwd_total / fwd_total:.3f}× forward). "
            "Mide los FLOPs arquitectónicos con el checkpointing desactivado."
        )
    if params_info["entrenables"] > 0 and (sin_atencion / tokens_medidos) < 0.5 * params_info["entrenables"]:
        avisos.append(
            "Los FLOPs por token sin atención son muy bajos respecto a los parámetros entrenables "
            "(esperable en MoE muy disperso, o señal de kernels/recurrencias no rastreados por FlopCounterMode)."
        )
    if bmm_sin_clasificar > 0:
        avisos.append(
            f"Hay {bmm_sin_clasificar / tokens_medidos / 1e6:.2f}M FLOPs/token de aten.bmm sin clasificar "
            "como atención; si corresponden a atención causal manual con un patrón no estándar, usa "
            "F.scaled_dot_product_attention(..., is_causal=True) para que queden separados de sin_atencion."
        )

    flops_sin_atencion_tok = sin_atencion / tokens_medidos
    flops_atencion_causal_tok = sdpa_causal / tokens_medidos
    flops_atencion_bruta_tok = sdpa_bruto / tokens_medidos
    flops_total_causal_tok = total_causal / tokens_medidos
    flops_total_bruto_tok = total_bruto / tokens_medidos

    return {
        "dispositivo": str(dev),
        "contexto": contexto,
        "vocab": int(logits.shape[-1]),
        "batch_medicion": batch_size,
        "tokens_medidos": tokens_medidos,
        "parametros_totales": params_info["totales"],
        "parametros_entrenables": params_info["entrenables"],
        "parametros_activos_equiv": round(flops_sin_atencion_tok / 6.0),
        "flops_por_token": {
            "6nd_referencia": 6.0 * params_info["totales"],
            "sin_atencion": flops_sin_atencion_tok,
            "atencion_causal": flops_atencion_causal_tok,
            "atencion_bruta": flops_atencion_bruta_tok,
            "total_causal": flops_total_causal_tok,
            "total_bruto": flops_total_bruto_tok,
            "forward_bruto": fwd_total / tokens_medidos,
            "backward_bruto": bwd_total / tokens_medidos,
        },
        "llamadas_sdpa": llamadas_sdpa,
        "llamadas_atencion_manual": llamadas_atencion_manual,
        "bmm_sin_clasificar_por_token": bmm_sin_clasificar / tokens_medidos,
        "operaciones_forward": fwd_ops,
        "operaciones_backward": bwd_ops,
        "avisos": avisos,
    }


def plan_presupuesto(
    medida: dict[str, Any],
    *,
    etapa: str = "minigolfo",
    criterio: str = "sin_atencion",
    lote: int = LOTE_DEFECTO,
    contexto: int | None = None,
    permitir_reempaquetado: bool = False,
    limitar_a_datos: bool = False,
    presupuesto_flops: int | None = None,
    max_filas: int | None = None,
) -> dict[str, Any]:
    """Calcula pasos, tokens, shards, épocas y los 5 checkpoints dentro del presupuesto de FLOPs.

    Por defecto el único límite es el presupuesto de FLOPs (redondeado hacia abajo al último
    lote completo): modelos más pequeños pueden consumir más de 500.000 filas en minigolfo y
    epochear en orden si superan los 2.000.000 de filas del corpus. Con ``limitar_a_datos=True``
    (o pasando ``max_filas``) se aplica además el tope del prefijo de referencia sin repeticiones.
    """
    if etapa not in ETAPAS:
        raise ValueError(f"Etapa desconocida: {etapa!r}. Usa una de {sorted(ETAPAS)}.")
    if lote < 1:
        raise ValueError("lote debe ser positivo.")

    fpt_map = medida["flops_por_token"]
    if criterio not in fpt_map:
        raise ValueError(f"Criterio desconocido: {criterio!r}. Usa uno de {sorted(fpt_map)}.")

    flops_tok = float(fpt_map[criterio])
    if not math.isfinite(flops_tok) or flops_tok <= 0:
        raise ValueError(f"FLOPs por token inválidos para el criterio {criterio!r}: {flops_tok}.")

    ctx_medido = int(medida["contexto"])
    if contexto is not None and contexto != ctx_medido:
        raise ValueError(
            f"El contexto del plan ({contexto}) no coincide con el medido ({ctx_medido}). "
            "Vuelve a ejecutar medir_flops con el contexto real de entrenamiento."
        )
    ctx = ctx_medido
    if ctx < 1:
        raise ValueError("contexto debe ser positivo.")
    if ctx != CTX_DEFECTO and not permitir_reempaquetado:
        raise ValueError(
            f"El dataset publicado tiene {CTX_DEFECTO} predicciones por fila y se midió contexto={ctx}. "
            "Usa contexto=1000 o pasa permitir_reempaquetado=True (--reempaquetar) si reempaquetas "
            "el flujo sin descartar ni repetir tokens."
        )

    cfg_etapa = ETAPAS[etapa]
    tope_flops = int(presupuesto_flops if presupuesto_flops is not None else cfg_etapa["presupuesto_flops"])
    tope_filas_ref = int(max_filas if max_filas is not None else cfg_etapa["filas_referencia"])
    if tope_flops <= 0 or tope_filas_ref <= 0:
        raise ValueError("presupuesto_flops y max_filas deben ser positivos.")

    aplicar_tope_datos = limitar_a_datos or (max_filas is not None)
    tokens_por_paso = lote * ctx
    flops_por_paso = flops_tok * tokens_por_paso
    pasos_por_flops = int(tope_flops // flops_por_paso)
    pasos_por_datos = (tope_filas_ref * CTX_DEFECTO) // tokens_por_paso

    if aplicar_tope_datos:
        pasos = min(pasos_por_flops, pasos_por_datos)
        if pasos_por_datos < pasos_por_flops:
            limitado_por = "datos"
        elif pasos_por_flops < pasos_por_datos:
            limitado_por = "flops"
        else:
            limitado_por = "ambos"
    else:
        pasos = pasos_por_flops
        limitado_por = "flops"

    if pasos < 1:
        raise ValueError(
            f"Ni un solo lote de {tokens_por_paso:,} tokens cabe en el presupuesto ({tope_flops:.3e} FLOPs)."
        )

    tokens = pasos * tokens_por_paso
    filas = math.ceil(tokens / CTX_DEFECTO)
    shards_necesarios = min(math.ceil(filas / FILAS_POR_SHARD), SHARDS_CORPUS)
    epocas_corpus = round(filas / FILAS_CORPUS, 4)
    repite_corpus = filas > FILAS_CORPUS
    flops_criterio = flops_tok * tokens
    flops_total_causal = float(fpt_map["total_causal"]) * tokens
    flops_6nd = float(fpt_map["6nd_referencia"]) * tokens

    cortes = []
    for f in CHECKPOINTS:
        paso_corte = max(round(pasos * f), 1)
        tokens_corte = paso_corte * tokens_por_paso
        flops_corte = flops_tok * tokens_corte
        cortes.append({
            "etiqueta": f"ck_{round(f * 100):03d}",
            "paso": paso_corte,
            "tokens": tokens_corte,
            "flops": round(flops_corte),
            "fraccion_ejecucion": round(paso_corte / pasos, 4),
            "fraccion_presupuesto": round(flops_corte / tope_flops, 4),
        })

    return {
        "etapa": etapa,
        "criterio": criterio,
        "presupuesto_flops": tope_flops,
        "filas_referencia_etapa": tope_filas_ref,
        "limitar_a_datos": aplicar_tope_datos,
        "lote": lote,
        "contexto": ctx,
        "reempaquetado": ctx != CTX_DEFECTO,
        "tokens_por_paso": tokens_por_paso,
        "pasos_por_flops": pasos_por_flops,
        "pasos_por_datos_ref": pasos_por_datos,
        "pasos": pasos,
        "limitado_por": limitado_por,
        "filas": filas,
        "shards_necesarios": shards_necesarios,
        "epocas_corpus": epocas_corpus,
        "repite_corpus": repite_corpus,
        "tokens": tokens,
        "flops_consumidos": round(flops_criterio),
        "porcentaje_presupuesto": round(100.0 * flops_criterio / tope_flops, 2),
        "flops_total_causal": round(flops_total_causal),
        "flops_6nd_referencia": round(flops_6nd),
        "checkpoints": cortes,
    }


def cargar_modelo(especificacion: str, kwargs: dict[str, Any]) -> torch.nn.Module:
    """Carga un modelo desde ``ruta.py:Objeto`` o ``modulo.submodulo:Objeto``."""
    if ":" not in especificacion:
        raise ValueError("Usa el formato RUTA_O_MODULO:CLASE_O_FUNCION (por ejemplo baseline/model.py:GPT).")
    origen, atributo = especificacion.rsplit(":", 1)
    ruta = Path(origen)
    if ruta.suffix == ".py" or ruta.exists():
        ruta_abs = ruta.resolve()
        if not ruta_abs.exists():
            raise FileNotFoundError(f"No encuentro el fichero {ruta_abs}.")
        dir_padre = str(ruta_abs.parent)
        if dir_padre not in sys.path:
            sys.path.insert(0, dir_padre)
        digest = hashlib.sha1(str(ruta_abs).encode("utf-8")).hexdigest()[:10]
        nombre_mod = f"_pg_modelo_{ruta_abs.stem}_{digest}"
        spec = importlib.util.spec_from_file_location(nombre_mod, ruta_abs)
        if spec is None or spec.loader is None:
            raise ImportError(f"No se pudo cargar el módulo desde {ruta_abs}.")
        modulo = importlib.util.module_from_spec(spec)
        sys.modules[nombre_mod] = modulo
        try:
            spec.loader.exec_module(modulo)
        except Exception:
            sys.modules.pop(nombre_mod, None)
            raise
    else:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        modulo = importlib.import_module(origen)

    fabrica = getattr(modulo, atributo)
    modelo = fabrica(**kwargs) if callable(fabrica) else fabrica
    if not isinstance(modelo, torch.nn.Module):
        raise TypeError(f"{especificacion} no devolvió un torch.nn.Module.")
    return modelo


def _fmt_int(n: float | int) -> str:
    return f"{round(n):,}".replace(",", ".")


def imprimir_informe(medida: dict[str, Any], plan: dict[str, Any]) -> None:
    fpt = medida["flops_por_token"]
    print(f"Etapa: {plan['etapa']} | Criterio: {plan['criterio']} | Dispositivo: {medida['dispositivo']}")
    print(
        f"Parámetros: {_fmt_int(medida['parametros_totales'])} totales | "
        f"{_fmt_int(medida['parametros_entrenables'])} entrenables | "
        f"{_fmt_int(medida['parametros_activos_equiv'])} activos equiv. (sin atención / 6)"
    )
    print(
        f"FLOPs/token: sin_atencion={fpt['sin_atencion']/1e6:.2f}M | "
        f"atencion_causal={fpt['atencion_causal']/1e6:.2f}M | "
        f"total_causal={fpt['total_causal']/1e6:.2f}M | "
        f"6ND={fpt['6nd_referencia']/1e6:.2f}M"
    )
    print(
        f"Plan: {_fmt_int(plan['pasos'])} pasos ({_fmt_int(plan['filas'])} filas, "
        f"{_fmt_int(plan['tokens'])} tokens) | limitado por: {plan['limitado_por']} | "
        f"shards: {plan['shards_necesarios']}/{SHARDS_CORPUS} | "
        f"épocas sobre 2M: {plan['epocas_corpus']:.2f}"
    )
    print(
        f"Cómputo ({plan['criterio']}): {plan['flops_consumidos']:.3e} FLOPs "
        f"({plan['porcentaje_presupuesto']:.2f} % de {plan['presupuesto_flops']:.2e}) | "
        f"total_causal={plan['flops_total_causal']:.3e}"
    )
    print("\nCheckpoints:")
    print("Corte\tPaso\tTokens\tFLOPs\t% ejec.\t% presup.")
    for c in plan["checkpoints"]:
        print(
            f"{c['etiqueta']}\t{c['paso']}\t{_fmt_int(c['tokens'])}\t"
            f"{c['flops']:.3e}\t{c['fraccion_ejecucion']*100:.1f}%\t{c['fraccion_presupuesto']*100:.1f}%"
        )
    for aviso in medida["avisos"]:
        print(f"\nAVISO: {aviso}", file=sys.stderr)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--baseline", action="store_true", help="mide el GPT de referencia de baseline/model.py")
    src.add_argument("--modelo", help="especificación RUTA.py:CLASE_O_FUNCION o modulo:Objeto")
    ap.add_argument("--kwargs", default="{}", help="JSON con argumentos para construir el modelo")
    ap.add_argument("--etapa", choices=sorted(ETAPAS), default="minigolfo")
    ap.add_argument(
        "--criterio",
        choices=("sin_atencion", "total_causal", "total_bruto", "6nd_referencia"),
        default="sin_atencion",
        help="métrica de FLOPs/token usada contra el presupuesto (por defecto: sin_atencion, compatible con 6ND)",
    )
    ap.add_argument("--contexto", type=int, default=CTX_DEFECTO)
    ap.add_argument(
        "--reempaquetar",
        action="store_true",
        help="permite contexto != 1000 si el entrenador reempaqueta las filas sin pérdida",
    )
    ap.add_argument(
        "--limitar-a-datos",
        action="store_true",
        help="topa también al prefijo de referencia de la etapa (500k filas en minigolfo / 2M en golfo) sin epochear",
    )
    ap.add_argument("--vocab", type=int, default=VOCAB_OFICIAL)
    ap.add_argument("--lote", type=int, default=LOTE_DEFECTO, help="bloques por paso de entrenamiento")
    ap.add_argument("--batch-medicion", type=int, default=1, help="lote sintético para medir FLOPs (usa >=2 en MoE)")
    ap.add_argument("--dispositivo", choices=("cpu", "meta", "cuda"), default="cpu")
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--json", type=Path, help="guarda el informe completo en un fichero JSON")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        kwargs = json.loads(args.kwargs)
    except ValueError as exc:
        sys.exit(f"--kwargs no es un JSON válido: {exc}")
    if not isinstance(kwargs, dict):
        sys.exit("--kwargs debe ser un objeto JSON (diccionario).")

    if args.baseline:
        spec = str(ROOT / "baseline" / "model.py") + ":GPT"
        model_kwargs = {**BASELINE_KWARGS, "context": args.contexto, "vocab": args.vocab, **kwargs}
    else:
        spec = args.modelo
        model_kwargs = kwargs

    torch.manual_seed(args.semilla)
    if args.dispositivo == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.semilla)

    if args.dispositivo == "meta":
        with torch.device("meta"):
            modelo = cargar_modelo(spec, model_kwargs)
        modelo = modelo.to("meta")
    else:
        modelo = cargar_modelo(spec, model_kwargs).to(args.dispositivo)

    medida = medir_flops(
        modelo,
        contexto=args.contexto,
        vocab=args.vocab,
        batch_size=args.batch_medicion,
        dispositivo=args.dispositivo,
        semilla=args.semilla,
    )
    plan = plan_presupuesto(
        medida,
        etapa=args.etapa,
        criterio=args.criterio,
        lote=args.lote,
        contexto=args.contexto,
        permitir_reempaquetado=args.reempaquetar,
        limitar_a_datos=args.limitar_a_datos,
    )
    imprimir_informe(medida, plan)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({"medida": medida, "plan": plan}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
