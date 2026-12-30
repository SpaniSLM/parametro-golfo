"""Pruebas unitarias para tools/contar_flops.py (densos, RLM, MoE, Conv, GQA, regresiones y presupuestos)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.functional import scaled_dot_product_attention as sdpa_alias
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "baseline") not in sys.path:
    sys.path.insert(0, str(ROOT / "baseline"))

from model import GPT, n_params  # noqa: E402
from tools.contar_flops import (  # noqa: E402
    BASELINE_KWARGS,
    VOCAB_OFICIAL,
    _resolver_dispositivo,
    _sdpa_flops_exactos,
    cargar_modelo,
    medir_flops,
    plan_presupuesto,
)


class BloqueLooped(nn.Module):
    """Transformer pequeño con repetición de pesos en profundidad (estilo RLM / looped)."""

    def __init__(
        self,
        vocab=256,
        width=64,
        heads=4,
        mlp=128,
        pasos_bucle=1,
        use_checkpoint=False,
        use_reentrant=False,
    ):
        super().__init__()
        self.heads = heads
        self.pasos_bucle = pasos_bucle
        self.use_checkpoint = use_checkpoint
        self.use_reentrant = use_reentrant
        self.emb = nn.Embedding(vocab, width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.up = nn.Linear(width, mlp, bias=False)
        self.down = nn.Linear(mlp, width, bias=False)

    def _paso(self, x):
        b, t, c = x.shape
        q, k, v = (
            y.view(b, t, self.heads, c // self.heads).transpose(1, 2)
            for y in self.qkv(x).chunk(3, -1)
        )
        a = sdpa_alias(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, c))
        return x + self.down(F.gelu(self.up(x)))

    def forward(self, idx):
        x = self.emb(idx)
        for _ in range(self.pasos_bucle):
            if self.use_checkpoint:
                x = checkpoint(self._paso, x, use_reentrant=self.use_reentrant)
            else:
                x = self._paso(x)
        return F.linear(x, self.emb.weight)


class ModeloMoE(nn.Module):
    """MoE disperso (top-k por token) con enrutado real dependiente de los datos."""

    def __init__(self, vocab=256, width=64, mlp=128, num_experts=8, top_k=2, devolver_tupla=False):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.devolver_tupla = devolver_tupla
        self.emb = nn.Embedding(vocab, width)
        self.router = nn.Linear(width, num_experts, bias=False)
        self.w1 = nn.ModuleList(nn.Linear(width, mlp, bias=False) for _ in range(num_experts))
        self.w2 = nn.ModuleList(nn.Linear(mlp, width, bias=False) for _ in range(num_experts))

    def forward(self, idx):
        x = self.emb(idx)
        b, t, c = x.shape
        flat = x.reshape(-1, c)
        scores = self.router(flat)
        weights, chosen = torch.topk(scores, self.top_k, dim=-1)
        weights = F.softmax(weights, dim=-1)

        out = torch.zeros_like(flat)
        for eid in range(self.num_experts):
            mask = chosen == eid
            if not mask.any():
                continue
            tok_idx, slot_idx = mask.nonzero(as_tuple=True)
            h = self.w2[eid](F.gelu(self.w1[eid](flat[tok_idx])))
            out.index_add_(0, tok_idx, h * weights[tok_idx, slot_idx].unsqueeze(-1))

        logits = F.linear((x + out.view(b, t, c)), self.emb.weight)
        if self.devolver_tupla:
            return logits, scores.pow(2).mean()
        return logits


class ModeloConvSinAtencion(nn.Module):
    """Arquitectura puramente convolucional/lineal sin SDPA."""

    def __init__(self, vocab=256, width=64, kernel=5):
        super().__init__()
        self.emb = nn.Embedding(vocab, width)
        self.conv = nn.Conv1d(width, width, kernel_size=kernel, padding=kernel - 1, bias=False)
        self.mlp = nn.Linear(width, width, bias=False)

    def forward(self, idx):
        x = self.emb(idx)
        t = x.shape[1]
        h = self.conv(x.transpose(1, 2))[..., :t].transpose(1, 2)
        h = x + self.mlp(F.silu(h))
        return F.linear(h, self.emb.weight)


class ModeloGQA(nn.Module):
    """Atención causal con GQA (enable_gqa=True), d_q != d_v opcional y salida estilo HF."""

    def __init__(self, vocab=256, width=64, heads_q=8, heads_kv=2, d_q=8, d_v=8, detach_attn=False):
        super().__init__()
        self.heads_q = heads_q
        self.heads_kv = heads_kv
        self.d_q = d_q
        self.d_v = d_v
        self.detach_attn = detach_attn
        self.emb = nn.Embedding(vocab, width)
        self.wq = nn.Linear(width, heads_q * d_q, bias=False)
        self.wk = nn.Linear(width, heads_kv * d_q, bias=False)
        self.wv = nn.Linear(width, heads_kv * d_v, bias=False)
        self.wo = nn.Linear(heads_q * d_v, width, bias=False)

    def forward(self, idx):
        x = self.emb(idx)
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.heads_q, self.d_q).transpose(1, 2)
        k = self.wk(x).view(b, t, self.heads_kv, self.d_q).transpose(1, 2)
        v = self.wv(x).view(b, t, self.heads_kv, self.d_v).transpose(1, 2)
        a = sdpa_alias(q, k, v, is_causal=True, enable_gqa=True)
        if self.detach_attn:
            a = a.detach()
        logits = F.linear(self.wo(a.transpose(1, 2).reshape(b, t, self.heads_q * self.d_v)), self.emb.weight)
        return SimpleNamespace(logits=logits)


class TestContarFlops(unittest.TestCase):
    def test_baseline_cpu_igual_a_meta_y_coincide_con_6nd(self):
        with torch.device("meta"):
            m_meta = GPT(**BASELINE_KWARGS).to("meta")
        med_meta = medir_flops(m_meta, contexto=1000, vocab=VOCAB_OFICIAL, dispositivo="meta")

        m_cpu = GPT(**BASELINE_KWARGS)
        med_cpu = medir_flops(m_cpu, contexto=1000, vocab=VOCAB_OFICIAL, dispositivo="cpu")

        self.assertEqual(med_meta["parametros_totales"], n_params(m_cpu))
        self.assertEqual(med_meta["flops_por_token"], med_cpu["flops_por_token"])

        fpt = med_meta["flops_por_token"]
        ratio = fpt["sin_atencion"] / fpt["6nd_referencia"]
        self.assertGreater(ratio, 0.998)
        self.assertLessEqual(ratio, 1.0)
        self.assertEqual(fpt["atencion_causal"], 6 * 12 * 1000 * 768)
        self.assertEqual(med_meta["llamadas_sdpa"], 12)
        self.assertEqual(med_meta["avisos"], [])

        # Por defecto el límite son los FLOPs; con limitar_a_datos=True coincide exactamente con baseline/train.py
        plan_mini = plan_presupuesto(med_meta, etapa="minigolfo")
        self.assertEqual(plan_mini["limitado_por"], "flops")
        self.assertLessEqual(plan_mini["flops_consumidos"], 3 * 10**17)
        self.assertEqual(plan_mini["pasos"], 4005)
        self.assertEqual(plan_mini["shards_necesarios"], 2)

        plan_mini_1shard = plan_presupuesto(med_meta, etapa="minigolfo", limitar_a_datos=True)
        self.assertEqual(plan_mini_1shard["pasos"], 3906)
        self.assertEqual(plan_mini_1shard["tokens"], 499_968_000)
        self.assertEqual(plan_mini_1shard["limitado_por"], "datos")
        self.assertEqual(plan_mini_1shard["shards_necesarios"], 1)

        plan_golfo_ref = plan_presupuesto(med_meta, etapa="golfo", limitar_a_datos=True)
        self.assertEqual(plan_golfo_ref["pasos"], 15625)
        self.assertEqual(plan_golfo_ref["tokens"], 2_000_000_000)
        self.assertEqual(plan_golfo_ref["checkpoints"][1]["paso"], 3906)

    def test_rlm_looped_y_alias_sdpa(self):
        # BloqueLooped usa sdpa_alias importado arriba; verifica que _RastreadorSDPA lo captura.
        m1 = BloqueLooped(pasos_bucle=1)
        m2 = BloqueLooped(pasos_bucle=2)
        m4 = BloqueLooped(pasos_bucle=4)

        med1 = medir_flops(m1, contexto=64, vocab=256, dispositivo="cpu")
        med2 = medir_flops(m2, contexto=64, vocab=256, dispositivo="cpu")
        med4 = medir_flops(m4, contexto=64, vocab=256, dispositivo="cpu")

        self.assertEqual(med1["llamadas_sdpa"], 1)
        self.assertEqual(med2["llamadas_sdpa"], 2)
        self.assertEqual(med4["llamadas_sdpa"], 4)
        self.assertEqual(med1["parametros_totales"], med2["parametros_totales"])
        self.assertEqual(med2["flops_por_token"]["atencion_causal"], 2 * med1["flops_por_token"]["atencion_causal"])
        self.assertEqual(med4["flops_por_token"]["atencion_causal"], 4 * med1["flops_por_token"]["atencion_causal"])

        lm_head = 6 * 256 * 64
        bloque_1 = med1["flops_por_token"]["sin_atencion"] - lm_head
        bloque_2 = med2["flops_por_token"]["sin_atencion"] - lm_head
        bloque_4 = med4["flops_por_token"]["sin_atencion"] - lm_head
        self.assertAlmostEqual(bloque_2, 2 * bloque_1, places=3)
        self.assertAlmostEqual(bloque_4, 4 * bloque_1, places=3)
        self.assertGreater(med4["parametros_activos_equiv"], med2["parametros_activos_equiv"])

    def test_moe_cuenta_solo_expertos_activos_y_acepta_tupla(self):
        m_k2 = ModeloMoE(num_experts=8, top_k=2, devolver_tupla=True)
        m_k4 = ModeloMoE(num_experts=8, top_k=4, devolver_tupla=False)

        med2 = medir_flops(m_k2, contexto=64, vocab=256, batch_size=2, dispositivo="cpu")
        med4 = medir_flops(m_k4, contexto=64, vocab=256, batch_size=2, dispositivo="cpu")

        self.assertEqual(med2["parametros_totales"], med4["parametros_totales"])
        fijo = 6 * (64 * 8 + 256 * 64)
        expertos_k2 = med2["flops_por_token"]["sin_atencion"] - fijo
        expertos_k4 = med4["flops_por_token"]["sin_atencion"] - fijo
        self.assertAlmostEqual(expertos_k4, 2 * expertos_k2, places=3)
        self.assertLess(med2["parametros_activos_equiv"], med2["parametros_totales"])

    def test_conv_gqa_dq_distinto_de_dv_y_detach(self):
        m_conv = ModeloConvSinAtencion()
        med_conv = medir_flops(m_conv, contexto=64, vocab=256, dispositivo="cpu")
        self.assertEqual(med_conv["llamadas_sdpa"], 0)
        self.assertEqual(med_conv["flops_por_token"]["atencion_causal"], 0.0)
        self.assertEqual(
            med_conv["flops_por_token"]["sin_atencion"],
            med_conv["flops_por_token"]["total_bruto"],
        )

        # GQA con d_q=8 != d_v=12: atención causal = 3 * T * h_q * (d_q + d_v)
        m_gqa = ModeloGQA(vocab=256, width=64, heads_q=8, heads_kv=2, d_q=8, d_v=12)
        med_gqa = medir_flops(m_gqa, contexto=64, vocab=256, dispositivo="cpu")
        self.assertEqual(med_gqa["flops_por_token"]["atencion_causal"], 3 * 64 * 8 * (8 + 12))

        # Con detach() en la salida de SDPA, solo cuenta el forward de SDPA;
        # wo no calcula grad_input (4x), lm_head sí (6x), y q/k/v solo forward (2x).
        m_det = ModeloGQA(vocab=256, width=64, heads_q=8, heads_kv=2, d_q=8, d_v=12, detach_attn=True)
        med_det = medir_flops(m_det, contexto=64, vocab=256, dispositivo="cpu")
        self.assertEqual(med_det["flops_por_token"]["atencion_causal"], 64 * 8 * (8 + 12))
        esperado_wo_lm = 4 * (8 * 12 * 64) + 6 * (256 * 64)
        esperado_qkv_fwd = 2 * (64 * (8 * 8) + 64 * (2 * 8) + 64 * (2 * 12))
        self.assertEqual(med_det["flops_por_token"]["sin_atencion"], esperado_wo_lm + esperado_qkv_fwd)

    def test_presupuesto_issue_17_y_guardas_de_contexto(self):
        def medida_sintetica(millones: float, ctx: int = 1000) -> dict:
            n = int(millones * 1_000_000)
            return {
                "contexto": ctx,
                "flops_por_token": {
                    "6nd_referencia": 6.0 * n,
                    "sin_atencion": 6.0 * n,
                    "atencion_causal": 0.0,
                    "atencion_bruta": 0.0,
                    "total_causal": 6.0 * n,
                    "total_bruto": 6.0 * n,
                },
            }

        # Por defecto (límite solo FLOPs): 50M en minigolfo pasa de 500k filas (2 shards) y 75M en golfo epochea
        p50_mini = plan_presupuesto(medida_sintetica(50), etapa="minigolfo")
        self.assertEqual(p50_mini["limitado_por"], "flops")
        self.assertEqual(p50_mini["pasos"], 7812)
        self.assertEqual(p50_mini["shards_necesarios"], 2)
        self.assertFalse(p50_mini["repite_corpus"])

        p75_golfo = plan_presupuesto(medida_sintetica(75), etapa="golfo")
        self.assertEqual(p75_golfo["limitado_por"], "flops")
        self.assertEqual(p75_golfo["pasos"], 20833)
        self.assertEqual(p75_golfo["shards_necesarios"], 4)
        self.assertTrue(p75_golfo["repite_corpus"])
        self.assertGreater(p75_golfo["epocas_corpus"], 1.3)

        # Con limitar_a_datos=True: tope en 500k filas sin repeticiones
        p75_acotado = plan_presupuesto(medida_sintetica(75), etapa="minigolfo", limitar_a_datos=True)
        self.assertEqual(p75_acotado["limitado_por"], "datos")
        self.assertEqual(p75_acotado["pasos"], 3906)

        p100 = plan_presupuesto(medida_sintetica(100), etapa="minigolfo")
        self.assertEqual(p100["pasos"], 3906)
        self.assertEqual(p100["shards_necesarios"], 1)

        p125_mini = plan_presupuesto(medida_sintetica(125), etapa="minigolfo")
        self.assertEqual(p125_mini["limitado_por"], "flops")
        self.assertEqual(p125_mini["pasos"], 3125)
        self.assertEqual(p125_mini["tokens"], 400_000_000)
        self.assertEqual(p125_mini["flops_consumidos"], 3 * 10**17)

        p125_golfo = plan_presupuesto(medida_sintetica(125), etapa="golfo")
        self.assertEqual(p125_golfo["pasos"], 12500)
        self.assertEqual(p125_golfo["tokens"], 1_600_000_000)

        # Rechaza mezclar contexto medido y contexto del plan
        with self.assertRaisesRegex(ValueError, "no coincide"):
            plan_presupuesto(medida_sintetica(100, ctx=500), etapa="minigolfo", contexto=1000)

        # Rechaza contexto != 1000 sin reempaquetado explícito y lo permite con flag
        with self.assertRaisesRegex(ValueError, "reempaquetado"):
            plan_presupuesto(medida_sintetica(100, ctx=500), etapa="minigolfo")
        p_reemp = plan_presupuesto(
            medida_sintetica(100, ctx=500), etapa="minigolfo", permitir_reempaquetado=True
        )
        self.assertTrue(p_reemp["reempaquetado"])
        self.assertEqual(p_reemp["tokens"], 499_968_000)

    def test_checkpointing_bloque_pequeno_con_vocab_oficial_ambos_modos(self):
        for reentrant in (True, False):
            with self.subTest(use_reentrant=reentrant):
                m = BloqueLooped(
                    vocab=VOCAB_OFICIAL, width=32, heads=2, mlp=64,
                    pasos_bucle=1, use_checkpoint=True, use_reentrant=reentrant,
                )
                med = medir_flops(m, contexto=16, vocab=VOCAB_OFICIAL, dispositivo="cpu")
                self.assertTrue(any("checkpointing" in a for a in med["avisos"]), med["avisos"])

    def test_no_muta_dispositivo_modos_gradientes_ni_batchnorm(self):
        class ModeloConBN(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(64, 16)
                self.bn = nn.BatchNorm1d(16)
                self.fc = nn.Linear(16, 16)

            def forward(self, idx):
                x = self.emb(idx)
                h = self.bn(x.transpose(1, 2)).transpose(1, 2)
                return F.linear(self.fc(h), self.emb.weight)

        m = ModeloConBN()
        m.train()
        m.bn.eval()  # submódulo individual en eval
        grad_previo = torch.full_like(m.fc.weight, 7.0)
        m.fc.weight.grad = grad_previo
        rm_antes = m.bn.running_mean.clone()
        rv_antes = m.bn.running_var.clone()
        nb_antes = m.bn.num_batches_tracked.clone()

        # No permite destruir pesos reales pasando dispositivo='meta'
        with self.assertRaisesRegex(ValueError, "destruir pesos|meta"):
            medir_flops(m, contexto=16, vocab=64, dispositivo="meta")

        medir_flops(m, contexto=16, vocab=64, dispositivo="cpu")
        self.assertTrue(m.training)
        self.assertFalse(m.bn.training)
        self.assertIs(m.fc.weight.grad, grad_previo)
        self.assertTrue(torch.equal(m.fc.weight.grad, torch.full_like(m.fc.weight, 7.0)))
        self.assertIsNone(m.fc.bias.grad)
        self.assertTrue(torch.equal(m.bn.running_mean, rm_antes))
        self.assertTrue(torch.equal(m.bn.running_var, rv_antes))
        self.assertTrue(torch.equal(m.bn.num_batches_tracked, nb_antes))

    def test_pesos_congelados_dataclass_y_cli_json(self):
        m_full = BloqueLooped(pasos_bucle=1)
        m_frozen = BloqueLooped(pasos_bucle=1)
        for p in (*m_frozen.up.parameters(), *m_frozen.down.parameters()):
            p.requires_grad_(False)
        med_full = medir_flops(m_full, contexto=64, vocab=256, dispositivo="cpu")
        med_frozen = medir_flops(m_frozen, contexto=64, vocab=256, dispositivo="cpu")
        self.assertEqual(
            med_full["flops_por_token"]["forward_bruto"],
            med_frozen["flops_por_token"]["forward_bruto"],
        )
        self.assertLess(
            med_frozen["flops_por_token"]["backward_bruto"],
            med_full["flops_por_token"]["backward_bruto"],
        )

        # Carga por ruta con @dataclass + from __future__ import annotations
        with tempfile.TemporaryDirectory() as tmp:
            mod_file = Path(tmp) / "modelo_dc.py"
            mod_file.write_text(
                textwrap.dedent(
                    """\
                    from __future__ import annotations
                    from dataclasses import dataclass
                    import torch.nn as nn
                    import torch.nn.functional as F

                    @dataclass
                    class Cfg:
                        vocab: int = 64
                        width: int = 16

                    class Net(nn.Module):
                        def __init__(self, cfg: Cfg | None = None):
                            super().__init__()
                            cfg = cfg or Cfg()
                            self.emb = nn.Embedding(cfg.vocab, cfg.width)
                            self.lin = nn.Linear(cfg.width, cfg.width)

                        def forward(self, idx):
                            return F.linear(self.lin(self.emb(idx)), self.emb.weight)
                    """
                ),
                encoding="utf-8",
            )
            net = cargar_modelo(f"{mod_file}:Net", {})
            med_dc = medir_flops(net, contexto=16, vocab=64, dispositivo="cpu")
            self.assertGreater(med_dc["flops_por_token"]["sin_atencion"], 0)

            out_json = Path(tmp) / "informe.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "contar_flops.py"),
                    "--baseline",
                    "--etapa",
                    "minigolfo",
                    "--dispositivo",
                    "meta",
                    "--limitar-a-datos",
                    "--json",
                    str(out_json),
                ],
                text=True,
                capture_output=True,
                cwd=ROOT,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            datos = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(datos["plan"]["pasos"], 3906)
            self.assertEqual(datos["medida"]["parametros_totales"], 97_638_912)

    def test_mha_max_norm_sdpa_2d_mascara_entrenable_y_excepcion(self):
        # 1) nn.MultiheadAttention (need_weights=False, is_causal=True) captura SDPA anidada
        class ModeloMHA(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(64, 32, max_norm=0.1)
                self.mha = nn.MultiheadAttention(32, 4, batch_first=True, bias=False)

            def forward(self, idx):
                x = self.emb(idx)
                t = x.shape[1]
                mask = nn.Transformer.generate_square_subsequent_mask(t, device=x.device)
                h, _ = self.mha(x, x, x, attn_mask=mask, is_causal=True, need_weights=False)
                return F.linear(x + h, self.emb.weight)

        m_mha = ModeloMHA()
        pesos_emb_antes = m_mha.emb.weight.detach().clone()
        med_mha = medir_flops(m_mha, contexto=16, vocab=64, dispositivo="cpu")
        self.assertEqual(med_mha["llamadas_sdpa"], 1)
        self.assertGreater(med_mha["flops_por_token"]["atencion_bruta"], 0)
        # Embedding(max_norm=0.1) no queda mutado tras medir
        self.assertTrue(torch.equal(m_mha.emb.weight, pesos_emb_antes))

        # 2) SDPA 2D, máscara entrenable con Q/K desconectados y broadcast distinto entre QK y V
        q2 = torch.randn(8, 16)
        k2 = torch.randn(8, 16)
        v2 = torch.randn(8, 16, requires_grad=True)
        mask_grad = torch.zeros(8, 8, requires_grad=True)
        fwd_2d, bwd_2d = _sdpa_flops_exactos(q2, k2, v2, attn_mask=mask_grad)
        self.assertEqual(fwd_2d, 2 * 2 * 8 * 8 * 16)
        # dV + dP (porque mask_grad requiere grad) = 2 * 2 * 8 * 8 * 16
        self.assertEqual(bwd_2d, 2 * 2 * 8 * 8 * 16)

        qb = torch.randn(1, 2, 8, 16, requires_grad=True)
        kb = torch.randn(1, 2, 8, 16, requires_grad=True)
        vb = torch.randn(3, 2, 8, 16, requires_grad=True)
        fwd_bc, bwd_bc = _sdpa_flops_exactos(qb, kb, vb)
        self.assertEqual(fwd_bc, 16_384)
        self.assertEqual(bwd_bc, 32_768)

        # 3) Normalización de torch.device("cuda") frente a parámetros en cuda:0
        class FakeParam(SimpleNamespace):
            pass

        class FakeModel:
            def parameters(self):
                return iter([FakeParam(device=torch.device("cuda", 0))])

            def named_parameters(self):
                return [("w", FakeParam(device=torch.device("cuda", 0)))]

            def named_buffers(self):
                return []

        self.assertEqual(_resolver_dispositivo(FakeModel(), "cuda"), torch.device("cuda", 0))

        # 4) Excepción durante la medición (semilla inválida) preserva modos y gradientes
        m_mha.eval()
        grad_ok = torch.ones_like(m_mha.emb.weight)
        m_mha.emb.weight.grad = grad_ok
        with self.assertRaises((OverflowError, RuntimeError, ValueError)):
            medir_flops(m_mha, contexto=16, vocab=64, dispositivo="cpu", semilla=2**64)
        self.assertFalse(m_mha.training)
        self.assertIs(m_mha.emb.weight.grad, grad_ok)

    def test_atencion_manual_mismo_plan_que_sdpa_en_baseline(self):
        import model as base_mod

        def manual(q, k, v, is_causal=False):
            assert is_causal
            a = (q @ k.transpose(-2, -1)) / q.size(-1) ** 0.5
            mask = torch.ones(a.shape[-2:], dtype=torch.bool, device=q.device).tril()
            return a.masked_fill(~mask, -torch.inf).softmax(-1) @ v

        with torch.device("meta"):
            modelo = GPT(**BASELINE_KWARGS).to("meta")

        med_sdpa = medir_flops(modelo, contexto=1000, vocab=VOCAB_OFICIAL, dispositivo="meta")
        plan_sdpa = plan_presupuesto(med_sdpa, etapa="minigolfo")

        alt_f = SimpleNamespace(
            scaled_dot_product_attention=manual,
            gelu=base_mod.F.gelu,
            linear=base_mod.F.linear,
        )
        with patch.object(base_mod, "F", alt_f):
            med_man = medir_flops(modelo, contexto=1000, vocab=VOCAB_OFICIAL, dispositivo="meta")
        plan_man = plan_presupuesto(med_man, etapa="minigolfo")

        self.assertEqual(med_man["llamadas_atencion_manual"], 12)
        self.assertEqual(med_man["bmm_sin_clasificar_por_token"], 0.0)
        self.assertEqual(med_man["flops_por_token"]["total_bruto"], med_sdpa["flops_por_token"]["total_bruto"])
        self.assertEqual(med_man["flops_por_token"]["atencion_bruta"], med_sdpa["flops_por_token"]["atencion_bruta"])
        self.assertEqual(med_man["flops_por_token"]["sin_atencion"], med_sdpa["flops_por_token"]["sin_atencion"])
        self.assertEqual(plan_man["pasos"], plan_sdpa["pasos"])
        self.assertEqual(plan_man["tokens"], plan_sdpa["tokens"])
        self.assertEqual(plan_man["checkpoints"], plan_sdpa["checkpoints"])

    def test_preserva_buffers_de_instancenorm_y_spectral_norm(self):
        class ModeloConCapa(nn.Module):
            def __init__(self, capa: nn.Module):
                super().__init__()
                self.emb = nn.Embedding(16, 8)
                self.capa = capa
                self.head = nn.Linear(8, 16)

            def forward(self, idx):
                x = self.emb(idx)
                if isinstance(self.capa, nn.InstanceNorm1d):
                    h = self.capa(x.transpose(1, 2)).transpose(1, 2)
                else:
                    h = self.capa(x)
                return self.head(h)

        torch.manual_seed(101)
        capas = (
            nn.InstanceNorm1d(8, track_running_stats=True),
            nn.utils.parametrizations.spectral_norm(nn.Linear(8, 8)),
        )
        for capa in capas:
            with self.subTest(capa=type(capa).__name__):
                modelo = ModeloConCapa(capa).eval()
                bufs_antes = {k: v.detach().clone() for k, v in modelo.named_buffers()}
                params_antes = {k: v.detach().clone() for k, v in modelo.named_parameters()}
                medir_flops(modelo, contexto=8, vocab=16, batch_size=2, dispositivo="cpu")
                self.assertFalse(modelo.training)
                for k, v in modelo.named_buffers():
                    self.assertTrue(torch.equal(v, bufs_antes[k]), f"buffer modificado: {k}")
                for k, v in modelo.named_parameters():
                    self.assertTrue(torch.equal(v, params_antes[k]), f"parámetro modificado: {k}")


if __name__ == "__main__":
    unittest.main()
