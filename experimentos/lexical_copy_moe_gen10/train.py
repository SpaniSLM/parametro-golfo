#!/usr/bin/env python3
"""Entrenador de referencia en PyTorch estandar para LexicalCopyMoE Gen-10 B3 (Minigolfo).

Reproduce la arquitectura y matematica exacta de `lexical-copy-moe-gen10`
(`gen10_b3_512e_hg_bigram_joint_full_s101`):
- 16 capas `d=512`, `GQA 6/2`, `hd=64`, `Clean-CLB S=2` (Cayley ortogonal 2 flujos)
- MoE-512 top-10 (`h_moe=96`) + FFN compartido en reloj de arena `[448, 128x13, 384, 640]`
  con puerta (`Spline-KAN7` C1)
- Memoria lexica causal `v6` (9 tablas coprimas 96d + RMSNorm + gates) + PLE rango 48 por capa
- `MorphEmb 48d`, `LagEmb`, `XSA`, `ROSA-0`/`ROSA-mid`, `CanonConv k=8`, `Gated Attention`,
  `Value Residual`, `ReadoutSkip (5, 8, 12)`, `lm_head` desatado, `DirectBigramLogits`
  (`16384x16384`, puerta inicial `-2.0`), calibracion logit y `z_loss=0.0001`
- Puntero de copia multicapa de 4 cabezas (`copy_induction_head=True`, sin rama de sufijos)
- Memoria exacta de n-gramas conjunta `JointNgram` (ordenes `3..7`, `min_count=2`, `net_w=0.5`,
  actualizacion causal por chunks de 50.000 filas sin cruzar `<eos>`)
- Optimizador `NorMuon` (`NS=5` con pulido polar en tronco y 512 expertos, `CWD=0.02`) +
  `DenseAdEMAMix` (`head_params`, `embed_tokens` excluido) + `AdamW` (tablas hash, bigramas,
  routers/gates y `nodecay`), con recorte desacoplado `decouple_lex_clip=True`
- Calendario `epoch_floor18` (`0.08/0.02 -> 0.18/0.03 -> 0.18/0.00`), `wsd_1sqrt`
  (`cooldown=0.60`, `warmup=0.015`, `min_lr=0.005`), balanceo MoE ponderado por idioma
  (`CausalLangRouterWeighter`) y EMA FP32 (`min_decay=0.002`, `every=4`)
- Datos estrictos: primeras 500.000 filas sin barajar x 1,712 epocas (`17.120` pasos,
  `856.000.000` tokens, `356.000` `filas_repetidas`).

Ejemplo (prueba corta sintetica en CPU):
  python experimentos/lexical_copy_moe_gen10/train.py --pasos 2 --micro-batch 1 --lote 2 --dispositivo cpu --sintetico --salida /tmp/test_gen10
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from joint_ngram import JointNgramTableManager, ng_lookup_feats
from lang_router import CausalLangRouterWeighter
from modeling import LexicalCopyMoEConfig, LexicalCopyMoEModel
from normuon import NorMuonAdamW

RAIZ_REPO = Path(__file__).resolve().parents[2]
TOKENIZADOR_OFICIAL = RAIZ_REPO / "tokenizer" / "spanislm-16k-baseline"
DATASET_OFICIAL = "rubenfb23/parametro-golfo-train"
REVISION_DATOS = "afaac338583a34e7437504a26f2bfb12f7424285"
MAX_DISTINCT_ROWS = 500_000
CTX_LEN = 1000
BATCH_ROWS = 50
TOTAL_STEPS = 17_120
CORTES_OFICIALES = (
    (0.10, "ck_010"),
    (0.25, "ck_025"),
    (0.50, "ck_050"),
    (0.75, "ck_075"),
    (1.00, "ck_100"),
)


def build_gen10_config() -> LexicalCopyMoEConfig:
    return LexicalCopyMoEConfig(
        vocab_size=16384,
        hidden_size=512,
        num_hidden_layers=16,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=64,
        first_k_dense_replace=0,
        dense_intermediate_size=0,
        n_routed_experts=512,
        num_experts_per_tok=10,
        moe_intermediate_size=96,
        n_shared_experts=1,
        shared_intermediate_size=512,
        layer_shared_intermediate=(
            448, 128, 128, 128, 128, 128, 128, 128,
            128, 128, 128, 128, 128, 128, 384, 640,
        ),
        ffn_act="splinekan7",
        moe_aux_weight=0.005,
        moe_shared_gate=True,
        routed_scaling_factor=1.0,
        max_position_embeddings=CTX_LEN,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        eos_token_id=1,
        residual_init_scale=True,
        use_lexical_memory=True,
        lex_mode="v6",
        lex_v6_buckets=(
            262139, 262133, 262127, 262121, 262111, 262109, 262099, 262079, 262069,
        ),
        lexical_dim=96,
        lex_mid_inject=False,
        lex_ple_rank=48,
        lex_dropout=0.0,
        resid_dropout=0.0,
        engram_layers=(),
        use_morph_emb=True,
        morph_dim=48,
        use_readout_skip=True,
        use_clean_clb=True,
        use_unet_skips=False,
        use_lag_emb=True,
        use_xsa=True,
        use_rosa_layer0=True,
        use_rosa_mid=True,
        use_doc_mask=True,
        use_copy_head=True,
        copy_dim=128,
        copy_heads=4,
        copy_dist_buckets=32,
        copy_null_key=True,
        copy_freq_bias=True,
        copy_multilayer=True,
        copy_pred_key=True,
        copy_lex_bonus=True,
        copy_induction_head=True,
        use_suffix_branch=False,
        suffix_entropy_weight=0.0,
        use_value_res=True,
        use_gated_attn=True,
        use_canon_conv=True,
        canon_kernel=8,
        untied_lm_head=True,
        z_loss_weight=0.0001,
        use_logit_calib=True,
        use_bigram_logits=True,
        bigram_gate_bias_init=-2.0,
        use_joint_ngram=True,
        joint_ngram_orders=(3, 4, 5, 6, 7),
        joint_ngram_gate_hidden=64,
        joint_ngram_net_w=0.5,
    )


def compute_lr_scale(
    step: int,
    total_steps: int,
    warmup_steps: int,
    cooldown_start_ratio: float = 0.60,
    min_lr_ratio: float = 0.005,
) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    cooldown_start = int(total_steps * cooldown_start_ratio)
    if step < cooldown_start:
        return 1.0
    prog = min(1.0, (step - cooldown_start) / max(1, total_steps - cooldown_start))
    return min_lr_ratio + (1.0 - min_lr_ratio) * max(0.0, 1.0 - math.sqrt(prog))


def compute_moe_gamma(
    step_1idx: int, total_steps: int, gamma_init: float = 0.005, freeze_ratio: float = 0.90
) -> float:
    frac = step_1idx / max(1, total_steps)
    if frac <= 0.70:
        return gamma_init
    if frac >= freeze_ratio:
        return 0.0
    span = max(1e-6, freeze_ratio - 0.70)
    return gamma_init * (freeze_ratio - frac) / span


def compute_epoch_floor18_dropout(
    step_0idx: int, total_steps: int, batch_rows: int, effective_rows: int = MAX_DISTINCT_ROWS
) -> tuple[float, float]:
    """Calendario exacto epoch_floor18: 0.08/0.02 -> 0.18/0.03 -> 0.18/0.00."""
    prog = step_0idx / max(1, total_steps)
    ep1_end = min(0.85, float(effective_rows) / max(1.0, float(total_steps * batch_rows)))
    if prog < ep1_end:
        return 0.08, 0.02
    if prog < 0.88:
        return 0.18, 0.03
    t_dp = min(1.0, (prog - 0.88) / 0.12)
    return 0.18, round(0.03 * (1.0 - t_dp), 5)


class ModelEMA:
    """Media movil exponencial en FP32 solo sobre parametros entrenables."""

    def __init__(self, model: torch.nn.Module, min_decay: float = 0.002, every: int = 4) -> None:
        self.min_decay = float(min_decay)
        self.every = int(every)
        self.eff_min_decay = 1.0 - (1.0 - self.min_decay) ** self.every
        self.shadow = {
            name: p.detach().float().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step_1idx: int) -> None:
        if self.every > 1 and (step_1idx % self.every != 0):
            return
        updates = max(1, (step_1idx + self.every - 1) // self.every)
        alpha = max(1.0 / updates, self.eff_min_decay)
        for name, p in model.named_parameters():
            s = self.shadow.get(name)
            if s is not None:
                s.lerp_(p.detach().float(), alpha)

    @contextlib.contextmanager
    def apply_to(self, model: torch.nn.Module):
        backups = {}
        try:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    s = self.shadow.get(name)
                    if s is not None:
                        backups[name] = p.detach().clone()
                        p.data.copy_(s.to(device=p.device, dtype=p.dtype))
            yield
        finally:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in backups:
                        p.data.copy_(backups[name])


def _load_rows_hf_strict_500k(revision: str = REVISION_DATOS, max_rows: int = MAX_DISTINCT_ROWS) -> np.ndarray:
    """Carga estrictamente las primeras `max_rows` filas en orden (uint16)."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_OFICIAL, split="train", streaming=True, revision=revision)
    buf = np.empty((max_rows, CTX_LEN + 1), dtype=np.uint16)
    count = 0
    for row in ds.take(max_rows):
        buf[count] = np.asarray(row["tokens"], dtype=np.uint16)
        count += 1
    if count == 0:
        raise RuntimeError("No se recibieron filas del dataset")
    return buf[:count]


def _make_synthetic_rows(vocab_size: int, seed: int, n_rows: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = rng.integers(11, vocab_size, size=(n_rows, CTX_LEN + 1), dtype=np.int64)
    rows[:, CTX_LEN // 2] = 1
    return rows.astype(np.uint16)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--lote", type=int, default=BATCH_ROWS)
    ap.add_argument("--pasos", type=int, default=TOTAL_STEPS)
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--tokenizador", type=Path, default=TOKENIZADOR_OFICIAL)
    ap.add_argument("--dispositivo", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--sintetico", action="store_true", help="Usa filas sinteticas para smoke test")
    ap.add_argument("--sin-checkpoints", action="store_true")
    ap.add_argument("--chunk-rows", type=int, default=50_000)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.micro_batch <= 0 or args.lote % args.micro_batch != 0:
        raise ValueError("--micro-batch debe dividir a --lote")

    random.seed(args.semilla)
    np.random.seed(args.semilla)
    torch.manual_seed(args.semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.semilla)

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.dispositivo == "auto"
        else args.dispositivo
    )

    cfg = build_gen10_config()
    model = LexicalCopyMoEModel(cfg, tokenizer_dir=args.tokenizador).to(device)
    model.train()

    lang_weighter = CausalLangRouterWeighter(
        tokenizer_dir=args.tokenizador,
        vocab_size=cfg.vocab_size,
        eos_token_id=cfg.eos_token_id,
        byte_exp=0.35,
    ).to(device)

    opt = NorMuonAdamW(
        model,
        muon_lr=0.016,
        muon_wd=0.02,
        embed_lr=0.009,
        embed_wd=0.0,
        lex_lr=0.008,
        lex_wd=0.04,
        bigram_logit_lr=0.004,
        bigram_logit_wd=0.08,
        head_lr=0.0018,
        head_wd=0.02,
        norm_lr=0.0015,
        router_lr=0.0015,
        ns_steps=5,
        expert_ns_steps=5,
        ns_polish=True,
        use_cwd=True,
        split_qkv=True,
        decoupled_clip=True,
        decouple_lex_clip=True,
        use_ademamix_dense=True,
        ademamix_include_embed=False,
        ademamix_alpha=3.0,
        ademamix_beta2=0.999,
        ademamix_beta3=0.995,
        ademamix_t_warmup=2000,
    )
    ema = ModelEMA(model, min_decay=0.002, every=4)

    if args.sintetico:
        rows_2d = _make_synthetic_rows(cfg.vocab_size, args.semilla, n_rows=max(16, args.lote * 2))
        chunk_rows = min(args.chunk_rows, max(4, args.lote))
    else:
        rows_2d = _load_rows_hf_strict_500k(REVISION_DATOS, MAX_DISTINCT_ROWS)
        chunk_rows = args.chunk_rows

    eff_rows = int(rows_2d.shape[0])
    ng_mgr = JointNgramTableManager(
        rows_2d=rows_2d,
        max_rows=eff_rows,
        chunk_rows=chunk_rows,
        orders=cfg.joint_ngram_orders,
        eos_token_id=cfg.eos_token_id,
        min_count=2,
        cache_dir=(args.salida / "joint_tables") if not args.sin_checkpoints else None,
        device=device,
    )

    acct = model.param_and_flops_accounting(CTX_LEN)
    ns_per_step = opt.ns_flops_per_step()
    total_rows = args.pasos * args.lote
    distinct_rows = min(total_rows, MAX_DISTINCT_ROWS)
    filas_repetidas = max(0, total_rows - MAX_DISTINCT_ROWS)
    total_tokens = total_rows * CTX_LEN
    print(
        json.dumps(
            {
                "total_params": acct["total_params"],
                "active_params": acct["active_params"],
                "active_params_strict_vocab": acct["active_params_strict_vocab"],
                "tokens": total_tokens,
                "distinct_rows": distinct_rows,
                "filas_repetidas": filas_repetidas,
                "flops_6nd": acct["flops_6n_per_tok"] * total_tokens,
                "flops_6nd_strict_vocab": acct["flops_6n_strict_vocab_per_tok"] * total_tokens,
                "flops_ftri": acct["flops_ftri_per_tok"] * total_tokens,
                "flops_ns": ns_per_step * args.pasos,
                "flops_ftri_mas_ns": acct["flops_ftri_per_tok"] * total_tokens + ns_per_step * args.pasos,
            },
            indent=2,
        ),
        flush=True,
    )

    grad_accum = args.lote // args.micro_batch
    warmup_steps = max(1, int(args.pasos * 0.015))
    milestone_map = {max(1, round(args.pasos * f)): name for f, name in CORTES_OFICIALES}
    use_bf16 = device.type == "cuda"
    cursor = 0
    rows_served = 0
    args.salida.mkdir(parents=True, exist_ok=True)

    for step in range(args.pasos):
        lex_p, res_p = compute_epoch_floor18_dropout(step, args.pasos, args.lote, eff_rows)
        model.set_dropout_probs(lex_p, res_p, lex_p)
        lr_scale = compute_lr_scale(step, args.pasos, warmup_steps)
        opt.set_lr_scale(lr_scale)
        opt.zero_grad(set_to_none=True)

        ng_tag, ng_tabs = ng_mgr.get_train_table(rows_served)
        ng_mix_w = 0.0 if ng_tag is None else (1.0 - float(cfg.joint_ngram_net_w))
        z_loss_scale = 0.5 if step >= int(args.pasos * 0.60) else 1.0
        step_loss = 0.0

        for _ in range(grad_accum):
            idxs = [(cursor + i) % eff_rows for i in range(args.micro_batch)]
            cursor = (cursor + args.micro_batch) % eff_rows
            rows_served += args.micro_batch
            batch = torch.from_numpy(np.asarray(rows_2d[idxs], dtype=np.int64)).to(device)
            x, y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
            rw = lang_weighter(x)
            doc_ids = (x == cfg.eos_token_id).cumsum(dim=1)
            ng_f, ng_B, ng_S, ng_A, _ = ng_lookup_feats(
                ng_tabs, cfg.joint_ngram_orders, x, doc_ids, targets=y, eos_token_id=cfg.eos_token_id
            )
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with amp_ctx:
                loss = (
                    model(
                        x,
                        targets=y,
                        router_weights=rw,
                        z_loss_scale=z_loss_scale,
                        ng_f=ng_f,
                        ng_B=ng_B,
                        ng_S=ng_S,
                        ng_A=ng_A,
                        ng_mix_w=ng_mix_w,
                    )
                    / grad_accum
                )
            loss.backward()
            step_loss += float(loss.detach().item())

        opt.clip_grads(1.0)
        opt.step()
        gamma = compute_moe_gamma(step + 1, args.pasos)
        model.finalize_moe_step(gamma=gamma, center_bias=True)
        ema.update(model, step + 1)

        if (step + 1) == 1 or (step + 1) % 250 == 0 or (step + 1) == args.pasos:
            print(f"paso {step + 1}/{args.pasos} | loss={step_loss:.4f} | lr_scale={lr_scale:.4f}", flush=True)

        if not args.sin_checkpoints and (step + 1) in milestone_map:
            cut_name = milestone_map[step + 1]
            seen_distinct = min(eff_rows, rows_served)
            ng_export = ng_mgr.get_prefix_table_cpu(seen_distinct)
            if cut_name == "ck_100":
                # En el corte final se exporta live (seleccionado en validacion limpia frente a EMA).
                model.export_hf(args.salida / cut_name, args.tokenizador, dtype=torch.bfloat16, ng_tabs=ng_export)
            else:
                with ema.apply_to(model):
                    model.export_hf(args.salida / cut_name, args.tokenizador, dtype=torch.bfloat16, ng_tabs=ng_export)


if __name__ == "__main__":
    main()
