"""Entrena Botijo v3 (Cauce-MoE con NorMuon V5) en MiniGolfo (500M tokens, <= 3e17 FLOPs).

Base: cauce_moe/train.py de maarcoscuesta18 (PR 108, Apache-2.0). Cambios de Botijo v3:
- GPUs sin BF16 (T4): autocast FP16 con escalado dinámico; si un paso desborda se repite el mismo
  lote con media escala, contando esas filas en el presupuesto.
- Pérdida ponderada por fuente: la masa nominal de Wiki sube del 20 al 45 % entre el 60 y el 85 %
  (como Brétema v7). Datos y orden sin cambios.
- --limite para parar a tiempo en Kaggle, guardar el estado y continuar en otra sesión; --repo para
  el tokenizador; ejecución en CPU para pruebas.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch._dynamo
import torch.distributed as dist
from huggingface_hub import hf_hub_download
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.parallel import DistributedDataParallel
from transformers import PreTrainedTokenizerFast

from modeling_cauce_moe import CauceMoEConfig, CauceMoELM
from optim import NorMuonV5MoE

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
DATA = "rubenfb23/parametro-golfo-train"
REV = "afaac338583a34e7437504a26f2bfb12f7424285"
T = 1000
LIMITE = 3 * 10**17


def plan(batch=40, world=1):
    if batch < 1 or 500_000 % batch or world < 1 or batch % world:
        raise ValueError("--lote debe dividir 500.000 y ser múltiplo del número de GPU")
    steps = 500_000 // batch
    if steps % 20:
        raise ValueError("Se necesitan pasos múltiplos de 20 para los cinco cortes exactos")
    return batch, steps, {steps * p // 100: p for p in (10, 25, 50, 75, 100)}


def microbatch(batch, world, micro):
    local = batch // world
    if micro is None:
        return max(n for n in range(1, min(local, 20) + 1) if local % n == 0)
    if micro < 1 or local % micro:
        raise ValueError("--micro debe dividir el lote local")
    return micro


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(count, path=None):
    """Primeras `count` filas en orden y máscara de las que vienen de Wiki."""
    if path is None:
        path = hf_hub_download(DATA, "data/train-00000-of-00004.parquet", repo_type="dataset", revision=REV)
        if digest(path) != "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766":
            raise ValueError("Parquet incorrecto")
    batch = next(pq.ParquetFile(path).iter_batches(batch_size=count, columns=["tokens", "source"]))
    tokens = torch.from_numpy(batch.column(0).flatten().to_numpy().reshape(count, T + 1).astype("int32"))
    wiki = torch.tensor([s == "wiki" for s in batch.column(1).to_pylist()])
    if count == 500_000 and int(wiki.sum()) != 100_000:
        raise ValueError("Reparto de fuentes inesperado")
    return tokens, wiki


def source_weights(wiki, frac):
    """Brétema v7: la masa nominal de Wiki sube del 20 al 45 % entre el 60 y el 85 % del recorrido."""
    share = .20 + min(.25, max(0., frac - .60))
    return torch.where(wiki, share / .20, (1 - share) / .80).float()


def lookup_params(model):
    c = model.config
    n = model.tokens.weight.numel()
    if c.pairs:
        n += model.pairs.weight.numel()
    if c.lex_tables:
        n += sum(t.weight.numel() for t in model.lex)
    rows = c.hidden_size + (64 if c.pairs else 0) + c.lex_dim * len(c.lex_tables)
    return n, rows


def param_counts(model):
    """Totales y activos por token. Las tablas que se indexan cuentan con una fila cada una."""
    c = model.config
    total = sum(p.numel() for p in model.parameters())
    inactive_experts = c.num_experts - c.top_k
    inactive = sum(
        inactive_experts * 2 * c.hidden_size * c.expert_size
        for _ in model.layers
    )
    lookup, rows = lookup_params(model)
    return total, total - inactive - lookup + rows


def budget(model, opt, batch=40, micro=None):
    c = model.config
    n_total, n_active = param_counts(model)
    _, steps, _ = plan(batch, opt.world)
    microbatch(batch, opt.world, micro)
    tokens = batch * T * steps
    ptr_total = c.pointer_heads * c.pointer_dim
    d, layers = c.hidden_size, c.num_hidden_layers
    router = d * c.num_experts * layers
    pointer = d * (3 * ptr_total + c.pointer_heads + 1)
    lookup, lookup_rows = lookup_params(model)
    ns, scalar = opt.costs()
    adam = sum(p.numel() for group in opt.adam.param_groups for p in group["params"])
    # Cotas por canal, activación, puntuación de atención, experto y logit (ida y vuelta).
    allowance = layers * (256 * d + 16 * (c.shared_size + c.top_k * c.expert_size)
                          + 32 * c.num_attention_heads * T + 256 * c.num_experts)
    allowance += 32 * (c.vocab_size + c.pointer_heads * T)
    parts = dict(
        modelo=6 * (n_active - lookup_rows - router - pointer) * tokens,
        router=6 * router * tokens,
        puntero=6 * (pointer + T * ptr_total) * tokens,
        atencion=6 * (T + 1) * d * layers * tokens,
        flash_recomputacion=(T + 1) * d * layers * tokens,
        escalares_modelo=allowance * tokens,
        normuon_ns=ns * steps,
        normuon_escalares=scalar * steps,
        adamw_clip=(32 * adam + 8 * n_total) * opt.world * steps,
        ema=3 * (n_total + layers * c.num_experts) * steps,
        indices=(32 + 128 * layers * c.top_k) * tokens,
    )
    flops_6nd_activos = 6 * n_active * tokens
    flops_total = sum(parts.values())
    if max(flops_6nd_activos, flops_total) > LIMITE or tokens > 500_000_000:
        raise ValueError(f"Fuera del presupuesto de MiniGolfo: 6ND_act={flops_6nd_activos:.3e}, total={flops_total:.3e}")
    # Filas que se pueden ejecutar de más (lotes repetidos por desbordamiento de FP16) sin pasar de 3e17.
    fila_6nd = 6 * n_active * T
    fila_ops = (flops_total - parts["normuon_ns"] - parts["normuon_escalares"] - parts["adamw_clip"]
                - parts["ema"]) // (steps * batch)
    extra = max(0, min((LIMITE - flops_6nd_activos) // fila_6nd, (LIMITE - flops_total) // fila_ops))
    return dict(
        parametros=n_total, activos=n_active, tokens=tokens,
        flops_6nd_activos=flops_6nd_activos, flops_6nd=flops_6nd_activos, flops=flops_total, desglose=parts,
        flops_por_fila_6nd=fila_6nd, flops_por_fila=fila_ops, filas_extra_max=int(extra),
    )


def make_cfg(net, opt, *, seed, batch_size, micro, steps, cuts, compile_attn, gamma):
    c = net.config
    return dict(
        arquitectura="botijo-v3", semilla=seed, lote=batch_size, micro=micro, contexto=T, pasos=steps,
        compilar=compile_attn, gpus=opt.world, torch=str(torch.__version__),
        checkpoints={f"ck_{p:03d}": step for step, p in cuts.items()},
        capas=c.num_hidden_layers, ancho=c.hidden_size, cabezas=c.num_attention_heads, kv_cabezas=c.num_key_value_heads,
        xsa=c.xsa, gated=c.gated, value_residual=c.value_residual, unet_skips=c.unet_skips,
        shared_size=c.shared_size, num_experts=c.num_experts, top_k=c.top_k, expert_size=c.expert_size,
        pointer_heads=c.pointer_heads, pointer_dim=c.pointer_dim, pairs=c.pairs,
        lex_tables=list(c.lex_tables), lex_dim=c.lex_dim, ponderacion_fuente="wiki 20→45 % entre 60 y 85 %",
        calendario="calentamiento 30, caída lineal desde el 55 % y 1−√t desde el 75 % hasta 0,03",
        aux_loss_coef=c.aux_loss_coef, router_gamma=gamma,
        optimizador="normuon-v5-adamw", lr_muon=opt.lr_muon, wd_muon=opt.wd_muon,
        ns_trunk=opt.ns_trunk, ns_experts=opt.ns_experts, strength=opt.strength,
        beta2=opt.beta2, adapt=opt.adapt, grad_stats=opt.grad_stats, refine=opt.refine, grupo_qk=opt.qk_group,
        max_ratio=opt.max_ratio, dataset=DATA, revision_datos=REV,
        arquitectura_base="cauce-moe16-v5 (maarcoscuesta18, PR 108)",
        codigo={f: digest(Path(__file__).with_name(f)) for f in ("train.py", "modeling_cauce_moe.py", "optim.py")},
        **budget(net, opt, batch_size, micro),
    )


def trim_log(path, step):
    """Descarta solo la cola no consolidada. Un paso sin salto de línea no está completo."""
    if not path.exists():
        return
    with path.open("rb+") as f:
        while line := f.readline():
            pos = f.tell() - len(line)
            try:
                complete = line.endswith(b"\n") and json.loads(line)["paso"] <= step
            except (ValueError, KeyError, TypeError):
                if f.peek(1):
                    raise
                complete = False
            if not complete:
                f.truncate(pos)
                break


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare_output(out, cfg, start):
    out.mkdir(exist_ok=True, parents=True)
    recipe = out / "receta.json"
    if recipe.exists() and json.loads(recipe.read_text(encoding="utf-8")) != cfg:
        raise ValueError("La carpeta contiene otra receta. Usa otra salida o recupera el código original.")
    for pattern in ("ck_[0-9][0-9][0-9].tmp", "prueba_[0-9]*.tmp"):
        for path in out.glob(pattern):
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
    (out / "resume.tmp").unlink(missing_ok=True)
    trim_log(out / "log.jsonl", start)
    write_json(recipe, cfg)


def save_resume(out, state, tmp_dir=None):
    tmp = out / "resume.tmp"
    if tmp_dir is None:
        torch.save(state, tmp)
    else:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_dir) as stage:
            local = Path(stage) / "resume.pt"
            torch.save(state, local)
            shutil.copyfile(local, tmp)
    # La sustitución final siempre ocurre en el mismo sistema de archivos.
    tmp.replace(out / "resume.pt")


def export(out, name, net, tok, ema):
    tmp = out / (name + ".tmp")
    net.save_pretrained(tmp, state_dict=ema)
    tok.save_pretrained(tmp)
    tmp.rename(out / name)
    print("checkpoint", name, flush=True)


def backward_step(forward, batch, micro, rank, world, device, bf16, aux_coef, weights=None, loss_scale=1.0):
    """Acumula el gradiente del lote. bf16 puede ser True/False o el dtype del autocast.

    Devuelve (pérdida de lenguaje sin ponderar, auxiliar, pérdida ponderada) promediadas en el lote.
    """
    dtype = torch.bfloat16 if bf16 is True else (bf16 or None)
    chunks = batch[rank::world].split(micro)
    parts = weights[rank::world].split(micro) if weights is not None else [None] * len(chunks)
    losses = torch.zeros(3, device=device)
    for j, (chunk, w) in enumerate(zip(chunks, parts)):
        xy = chunk.to(device, dtype=torch.long, non_blocking=True)
        defer = world > 1 and j + 1 < len(chunks)
        with forward.no_sync() if defer else contextlib.nullcontext():
            with torch.autocast(device.type, dtype or torch.bfloat16, enabled=dtype is not None):
                per_row, aux = forward(xy[:, :-1], targets=xy[:, 1:], return_aux=aux_coef > 0, per_row=True)
            nll = per_row.mean()
            weighted = nll if w is None else (per_row * w.to(device)).mean()
            scale = len(chunk) / len(batch)
            total = weighted + aux_coef * aux
            (total * (scale * world * loss_scale)).backward()
        losses.add_(torch.stack((nll.detach(), aux.detach(), weighted.detach())), alpha=scale)
    return losses


def sync_router(net, world, gamma, log):
    if world > 1:
        for layer in net.layers:
            dist.all_reduce(layer.moe._load_counts)
    return net.update_router_bias(gamma, log=log)


def train(out, *, seed=101, batch_size=40, micro=None, stop=None, compile_attn=True, gamma=0.01,
          model_cfg=None, opt_cfg=None, plan_only=False, resume_every=1250, tmp_dir=None, limit=None,
          data_path=None):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    _, steps, cuts = plan(batch_size, world)
    micro = microbatch(batch_size, world, micro)
    stop = steps if stop is None else stop
    if not 1 <= stop <= steps or resume_every < 1 or not 0 <= gamma < math.inf:
        raise ValueError("--hasta, --resume-every o --router-gamma inválido")
    config = CauceMoEConfig(**(model_cfg or {}))
    options = dict(batch=batch_size, seed=seed, world=world, **(opt_cfg or {}))
    with torch.device("meta"):
        model = CauceMoELM(config)
        optimizer = NorMuonV5MoE(model, **options)
        cfg = make_cfg(model, optimizer, seed=seed, batch_size=batch_size, micro=micro, steps=steps,
                       cuts=cuts, compile_attn=compile_attn, gamma=gamma)
    if plan_only:
        cfg.update(salida=str(out), hasta=stop, resume_every=resume_every)
        if int(os.environ.get("RANK", "0")) == 0:
            print(json.dumps(cfg, indent=2), flush=True)
        return cfg
    if (out / "resumen.json").exists():
        if int(os.environ.get("RANK", "0")) == 0:
            print("La ejecución ya terminó:", out / "resumen.json", flush=True)
        return None

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    try:
        # El coste causal presupone SDPA fusionada. Fallar si solo hay atención densa.
        ctx = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]) if cuda else contextlib.nullcontext()
        with ctx:
            run_training(out, config, options, cfg, cuts, stop, local, resume_every, tmp_dir, limit, data_path)
    finally:
        if world > 1:
            dist.destroy_process_group()


def amp_dtype(device):
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def run_training(out, config, options, cfg, cuts, stop, local, resume_every, tmp_dir, limit=None, data_path=None):
    world, steps, batch_size = cfg["gpus"], cfg["pasos"], cfg["lote"]
    rank = dist.get_rank() if world > 1 else 0
    cuda = torch.cuda.is_available()
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    main_rank = rank == 0
    amp = amp_dtype(device)
    if device.type == "cpu" and os.environ.get("BOTIJO_AMP") == "fp16":  # solo pruebas
        amp = torch.float16
    scaling = amp == torch.float16
    cfg.update(gpu=(f"{world} × " if world > 1 else "") + (torch.cuda.get_device_name() if cuda else "cpu"),
               precision={torch.bfloat16: "bf16", torch.float16: "fp16"}.get(amp, "fp32"),
               sdpa=["flash", "efficient"])
    if digest(TOKENIZER) != "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55":
        raise ValueError("Tokenizador incorrecto")
    torch.manual_seed(cfg["semilla"])
    torch.set_float32_matmul_precision("highest")
    net = CauceMoELM(config).to(device).train()
    opt = NorMuonV5MoE(net, **options)
    resume, log = out / "resume.pt", out / "log.jsonl"
    start, elapsed, pending, ema = 0, 0., None, None
    loss_scale, retries, extra, skipped = 2. ** 16, 0, 0, 0
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        if saved["cfg"] != cfg:
            raise ValueError("Reanudación incompatible. Revisa la receta y la revisión del código.")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        start, elapsed, pending = saved["step"], saved["elapsed"], saved["export"]
        loss_scale, retries, extra, skipped = saved["fp16"]
        if main_rank:
            ema = {k: v.to(device) for k, v in saved["ema"].items()}
            print(f"Reanudo desde el paso {start} ({elapsed / 3600:.2f} h ya entrenadas)", flush=True)
        del saved
    if start > stop:
        raise ValueError("--hasta es anterior al paso guardado")
    if cfg["compilar"] and cuda:
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.config.cache_size_limit = 64
        for layer in net.layers:
            layer.attn_sublayer = torch.compile(layer.attn_sublayer, dynamic=False)
    # Los contadores son locales hasta el final de la acumulación; DDP no debe pisarlos.
    forward = net
    if world > 1:
        forward = DistributedDataParallel(net, device_ids=[local] if cuda else None, broadcast_buffers=False,
                                          gradient_as_bucket_view=True)
    tok = params = None
    if main_rank:
        prepare_output(out, cfg, start)
        tok = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>",
                                      clean_up_tokenization_spaces=False)
        params = list(net.state_dict().values())
        if ema is None:
            ema = {k: v.clone() for k, v in net.state_dict().items()}
        if pending and not (out / pending).exists():
            export(out, pending, net, tok, ema)
        print(json.dumps(cfg), flush=True)
    if world > 1:
        dist.barrier()
    data, wiki = rows(stop * batch_size, data_path) if start < stop else (None, None)
    t0 = time.monotonic() - elapsed
    session0, first = time.monotonic(), start
    extra_max = cfg["filas_extra_max"]
    hooks = json.loads(os.environ.get("BOTIJO_PRUEBA", "{}")) if data_path is not None else {}
    status, step, lr = "terminado", start, 0.

    def state(step, name):
        return dict(cfg=cfg, step=step, elapsed=time.monotonic() - t0, model=net.state_dict(), ema=ema,
                    opt=opt.state_dict(), export=name, fp16=[loss_scale, retries, extra, skipped])

    with log.open("a", buffering=1, encoding="utf-8") if main_rank else contextlib.nullcontext() as stream:
        for i in range(start, stop):
            step = i + 1
            save = step % resume_every == 0 or step in cuts or step == stop
            logging = step <= 3 or step % 25 == 0 or save
            batch = data[i * batch_size:step * batch_size]
            weights = source_weights(wiki[i * batch_size:step * batch_size], step / steps)
            for attempt in range(40):
                net.zero_grad(set_to_none=True)
                for layer in net.layers:
                    layer.moe._load_counts.zero_()
                scale = loss_scale if scaling else 1.0
                if attempt == 0 and step in hooks.get("desborde", []):
                    scale = float("inf")
                losses = backward_step(forward, batch, cfg["micro"], rank, world, device, amp,
                                       cfg["aux_loss_coef"], weights, scale)
                if scale != 1.0:
                    torch._foreach_mul_([p.grad for p in net.parameters() if p.grad is not None], 1.0 / scale)
                grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                update = bool(torch.isfinite(grad))
                if update:
                    break
                if not scaling and not hooks:
                    raise FloatingPointError(f"Gradiente no finito en el paso {step}")
                loss_scale /= 2
                if extra + batch_size > extra_max:
                    skipped += 1
                    if main_rank:
                        print(f"paso {step}: gradiente no finito y sin margen de cómputo; no actualizo", flush=True)
                    break
                retries += 1
                extra += batch_size
                if main_rank:
                    print(f"paso {step}: gradiente no finito, repito el lote con escala {loss_scale:g}", flush=True)
            else:
                raise FloatingPointError(f"El paso {step} no da gradientes finitos")
            if update:
                lr = opt.step(i, steps)
                gamma = cfg["router_gamma"] if step <= steps * 9 // 10 else 0.
                stats = sync_router(net, world, gamma, logging and main_rank)
            else:
                for layer in net.layers:
                    layer.moe._load_counts.zero_()
                stats = None
            stats = stats or {}
            if scaling and step % 1000 == 0 and loss_scale < 2. ** 24:
                loss_scale *= 2
            if main_rank:
                torch._foreach_lerp_(list(ema.values()), params, max(1.0 / step, .005))
            if logging:
                peak = torch.tensor(torch.cuda.max_memory_allocated() if cuda else 0, device=device)
                if world > 1:
                    dist.all_reduce(losses)
                    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                if main_rank:
                    if cuda:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - t0
                    rate = (step - first) * batch_size * T / max(time.monotonic() - session0, 1e-9)
                    nll, aux, weighted = losses.tolist()
                    rec = dict(paso=step, tokens=step * batch_size * T, perdida=nll, perdida_aux=aux,
                               perdida_ponderada=weighted, grad=grad.item() if update else None, lr=lr,
                               escala=loss_scale, repeticiones=retries, saltados=skipped, filas_extra=extra,
                               segundos=elapsed, tokens_por_s=round(rate),
                               horas_restantes=round((steps - step) * batch_size * T / max(rate, 1) / 3600, 2),
                               vram_gib=peak.item() / 2**30, **stats)
                    print(json.dumps(rec, allow_nan=False), file=stream)
                    rec.pop("asignaciones_por_capa", None)
                    print(json.dumps(rec, allow_nan=False), flush=True)
            if save:
                if main_rank:
                    name = f"ck_{cuts[step]:03d}" if step in cuts else None
                    if step == stop and name is None:
                        name = f"prueba_{step}"
                    # Primero consolidar el paso. Si se corta la exportación, se reconstruye al volver.
                    save_resume(out, state(step, name), tmp_dir)
                    if name:
                        export(out, name, net, tok, ema)
                if world > 1:
                    dist.barrier()
            if limit and step % 25 == 0 and step < stop:
                late = torch.tensor([float(time.time() > limit)], device=device)
                if world > 1:
                    dist.broadcast(late, 0)
                if late.item():
                    if main_rank and not save:
                        save_resume(out, state(step, None), tmp_dir)
                    if world > 1:
                        dist.barrier()
                    status = "pausa"
                    if main_rank:
                        print(f"Se acaba el tiempo de la sesión: estado guardado en el paso {step}.", flush=True)
                    break
    if status == "terminado" and stop < steps:
        status = "pausa"
    if main_rank and status == "terminado":
        peak = max(json.loads(line)["vram_gib"] for line in log.read_text(encoding="utf-8").splitlines())
        summary = dict(**cfg, segundos=elapsed, horas_gpu=elapsed * world / 3600,
                       tokens_por_s=round(cfg["tokens"] / elapsed), vram_max_gib=peak,
                       vram_max_gb=peak * 2**30 / 1e9, repeticiones_por_desbordamiento=retries,
                       pasos_sin_actualizar=skipped, filas_extra=extra,
                       flops_ejecutados_6nd=cfg["flops_6nd"] + extra * cfg["flops_por_fila_6nd"],
                       flops_ejecutados=cfg["flops"] + extra * cfg["flops_por_fila"])
        write_json(out / "resumen.json", summary)
        (out / "resume.pt").unlink(missing_ok=True)
        print(json.dumps(summary), flush=True)
    if main_rank:
        write_json(out / "estado_sesion.json", dict(estado=status, paso=step, pasos=steps))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--lote", type=int, default=40)
    ap.add_argument("--micro", type=int)
    ap.add_argument("--hasta", type=int)
    ap.add_argument("--num-experts", type=int, default=24)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--expert-size", type=int, default=576)
    ap.add_argument("--shared-size", type=int, default=768)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--pointer-heads", type=int, default=4)
    ap.add_argument("--pointer-dim", type=int, default=32)
    ap.add_argument("--lr-muon", type=float, default=0.010)
    ap.add_argument("--wd-muon", type=float, default=0.02)
    ap.add_argument("--ns-trunk", type=int, default=5)
    ap.add_argument("--ns-experts", type=int, default=3)
    ap.add_argument("--strength", type=float, default=0.25)
    ap.add_argument("--beta2", type=float)
    ap.add_argument("--adapt", type=float, default=0.05)
    ap.add_argument("--router-gamma", type=float, default=0.01)
    ap.add_argument("--aux-loss", type=float, default=0.01)
    ap.add_argument("--sin-compilar", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--refine", type=int, choices=(0, 1), default=0)
    ap.add_argument("--max-ratio", type=float, default=0.)
    ap.add_argument("--resume-every", type=int, default=1250)
    ap.add_argument("--tmp-dir", type=Path)
    ap.add_argument("--repo", type=Path, help="clon de parametro-golfo con el tokenizador oficial")
    ap.add_argument("--limite", type=float, help="hora Unix a partir de la cual se guarda y se para")
    ap.add_argument("--datos", type=Path, help="parquet local (solo pruebas)")
    ap.add_argument("--modelo", type=json.loads, default={}, help="cambios de configuración (solo pruebas)")
    args = ap.parse_args(argv)
    global TOKENIZER
    if args.repo is not None:
        TOKENIZER = args.repo / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    model_cfg = dict(
        num_experts=args.num_experts, top_k=args.top_k, expert_size=args.expert_size,
        shared_size=args.shared_size, num_key_value_heads=args.kv_heads,
        pointer_heads=args.pointer_heads, pointer_dim=args.pointer_dim,
        aux_loss_coef=args.aux_loss,
    ) | args.modelo
    opt_cfg = dict(
        lr_muon=args.lr_muon, wd_muon=args.wd_muon, ns_trunk=args.ns_trunk,
        ns_experts=args.ns_experts, strength=args.strength, beta2=args.beta2, adapt=args.adapt,
        refine=bool(args.refine), max_ratio=args.max_ratio,
    )
    return train(
        args.salida or ROOT / f"resultados/botijo-v3/s{args.semilla}",
        seed=args.semilla, batch_size=args.lote, micro=args.micro, stop=args.hasta,
        compile_attn=not args.sin_compilar, gamma=args.router_gamma,
        model_cfg=model_cfg, opt_cfg=opt_cfg, plan_only=args.plan,
        resume_every=args.resume_every, tmp_dir=args.tmp_dir, limit=args.limite, data_path=args.datos,
    )


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
