# SPDX-License-Identifier: Apache-2.0
"""Batán-98M, Minigolfo en una GPU. Ejecutar python -m batan.train.

Se conserva el orden del corpus y el formato de checkpoints de baseline/train.py.
Solo se entrena sobre el primer fichero. La evaluación se ejecuta por separado.
"""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import GPTNeoXConfig, PreTrainedTokenizerFast

from . import modeling_innovation as model
from .optim import Polar
from .reference import Book, refresh_step

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
TOKEN_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
TRAIN_SHA = "cad2cfd4540c490ec3bc729b6ffc3702910699b935aad0b147d9c7de1e6eaa47"
SHAPE = {"vocab": 16384, "layers": 12, "width": 768, "heads": 12, "mlp": 3072}
CTX, BATCH, STEPS = 1000, 64, 7812
CUTS = {round(STEPS * k / 100): k for k in (10, 25, 50, 75, 100)}
VARIANT = "batan-98m"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_rows():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        DATASET, "data/train-00000-of-00004.parquet", repo_type="dataset", revision=REVISION
    )
    col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
    if len(col) != 500000 or not np.all(col.value_lengths().to_numpy() == CTX + 1):
        raise ValueError("Bloques de entrenamiento incorrectos")
    rows = col.flatten().to_numpy().astype("<u2", copy=False).reshape(-1, CTX + 1)
    if hashlib.sha256(rows).hexdigest() != TRAIN_SHA:
        raise ValueError("No coinciden los tokens de entrenamiento")
    return rows


def rate(step):
    # La misma tasa en los dos medios lotes que consumen 128 filas.
    i, total = step // 2, STEPS // 2
    warm = int(total * 0.02)
    if i < warm:
        return 0.0006 * (i + 1) / warm
    u = (i - warm) / (total - warm - 1)
    return 0.0006 * (0.1 + 0.45 * (1 + math.cos(math.pi * min(u, 1))))


def budget(net, opt, steps=STEPS, batch=BATCH, context=CTX):
    params = sum(p.numel() for p in net.parameters())
    buffers = [t for name, t in net.named_buffers() if name not in ("cos", "sin", "mu")]
    table = sum(t.numel() for t in buffers)
    polar = 0
    t = opt.tile
    for p, transposed in opt.matrices:
        a, b = p.T.shape if transposed else p.shape
        # Dos productos rectangulares y uno cuadrado por iteración.
        polar += steps * 5 * (a // t) * (4 * t * t * b + 2 * t**3)
    centroid = steps * 2 * model.V * net.dim * (model.TOP + 1) if net.mem and net.recipe != "shift" else 0
    tokens = steps * batch * context
    nominal = 6 * params * tokens
    return {
        "parametros": params,
        "elementos_safetensors": params + table,
        "bytes_referencia": sum(t.numel() * t.element_size() for t in buffers),
        "tokens": tokens,
        "flops_6nd": nominal,
        "flops_polar": polar,
        "flops_centroides_cota": centroid,
        "subtotal": nominal + polar + centroid,
        "atencion_comun_fuera_de_6nd": 6 * len(net.blocks) * net.dim * context * tokens,
    }


def update(net, opt, rows, microbatch, i, device):
    """El prefijo de referencia ya está instalado. Se congela durante la acumulación."""
    net.center()
    opt.param_groups[0]["lr"] = rate(i)
    opt.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    x = torch.from_numpy(rows.astype("int64")).to(device)
    for part in x.split(microbatch):
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            z = net(part[:, :-1])
            # La ejecución original retuvo CE por token en los ocho últimos pasos
            # para un diagnóstico separado. Preservamos su orden de reducción.
            ce = F.cross_entropy(
                z.flatten(0, 1).float(),
                part[:, 1:].reshape(-1),
                reduction="none" if i >= STEPS - 8 else "mean",
            )
            del z
        loss = (ce.mean() if ce.ndim else ce) * (len(part) / len(x))
        loss.backward()
        total += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return total, norm


def refresh(net, book, rows, completed, batch=BATCH):
    if book is not None and completed and refresh_step(completed) == completed:
        book.advance(rows, completed * batch)
        net.install(book.reference())


def save_hf(net, shape, dest):
    """Módulo autocontenido, con los mismos nombres de tensores que en la ejecución original."""
    cfg = GPTNeoXConfig(
        vocab_size=model.V,
        hidden_size=shape["width"],
        num_hidden_layers=shape["layers"],
        num_attention_heads=shape["heads"],
        intermediate_size=shape["mlp"],
        hidden_act="gelu",
        max_position_embeddings=CTX,
        use_parallel_residual=False,
        tie_word_embeddings=False,
        rotary_pct=1.0,
        rope_theta=10000.0,
        attention_bias=True,
        layer_norm_eps=1e-5,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        bos_token_id=0,
        eos_token_id=1,
        use_cache=False,
    )
    cfg.auto_map = {"AutoModelForCausalLM": "modeling_innovation.InnovationLM"}
    cfg.architectures = ["InnovationLM"]
    cfg.innovation_shape, cfg.innovation_recipe = shape, net.recipe
    cfg.save_pretrained(dest)
    shutil.copyfile(model.__file__, dest / "modeling_innovation.py")
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(TOKENIZER),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    )
    tok.save_pretrained(dest)
    shutil.copyfile(TOKENIZER, dest / "tokenizer.json")
    save_file(
        {"network." + k: v.contiguous() for k, v in net.state_dict().items()},
        str(dest / "model.safetensors"),
        metadata={"format": "pt"},
    )


def checkpoint(net, opt, folder, config, done, seconds, peak=0):
    # El estado pendiente permite repetir una escritura interrumpida.
    # Nunca se reescriben los cortes de una ejecución incompatible.
    state = folder / "resume.pt"
    pending = folder / "resume.tmp.pt"
    torch.save(
        {
            "model": net.state_dict(),
            "opt": opt.state_dict(),
            "step": done,
            "seconds": seconds,
            "config": config,
            "peak": peak,
        },
        pending,
    )
    if done in CUTS:
        dest = folder / f"ck_{CUTS[done]:03}"
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            save_hf(net, config["shape"], Path(tmp))
            dest.mkdir(exist_ok=True)
            for p in Path(tmp).iterdir():
                p.replace(dest / p.name)
    pending.replace(state)


def restore(net, opt, folder, config):
    path = folder / "resume.pt"
    if not path.exists():
        if any(folder.glob("ck_*")):
            raise ValueError("Hay checkpoints sin estado. Usa una carpeta nueva.")
        return 0, 0.0, 0
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["config"] != config or state["step"] != state["opt"]["steps"] or not 0 <= state["step"] <= STEPS:
        raise ValueError("El estado no corresponde a esta ejecución")
    net.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    # Los buffers congelados se han recuperado. El histograma de CPU se
    # reconstruye en el siguiente refresco usando solo las filas ya entrenadas.
    return state["step"], state["seconds"], state["peak"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semilla", type=int, default=101)
    parser.add_argument("--microbatch", type=int, default=16)
    parser.add_argument("--receta", choices=model.RECIPES, default="full")
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    if args.microbatch <= 0 or BATCH % args.microbatch:
        parser.error("El microbatch debe dividir 64")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("El entrenamiento requiere una GPU con BF16")
    if sha(TOKENIZER) != TOKEN_SHA:
        raise ValueError("Tokenizador inesperado")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    variant = VARIANT if args.receta == "full" else VARIANT + "-" + args.receta
    folder = args.salida or Path("resultados/batan/minigolfo") / f"{variant}-s{args.semilla}"
    folder.mkdir(exist_ok=True, parents=True)
    cfg = {
        "shape": SHAPE,
        "recipe": args.receta,
        "seed": args.semilla,
        "batch": BATCH,
        "microbatch": args.microbatch,
        "context": CTX,
        "steps": STEPS,
        "revision": REVISION,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "source": {
            p.name: sha(p) for p in Path(__file__).parent.glob("*.py") if not p.name.startswith("test_")
        },
    }
    rows = load_rows()
    torch.manual_seed(args.semilla)
    net = model.Innovation(SHAPE, args.receta).to("cuda")
    opt = Polar(net, "cuda")
    cost = budget(net, opt)
    if cost["subtotal"] > 3 * 10**17:
        raise ValueError("Presupuesto insuficiente")
    first, elapsed, peak = restore(net, opt, folder, cfg)
    book = None if args.receta == "dense" else Book(dense=True)
    if first == STEPS and (folder / "resumen.json").exists():
        print("Ejecución ya completada", folder)
        return
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(first, STEPS):
        refresh(net, book, rows, i)
        loss, norm = update(net, opt, rows[i * BATCH : (i + 1) * BATCH], args.microbatch, i, "cuda")
        done = i + 1
        if done % 50 == 0 or done in CUTS or done == 1:
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            if not math.isfinite(loss.item()):
                raise FloatingPointError(done)
            print({"paso": done, "ce": loss.item(), "norma": norm.item(), "segundos": elapsed}, flush=True)
            if done in CUTS or done % 250 == 0:
                peak = max(peak, torch.cuda.max_memory_allocated())
                checkpoint(net, opt, folder, cfg, done, elapsed, peak)
            start = time.perf_counter()
    report = dict(
        etapa="minigolfo",
        variante=variant,
        parcial=False,
        semilla=args.semilla,
        **cost,
        gpus=1,
        gpu=cfg["gpu"],
        segundos=elapsed,
        horas_gpu=elapsed / 3600,
        tokens_por_s=cost["tokens"] / elapsed,
        vram_max_gb=peak / 2**30,
        dataset=DATASET,
        revision=REVISION,
        torch=cfg["torch"],
        config=cfg,
    )
    (folder / "resumen.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    main()
