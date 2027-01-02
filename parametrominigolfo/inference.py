"""Comprobar el efecto de la profundidad en FP32 y cronometrar el procesamiento de contexto en BF16."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file

from .compare import read
from .modeling_doryneon import DoryNeonConfig, DoryNeonForCausalLM
from .train import (
    MODEL_FILES,
    ROOT,
    TOKENIZER,
    _fla_chunk_gated_delta_product,
    digest,
    load_rows,
)


def check_source(src):
    """Rechazar código de checkpoint desconocido antes de activar trust_remote_code."""
    for name in MODEL_FILES:
        if digest(src / Path(name).name) != digest(ROOT / name):
            raise ValueError(f"No se reconoce el código de {name}")
    cfg = read(src / "config.json")
    if (
        cfg.get("model_type") != "doryneon"
        or cfg.get("auto_map")
        != {
            "AutoConfig": "modeling_doryneon.DoryNeonConfig",
            "AutoModelForCausalLM": "modeling_doryneon.DoryNeonForCausalLM",
        }
        or cfg["n_recurrent_loops"] != 4
        or not cfg["use_loop_conditioning"]
        or digest(src / "tokenizer.json") != digest(TOKENIZER)
    ):
        raise ValueError("Se necesita un checkpoint de DoryNeon con cuatro vueltas y el tokenizador oficial")
    return cfg


def prepare_pair(src, target):
    """Compartir los mismos pesos entre las dos evaluaciones sin editar el checkpoint original."""
    cfg = check_source(src)
    for k in (1, 4):
        dst = target / f"k{k}" / "ck_100"
        dst.mkdir(parents=True)
        for name in MODEL_FILES:
            shutil.copyfile(ROOT / name, dst / Path(name).name)
        for name in ("tokenizer.json", "special_tokens_map.json", "tokenizer_config.json"):
            shutil.copyfile(src / name, dst / name)
        weights = dst / "model.safetensors"
        try:
            weights.hardlink_to(src / weights.name)
        except OSError:
            shutil.copyfile(src / weights.name, weights)
        (dst / "config.json").write_text(json.dumps({**cfg, "n_recurrent_loops": k}, indent=2))


def evaluate_fp32(src, out, batch_size=16, device="cuda"):
    """Dos exámenes completos, en directorios separados de las mediciones principales."""
    outputs = {1: out / "eval_k1", 4: out / "eval_bpb"}
    if any(p.exists() for p in outputs.values()):
        raise FileExistsError("La carpeta de controles de precisión ya contiene evaluaciones")
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out) as tmp:
        prepare_pair(src, Path(tmp))
        for k, dest in outputs.items():
            print(f"FP32, k={k}", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(ROOT / "evals/bpb_heldout/tools/evaluar_ejecucion.py"),
                    str(Path(tmp).resolve() / f"k{k}"),
                    "--cortes",
                    "ck_100",
                    "--salida",
                    str(dest.resolve()),
                    "--batch-size",
                    str(batch_size),
                    "--device",
                    device,
                    "--log-samples",
                    "--model-args-extra",
                    "dtype=float32,trust_remote_code=True",
                ],
                check=True,
                cwd=ROOT,
            )


def summarize(samples, tokens):
    result = {}
    for k, values in samples.items():
        if not len(values) or not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError(f"Tiempos inválidos para k={k}")
        p10, median, p90 = np.quantile(values, [0.1, 0.5, 0.9]).tolist()
        result[str(k)] = {
            "ms_p10": p10,
            "ms_mediana": median,
            "ms_p90": p90,
            "tokens_por_s": round(tokens * 1000 / median),
            "ms": values,
        }
    return result


@torch.inference_mode()
def benchmark(src, rows):
    """Latencia de un lote completo, incluidos los logits. Los datos ya residen en la GPU."""
    check_source(src)
    if rows.shape != (16, 1000) or not np.issubdtype(rows.dtype, np.integer):
        raise ValueError("Se esperan 16 secuencias de 1.000 identificadores enteros")
    if not torch.cuda.is_available() or _fla_chunk_gated_delta_product is None:
        raise RuntimeError("La medición de referencia requiere CUDA y fla-core")
    cfg = DoryNeonConfig.from_pretrained(src, local_files_only=True)
    net = DoryNeonForCausalLM(cfg)
    weights = src / "model.safetensors"
    net.load_state_dict(load_file(weights), strict=True)
    net.eval().to(device="cuda", dtype=torch.bfloat16)
    x = torch.as_tensor(rows.astype(np.int64), device="cuda")
    times = {k: [] for k in range(1, 5)}
    for k in times:
        for _ in range(5):
            logits = net(x, num_loops=k).logits
        if not torch.isfinite(logits).all():
            raise ValueError(f"Salida inválida para k={k}")
        del logits
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(32):
        for j in range(4):
            # Variar el orden de forma equilibrada en bloques de cuatro rondas.
            k = 1 + (i + j) % 4
            start.record()
            net(x, num_loops=k)
            end.record()
            end.synchronize()
            times[k].append(start.elapsed_time(end))
    return {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "precision": "bfloat16",
        "sha256_pesos": digest(weights),
        "sha256_entrada_uint16": hashlib.sha256(rows.astype("<u2").tobytes()).hexdigest(),
        "filas": len(rows),
        "contexto": rows.shape[1],
        "calentamiento_por_k": 5,
        "mediciones_por_k": 32,
        "resultados": summarize(times, rows.size),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--modo", choices=["tiempos", "fp32"], required=True)
    parser.add_argument("--lote", type=int, default=16)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if args.modo == "fp32":
        evaluate_fp32(args.checkpoint, args.out, args.lote, args.device)
    else:
        result = benchmark(args.checkpoint, load_rows()[:16, :-1])
        args.out.mkdir(exist_ok=True, parents=True)
        with (args.out / "tiempos.json").open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
