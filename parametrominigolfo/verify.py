"""Verifica pesos, cómputo y muestras de una ejecución local de DoryNeon."""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from evals.bpb_heldout.tools.evaluar_ejecucion import (
    cargar_firma_tokenizador,
    leer_resultado_corte,
    parsear_model_args_extra,
    validar_checkpoint,
)

from .budget import BATCH, BUDGET, muon_cost, plan
from .compare import CUTS, MANIFEST, PESOS, read, samples, score
from .modeling_doryneon import DoryNeonConfig, DoryNeonForCausalLM
from .train import (
    DATASET,
    MODEL_FILES,
    REVISION,
    ROOT,
    SHA256,
    SOURCES,
    TOKENIZER,
    digest,
)


def require(condition, label):
    if not condition:
        raise ValueError(f"No se pudo validar {label}")


def verify_config(config, k, mixed):
    # La ventana de atención y el número de rutas cambian el cómputo sin cambiar los tensores.
    expected = DoryNeonConfig(n_recurrent_loops=k, use_loop_conditioning=mixed).to_diff_dict()
    expected.update(
        architectures=["DoryNeonForCausalLM"],
        dtype="float32",
        auto_map={
            "AutoConfig": "modeling_doryneon.DoryNeonConfig",
            "AutoModelForCausalLM": "modeling_doryneon.DoryNeonForCausalLM",
        },
    )
    require(set(config) == set(expected), "los campos de la configuración")
    for key in expected:
        if key != "transformers_version":
            require(config[key] == expected[key], f"la configuración de {key}")


def verify_weights(directory, shapes, k, mixed):
    validar_checkpoint(directory, cargar_firma_tokenizador(TOKENIZER))
    verify_config(read(directory / "config.json"), k, mixed)
    for src in MODEL_FILES:
        require(digest(directory / Path(src).name) == digest(ROOT / src), f"el código de {src}")
    path = directory / "model.safetensors"
    with safe_open(path, framework="pt", device="cpu") as f:
        require(set(f.keys()) == set(shapes), "los nombres de tensores")
        for key in shapes:
            tensor = f.get_tensor(key)
            require(
                tensor.dtype == torch.float32
                and tensor.shape == shapes[key]
                and torch.isfinite(tensor).all(),
                key,
            )
    return digest(path)


def verify_evaluation(evaluation, name, dtype="bfloat16"):
    # La ruta y las fechas del checkpoint cambian al descargarlo de la GPU.
    # Contrastar la ruta original con la que quedó registrada en lm-eval.
    meta = read(evaluation / f".meta_{name}.json")
    original = Path(meta["pretrained"])
    require(meta["corte"] == original.name == name and meta["log_samples"], "el corte de evaluación")
    expected = parsear_model_args_extra(f"dtype={dtype},trust_remote_code=True")
    require(meta["model_args_extra"] == expected, "la configuración de evaluación")
    record = leer_resultado_corte(
        evaluation / name,
        read(MANIFEST),
        ruta_modelo_esperada=original,
        meta_esperada=meta,
        exigir_muestras=True,
    )
    require(record is not None, "la evaluación completa")
    result = score(record[0])
    for lang in PESOS:
        samples(evaluation / name, lang, result[lang])
    return result


def verify(run, evaluation, cut=None):
    info = read(run / ("plan.json" if cut else "resumen.json"))
    require(
        info["dataset"] == DATASET and info["revision"] == REVISION and info["sha256_parquet"] == SHA256,
        "el corpus",
    )
    require(info["sha256_codigo"] == {p: digest(ROOT / p) for p in SOURCES}, "las fuentes de entrenamiento")
    require(not info["parcial"], "una ejecución completa")
    cfg = DoryNeonConfig()
    with torch.device("meta"):
        net = DoryNeonForCausalLM(cfg)
    shapes = {k: v.shape for k, v in net.state_dict().items()}
    require(net.num_parameters() == info["parametros"], "el número de parámetros")
    require(
        info["presupuesto"] == BUDGET
        and info["lote"] == BATCH
        and info["contexto"] == cfg.max_position_embeddings,
        "el presupuesto, el lote y la longitud de contexto",
    )
    steps = plan(
        cfg, muon_cost(net), info["semilla"], info["microbatch"], info["microbatch_loop"], info["switch"]
    )
    tokens = BATCH * cfg.max_position_embeddings
    require(len(steps) == info["pasos"] and info["tokens"] == len(steps) * tokens, "los tokens")
    require(
        steps[-1].flops == info["flops"] <= BUDGET and steps[-1].flops_6nd == info["flops_6nd"], "los FLOPs"
    )
    require(
        info["parametros_activos_media"] == steps[-1].flops_6nd / (6 * info["tokens"]),
        "la media de parámetros efectivos",
    )
    logs = [json.loads(s) for s in (run / "log.jsonl").read_text().splitlines()]
    previous = 0
    for row in logs:
        i = row["paso"]
        require(
            previous < i <= len(steps)
            and row["tokens"] == i * tokens
            and row["mixed"] == steps[i - 1].mixed
            and all(math.isfinite(row[key]) for key in ("ce", "balance", "grad", "lr_factor")),
            f"el paso {i}",
        )
        require(
            row["flops"] == steps[i - 1].flops and row["flops_6nd"] == steps[i - 1].flops_6nd,
            f"el cómputo del paso {i}",
        )
        previous = i
    require(cut is not None or previous == len(steps), "el último paso")
    report = {}
    for name in [cut] if cut else CUTS:
        meta = info["cortes"][name]
        i = meta["paso"]
        step = steps[i - 1]
        k = cfg.n_recurrent_loops if step.mixed else 1
        require(
            i in {row["paso"] for row in logs}
            and name == f"ck_{step.checkpoint:03d}"
            and meta["k"] == k
            and meta["flops"] == step.flops
            and meta["flops_6nd"] == step.flops_6nd
            and meta["tokens"] == i * tokens,
            f"el corte {name}",
        )
        sha = verify_weights(run / name, shapes, k, step.mixed)
        result = verify_evaluation(evaluation, name)
        report[name] = {**meta, "sha256_pesos": sha, "bpb": result}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--corte", choices=CUTS)
    args = parser.parse_args()
    print(json.dumps(verify(args.run, args.evaluation, args.corte), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
