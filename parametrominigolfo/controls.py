"""Reevaluar DoryNeon a una vuelta y Dory 2.0 a cuatro con el mismo evaluador."""

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .compare import read
from .train import MODEL_FILES, ROOT, TOKENIZER, digest, evaluate

DORY_ZIP = "2ea468b7c2544584f63a3045d97692e38bde1237b7241946c79bd27ac6755534"
TOK_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def prepare(src, archive, dest):
    """Usar los datos de la release, pero nunca ejecutar código descargado del ZIP."""
    if digest(archive) != DORY_ZIP:
        raise ValueError("Se necesita ck_100.zip de la release dory2-minigolfo-s101")
    config = read(src / "config.json")
    if (
        config.get("model_type") != "doryneon"
        or config["n_recurrent_loops"] != 4
        or not config["use_loop_conditioning"]
        or digest(src / "tokenizer.json") != digest(TOKENIZER)
    ):
        raise ValueError(
            "Se requiere el último corte de DoryNeon con cuatro vueltas y el tokenizador oficial"
        )
    config["n_recurrent_loops"] = 1
    k1 = dest / "una-vuelta" / "ck_100"
    dory = dest / "dory2" / "ck_100"
    for folder in (k1, dory):
        folder.mkdir(parents=True)
        for name in TOK_FILES:
            shutil.copyfile(src / name, folder / name)
        for file in MODEL_FILES:
            if folder == k1 or file.startswith("dory2/"):
                shutil.copyfile(ROOT / file, folder / Path(file).name)
    (k1 / "config.json").write_text(json.dumps(config, indent=2))
    shutil.copyfile(src / "model.safetensors", k1 / "model.safetensors")
    with zipfile.ZipFile(archive) as z:
        for name in ("config.json", "model.safetensors"):
            with z.open(name) as a, (dory / name).open("wb") as b:
                shutil.copyfileobj(a, b)
    return k1.parent, dory.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Carpeta con los cortes de entrenamiento")
    parser.add_argument("archive", type=Path, help="ck_100.zip publicado por la PR 54")
    parser.add_argument("output", type=Path, help="Destino de eval_k1 y eval_dory")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for name in ("eval_k1", "eval_dory"):
        if (args.output / name).exists():
            raise FileExistsError(
                f"Elige una carpeta nueva para los controles. Ya existe {args.output / name}"
            )
    with TemporaryDirectory(dir=args.output) as tmp:
        k1, dory = prepare(args.run / "ck_100", args.archive, Path(tmp))
        evaluate(k1, "ck_100", args.output / "eval_k1")
        evaluate(dory, "ck_100", args.output / "eval_dory")


if __name__ == "__main__":
    main()
