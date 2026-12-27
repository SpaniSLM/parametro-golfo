"""Carga local del conjunto held-out de BPB (sin conexion a internet)."""
from pathlib import Path

import datasets

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"


def load_bpb(**kwargs):
    kwargs.pop("config_source", None)
    lang = kwargs.pop("lang")
    path = DATA / f"bpb_{lang}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"No encuentro {path}. Los ficheros del held-out congelado van en evals/bpb_heldout/data/."
        )
    ds = datasets.load_dataset("json", data_files={"test": str(path)})
    return ds
