# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow", "huggingface_hub"]
# ///
"""Saca el texto de las tareas de IberoBench del golfo para cruzarlo con descontaminar.py.

Datasets y configs copiados de los YAML de lm-evaluation-harness (spanish_bench, catalan_bench,
galician_bench, basque_bench, belebele, xstorycloze, mgsm). Se leen todos los splits que haya en la
conversión a parquet de Hugging Face menos train, o los archivos que se indican cuando el repo no
tiene conversión. Cada ejemplo es un documento con todos sus campos de texto.

Uso: uv run extraer_bench.py LANG SALIDA.jsonl
"""
import json
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

# (tarea, repo@revisión de la conversión a parquet, config) o (tarea, repo@revisión, [archivos del repo]).
TAREAS = {
    "es": [("copa", "BSC-LT/COPA-es@759ece3c6180ac1a6d0b2eb7a4295c152f832e06", "default"), ("xstorycloze", "juletxara/xstory_cloze@c4c2d88a1ec8b37fe22166d2a610f272726724b6", ["spring2016.val.es.tsv.split_20_80_eval.tsv"]),
           ("openbookqa", "BSC-LT/openbookqa-es@19634070bb70ef228eab74dd2f34d8daaf371379", "default"), ("xnli", "facebook/xnli@698f8e6ef634f838d19dcf896958caa5d727dc79", "es"),
           ("paws", "google-research-datasets/paws-x@150b720e866ad86d97cc3c2e708fff8231120b2a", "es"), ("belebele", "facebook/belebele@e11e560975a6f5636448dbc0a0408d0e2c7ef0ac", "spa_Latn"),
           ("mgsm", "juletxara/mgsm@43108558a22f62db6444fb6b2f0aaf11f802191d", "es")],
    "ca": [("copa", "projecte-aina/COPA-ca@5a8dfaef7212ccf42c67a7ca94b4d552d371d507", "default"), ("xstorycloze", "projecte-aina/xstorycloze_ca@ae6901b9c1e5f85519a7f424de12416a312b6749", "ca"),
           ("openbookqa", "projecte-aina/openbookqa_ca@f3adee6b6a6e3581a9a1ad52302638136e2300cf", ["openbookqa_ca/test-00000-of-00001.parquet", "openbookqa_ca/validation-00000-of-00001.parquet"]),
           ("xnli", "projecte-aina/xnli-ca@f6f786fe3266860ee7a9c9abac86067b3f4a27a4", ["data/test-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet"]),
           ("paws", "projecte-aina/PAWS-ca@4b5077ecb12717dcddb3f3476b3215af9dadd6e0", ["data/test-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet"]),
           ("belebele", "facebook/belebele@e11e560975a6f5636448dbc0a0408d0e2c7ef0ac", "cat_Latn")],
    "gl": [("xstorycloze", "proxectonos/xstorycloze_gl@2105c4dcfc416865936582b122b84c58e143beb0", ["XStoryCloze_test_gl.tsv"]),
           ("openbookqa", "proxectonos/openbookqa_gl@80a2c313434a8bbdb9c0538b068ac4da321a0dd6", ["openbookQA_dev.jsonl", "openbookQA_test.jsonl"]),
           ("xnli", "proxectonos/xnli_gl@de2c2759dad54ed11ebfbcaee13edbd19d3af121", ["xnli.test.gl.tsv"]), ("paws", "proxectonos/PAWS-gl@9e9e8cc223458f88c2d65da6af39414779ebd8a7", ["paws_gl_test.tsv"]),
           ("belebele", "proxectonos/belebele_gl@c36782bed30548e6e16924a417b6778aeb476753", ["belebele_glg_Latn.jsonl"]), ("mgsm", "proxectonos/mgsm_gl@2c7db6945e2540a4f1a8c8a3291789bc29f3d97c", ["mgsm_gl_test.tsv"])],
    "eu": [("xcopa", "HiTZ/XCOPA-eu@053b5d4a71b99d29530fe3b32b35e48f60d418de", ["xcopa_test.jsonl", "xcopa_validation.jsonl"]),
           ("xstorycloze", "juletxara/xstory_cloze@c4c2d88a1ec8b37fe22166d2a610f272726724b6", ["spring2016.val.eu.tsv.split_20_80_eval.tsv"]),
           ("xnli", "HiTZ/xnli-eu@03ecd258226287441042eed753879e101ed68909", ["xnli.dev.eu.tsv", "xnli.test.eu.tsv"]), ("paws", "HiTZ/PAWS-eu@cc64e8360bc4cc8ca5918f076f61b17880f40b55", ["paws-x.eu.test.jsonl"]),
           ("belebele", "facebook/belebele@e11e560975a6f5636448dbc0a0408d0e2c7ef0ac", "eus_Latn"), ("mgsm", "HiTZ/MGSM-eu@9da245b1c96ccee5c881533f242b687805daf1de", ["mgsm_test.jsonl"])],
}


def leer(fs, ruta):
    if ruta.endswith(".parquet"):
        return pq.read_table(fs.open(ruta, "rb")).to_pylist()
    lineas = fs.open(ruta, "r", encoding="utf-8").read().splitlines()
    if ruta.endswith(".jsonl"):
        return [json.loads(l) for l in lineas if l.strip()]
    return [l.split("\t") for l in lineas if l.strip()]


def textos(valor):
    if isinstance(valor, str):
        return [valor]
    if isinstance(valor, list):
        return [t for v in valor for t in textos(v)]
    if isinstance(valor, dict):
        return [t for v in valor.values() for t in textos(v)]
    return []


def main():
    lang, salida = sys.argv[1], sys.argv[2]
    fs = HfFileSystem()
    with open(salida, "w", encoding="utf-8") as out:
        for tarea, repo, fuente in TAREAS[lang]:
            if isinstance(fuente, list):
                rutas = [f"datasets/{repo}/{a}" for a in fuente]
            else:
                rutas = [r for r in sorted(fs.glob(f"datasets/{repo}/{fuente}/*/*.parquet"))
                         if r.split("/")[-2] != "train"]
            if not rutas:
                raise SystemExit(f"{repo} ({fuente}): no hay archivos")
            for ruta in rutas:
                split = ruta.split("/")[-2] if not isinstance(fuente, list) else ruta.split("/")[-1]
                filas = leer(fs, ruta)
                for i, fila in enumerate(filas):
                    texto = "\n".join(textos(fila))
                    out.write(json.dumps({"title": f"{tarea}/{split}/{i}", "text": texto}, ensure_ascii=False) + "\n")
                print(f"{lang} {tarea} {split}: {len(filas)} ejemplos", file=sys.stderr)


if __name__ == "__main__":
    main()
