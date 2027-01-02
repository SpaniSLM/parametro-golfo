# Las 2 filas de entreno de las comprobaciones de E5F: 242.080 y 242.081, las primeras del tramo [242.080, 245.536)
# con el que Marea F (#325) ajustó Foco, ya declarado como repetido por Marea. Cada pasada suma 1.000 tokens y 1 fila.
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

FILAS = (242080, 242081)


def filas():
    p = hf_hub_download("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet",
                        revision="afaac338583a34e7437504a26f2bfb12f7424285", repo_type="dataset", token=False)
    rg = pq.ParquetFile(p).read_row_group(24, columns=["tokens"])  # filas [240.000, 250.000)
    x = rg.column(0).combine_chunks().values.to_numpy().reshape(-1, 1001)
    return x[FILAS[0] - 240000:FILAS[1] - 240000 + 1, :1000].astype(np.int64)
