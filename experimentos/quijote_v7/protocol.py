"""Fixed Minigolfo inputs. BATCH is the baseline reference, not the V7 training batch."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD = "data/train-00000-of-00004.parquet"
SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
IDS_SHA = "cad2cfd4540c490ec3bc729b6ffc3702910699b935aad0b147d9c7de1e6eaa47"
FIRST_BATCH_SHA = "af6293b558ca45fa50d3d755c516534c879a0a54afbce5a3e759e9f6b1b42b5c"
LANGS = ("es", "ca", "gl", "eu")
CTX, VOCAB, BATCH = 1000, 16384, 128
REFERENCE = 6 * 97_638_912 * BATCH * CTX * 3906


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)
