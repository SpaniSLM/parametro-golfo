"""Assemble the original recipe from reviewed source and five public configs. No corpus required."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from verify_release import PINS, check_model, check_package, read, require, sha
from prepare_hub import HOOK, NROWS

HERE = Path(__file__).resolve().parent
REPO = "calvoseko/minigolfo-frases-compuerta-s101"
REV = "0e4ca9cbc8262019cdfe802761550058a1fb56ed"


def original_source(path, cut):
    # Undo only the portable loader changes, then check the exact scored SHA.
    code = path.read_bytes().decode().split("\n", 2)[2]
    marker = "\n\nimport hashlib\nimport json\nfrom pathlib import Path\nimport numpy as np\nDATA="
    require(code.count(marker) == 1 and code.count(HOOK) == 1, "Unexpected loader")
    code = code.split(marker)[0].replace(HOOK, "")
    n = NROWS[cut]
    for key, shape, dtype in (("position", (n * 997,), "int32"), ("offset", (33554433,), "int32"),
                              ("corpus", (n * 1001,), "int16"), ("invalid_bpe", (16384, 16384), "bool")):
        old = f'self.register_buffer("{key}", None, persistent=False)'
        original = f'self.register_buffer("{key}", torch.empty({shape}, dtype=torch.{dtype}))'
        require(code.count(old) == 1, f"Unexpected buffer {key}")
        code = code.replace(old, original)
    return code.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fresh local recipe directory")
    parser.add_argument("--hub", type=Path, help="Optional local copy with ck_NNN/config.json")
    args = parser.parse_args()
    src = HERE / "receta"
    dst = args.out
    dst.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(src / "checks.json", dst / "checks.json")
    manifest = read(src / "checks.json")
    for rel, expected in manifest.items():
        dest = dst / rel
        require(dest.resolve().is_relative_to(dst.resolve()), "Invalid output path")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if rel == "assets/tokenizer.json":
            path = HERE.parents[1] / "tokenizer/spanislm-16k-baseline/tokenizer.json"
        elif rel in {f"scores/{cut}.json" for cut in PINS}:
            # The leaderboard treats any bare ck_NNN.json as raw lm-eval data.
            path = src / "scores" / ("manifest-" + Path(rel).name)
        elif rel in {f"assets/{cut}/{f}" for cut in PINS for f in ("config.json", "modeling_w7ngj.py")}:
            subpath = rel.removeprefix("assets/")
            if args.hub:
                path = args.hub / subpath
            else:
                from huggingface_hub import hf_hub_download
                path = Path(hf_hub_download(REPO, subpath, revision=REV, token=False))
            if rel.endswith(".py"):
                code = original_source(path, subpath.split("/")[0])
                require(hashlib.sha256(code).hexdigest() == expected, f"Code mismatch for {rel}")
                dest.write_bytes(code)
                continue
        else:
            path = src / rel
        require(sha(path) == expected, f"Source mismatch for {rel}")
        shutil.copyfile(path, dest)
    check_package(dst)
    for cut in PINS:
        check_model(dst, cut)
    for cut, target in (("ck_025", "ck_050"), ("ck_050", "ck_100")):
        fit = read(HERE / f"historial-{cut}.json")
        ema = read(dst / "assets" / target / "config.json")["readout_weights"]
        hashed = hashlib.sha256(json.dumps(ema, sort_keys=True).encode()).hexdigest()
        require(fit["ema_sha256"] == hashed and len(fit["history"]) == 512, "Gate mismatch")
    print("Source, tokenizer, all five configs and both EMA digests verified.")


if __name__ == "__main__":
    main()
