"""Upload ck_100 + stream-copy ck_010..ck_075 from #364 to Hugging Face directly from Colab.

Keeps Colab disk usage low by downloading and uploading ck_010..ck_075 one cut at a time,
and prints the exact final immutable 40-char commit SHA.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

PAOLA_REPO = "Pablosc528/minigolfo-paola-conjunta"
PAOLA_REV = "2dbe8fe389a50f97dfce761d52dae6567e0e2ddf"
EARLY_CUTS = ("ck_010", "ck_025", "ck_050", "ck_075")
EARLY_FILES = (
    "config.json",
    "configuration_golfo_ultra.py",
    "modeling_golfo_ultra.py",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "model.safetensors",
)
HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pkg", type=Path, required=True, help="Root directory containing ck_100/")
    ap.add_argument("--repo", type=str, default="xoelrdgz/minigolfo-philby")
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()

    api = HfApi()
    api.create_repo(repo_id=args.repo, repo_type="model", private=False, exist_ok=True)

    # 1. Upload NOTICE.md + ck_100/
    print(f"[1/2] Uploading ck_100/ and NOTICE.md to {args.repo} ...", flush=True)
    notice = HERE / "NOTICE.md"
    if notice.is_file():
        api.upload_file(
            path_or_fileobj=str(notice),
            path_in_repo="NOTICE.md",
            repo_id=args.repo,
            repo_type="model",
            commit_message="Add NOTICE.md attribution",
        )
    api.upload_folder(
        folder_path=str(args.pkg / "ck_100"),
        path_in_repo="ck_100",
        repo_id=args.repo,
        repo_type="model",
        commit_message="Upload offline deduplicated sharded ck_100 (Paola-Conjunta + Afinidad Lexica)",
    )

    # 2. Stream-copy ck_010..ck_075 byte-for-byte from #364 (one cut at a time to protect disk)
    print(f"[2/2] Stream-copying {EARLY_CUTS} byte-for-byte from {PAOLA_REPO}@{PAOLA_REV[:12]} ...", flush=True)
    for cut in EARLY_CUTS:
        cut_tmp = args.work / f"copy_{cut}"
        if cut_tmp.exists():
            shutil.rmtree(cut_tmp)
        cut_tmp.mkdir(parents=True)
        for fname in EARLY_FILES:
            hf_hub_download(
                PAOLA_REPO,
                f"{cut}/{fname}",
                revision=PAOLA_REV,
                local_dir=str(cut_tmp),
            )
        api.upload_folder(
            folder_path=str(cut_tmp / cut),
            path_in_repo=cut,
            repo_id=args.repo,
            repo_type="model",
            commit_message=f"Copy immutable {cut} from #364 ({PAOLA_REPO}@{PAOLA_REV[:12]})",
        )
        shutil.rmtree(cut_tmp, ignore_errors=True)
        print(f"      Uploaded & cleaned {cut}", flush=True)

    info = api.model_info(args.repo, revision="main")
    rev = info.sha
    out = {"repo": args.repo, "revision": rev}
    (args.work / "hf_upload_info.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nUPLOAD COMPLETE! repo={args.repo} revision={rev}", flush=True)


if __name__ == "__main__":
    main()
