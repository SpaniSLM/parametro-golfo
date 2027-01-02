"""Copy only verified outputs, omitting private state and temporary module caches."""

import hashlib
import json
import shutil
from pathlib import Path

root = Path("resultados/kan_v2")
dest = Path("../parametro-golfo/resultados/kan_v2")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    job = (root / "job-id").read_text().strip()
    assert (root / "job-status.txt").read_text().strip() == f"{job} COMPLETED"
    manifest = json.loads((root / f"manifest-{job}.json").read_text())
    assert manifest["done"] and manifest["stage"] == "completed"
    for rel, (_, sha) in manifest["files"].items():
        assert digest(root / rel) == sha, rel
    for name in [
        "verification.log",
        "scores.json",
        "interventions.json",
        "comparison.csv",
    ]:
        assert (root / name).stat().st_size > 0
    hashes = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
            continue
        if not path.is_file() or rel.as_posix() == "SHA256SUMS":
            continue
        assert not path.is_symlink()
        hashes[rel] = digest(path)
    checksum = Path("SHA256SUMS")
    (root / checksum).write_text(
        "".join(f"{sha}  {rel}\n" for rel, sha in hashes.items())
    )
    hashes[checksum] = digest(root / checksum)
    for rel, sha in hashes.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(root / rel, target)
        assert digest(target) == sha, rel
    print(len(hashes), "files verified in", dest.resolve())


if __name__ == "__main__":
    main()
