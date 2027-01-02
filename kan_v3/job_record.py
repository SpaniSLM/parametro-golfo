"""Write public timing fields only, for a job launched from this output tree."""

import json
import sys
from pathlib import Path

import huggingface_hub as hf

root = Path("resultados/kan_v3")
if "pilot" in sys.argv:
    root = root / "pilot"
jid = (root / "job-id").read_text().strip()
assert (root / ".private" / jid).is_file()
job = hf.inspect_job(job_id=jid, namespace="EduardGM")
print(jid, job.status.stage)
assert job.status.stage == "COMPLETED"
report = {
    "id": jid,
    "started": str(job.started_at),
    "finished": str(job.finished_at),
    "status": job.status.stage,
    "wall_seconds": (job.finished_at - job.started_at).total_seconds(),
}
(root / "job.json").write_text(json.dumps(report, indent=2))
