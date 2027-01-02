"""Private, read-only transfers from a temporary HF Job to its owner."""

import hashlib
import hmac
import json
import os
import pathlib
import subprocess
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

base = pathlib.Path("resultados/kan_ablation").resolve()
base.mkdir(exist_ok=True, parents=True)
key = os.environ.pop("TRANSFER_KEY")
ready = threading.Event()
done = threading.Event()
confirmed = threading.Event()
status = {"stage": "setup"}
known = {}
snapshots = {}
block = 16 * 1024 * 1024


def manifest():
    files = {}
    for p in base.rglob("*"):
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(base):
            continue
        rel = p.relative_to(base)
        if any(
            s.startswith((".tmp", ".ck", ".anterior")) or s == "__pycache__"
            for s in rel.parts
        ):
            continue
        if p.suffix not in (
            ".md",
            ".py",
            ".json",
            ".jsonl",
            ".safetensors",
            ".txt",
            ".pt",
        ) or p.name.endswith(".tmp"):
            continue
        if rel.parts[0] not in ("relu2", "swiglu"):
            continue
        st = p.stat()
        ident = (rel.as_posix(), st.st_ino, st.st_size, st.st_mtime_ns)
        if ident not in known:
            with p.open("rb") as fd:
                sha = hashlib.file_digest(fd, "sha256").hexdigest()
            known[ident] = sha
        sha = known[ident]
        files[rel.as_posix()] = [st.st_size, sha]
        snapshots[sha] = (p, st.st_ino)
    return files


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, b, ctype="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "private, no-store")
        self.end_headers()
        self.wfile.write(b)

    def authorized(self):
        return hmac.compare_digest(self.headers.get("X-Transfer-Key", ""), key)

    def do_GET(self):
        if not self.authorized():
            self.send_error(403)
            return
        if self.path == "/index":
            ready.set()
            self.send(
                json.dumps(
                    dict(**status, done=done.is_set(), files=manifest(), block=block)
                ).encode()
            )
            return
        parts = self.path.strip("/").split("/")
        if (
            len(parts) == 3
            and parts[0] == "block"
            and parts[1] in snapshots
            and parts[2].isdecimal()
        ):
            p, inode = snapshots[parts[1]]
            if p.stat().st_ino != inode:
                self.send_error(409)
                return
            with p.open("rb") as f:
                f.seek(block * int(parts[2]))
                self.send(f.read(block), "application/octet-stream")
            return
        self.send_error(404)

    def do_POST(self):
        if self.authorized() and self.path == "/confirm" and done.is_set():
            self.send(b"{}")
            confirmed.set()
            return
        self.send_error(403)


def stage(name, *cmd, **kwargs):
    status["stage"] = name
    print("STAGE", name, flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def main():
    srv = ThreadingHTTPServer(("0.0.0.0", 8321), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        # Preparar los datos y las dependencias a la vez. Comprobar la conexión antes de entrenar.
        data = subprocess.Popen([sys.executable, "get_data.py"])
        stage(
            "dependencies",
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--root-user-action=ignore",
            "-q",
            "-r",
            "kan_ablation/requirements.txt",
        )
        if data.wait(timeout=180):
            raise RuntimeError("No se pudo obtener el corpus")
        if not ready.wait(75):
            raise RuntimeError("No se ha podido confirmar la transferencia privada")
        stage(
            "verify tokenizer",
            sys.executable,
            "tokenizer/spanislm-16k-baseline/verify.py",
        )
        stage(
            "verify exam",
            sys.executable,
            "evals/bpb_heldout/tools/verify_bpb_heldout.py",
        )
        for variant in ("relu2", "swiglu"):
            root = base / variant
            stage(
                variant + " train",
                sys.executable,
                "-u",
                "-m",
                "kan_ablation.train",
                variant,
            )
            for ck in sorted((root / "s101").glob("ck_*")):
                dest = root / "eval_bpb" / ck.name
                stage(
                    variant + " eval " + ck.name,
                    "lm_eval",
                    "--model",
                    "hf",
                    "--model_args",
                    f"pretrained={ck},prefix_token_id=1,trust_remote_code=True",
                    "--tasks",
                    "spanislm_bpb_heldout",
                    "--include_path",
                    "evals/bpb_heldout/tasks",
                    "--batch_size",
                    "auto",
                    "--output_path",
                    str(dest),
                )
                stage(
                    variant + " validate " + ck.name,
                    sys.executable,
                    "evals/bpb_heldout/tools/bpb_ponderado.py",
                    str(dest),
                )
        status["stage"] = "completed"
        print("READY FOR VALIDATION", flush=True)
    except BaseException:
        traceback.print_exc()
        status["stage"] = "error " + status["stage"]
        raise
    finally:
        done.set()
        if ready.is_set():
            print("waiting for local verification", flush=True)
            print(
                "CONFIRMED",
                confirmed.wait(360 if (base / "relu2/s101/ck_010").is_dir() else 35),
                flush=True,
            )
        srv.shutdown()


if __name__ == "__main__":
    main()
