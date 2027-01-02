#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


def make_loop_dir(ckpt_dir: Path, k: int, work_dir: Path) -> Path:
    dst = work_dir / f"{ckpt_dir.name}_k{k}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for item in ckpt_dir.iterdir():
        if item.name == "config.json":
            cfg = json.loads(item.read_text(encoding="utf-8"))
            cfg["n_recurrent_loops"] = k
            (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        else:
            try:
                os.symlink(item.resolve(), dst / item.name)
            except OSError:
                shutil.copy2(item.resolve(), dst / item.name)
    return dst


def eval_one(model_dir: Path, out_dir: Path, batch_size: str, dtype: str, limit: int | None) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_args = f"pretrained={model_dir.resolve()},prefix_token_id=1,trust_remote_code=True"
    if dtype != "float32":
        model_args += f",dtype={dtype}"
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", model_args,
        "--tasks", "spanislm_bpb_heldout",
        "--include_path", str(ROOT / "evals/bpb_heldout/tasks"),
        "--batch_size", batch_size,
        "--output_path", str(out_dir),
    ]
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    if limit is not None:
        return {"limit": limit}
    res = subprocess.run(
        [sys.executable, str(ROOT / "evals/bpb_heldout/tools/bpb_ponderado.py"), str(out_dir)],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    print(res.stdout, flush=True)
    scores = {}
    for line in res.stdout.strip().splitlines():
        key, _, val = line.partition(":")
        scores[key.strip()] = float(val.strip())
    return scores


def eval_copa(model_dir: Path, out_dir: Path, batch_size: str, dtype: str) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_args = f"pretrained={model_dir.resolve()},prefix_token_id=1,trust_remote_code=True"
    if dtype != "float32":
        model_args += f",dtype={dtype}"
    subprocess.run(
        [
            sys.executable, "-m", "lm_eval",
            "--model", "hf",
            "--model_args", model_args,
            "--tasks", "copa_es,copa_ca,xcopa_eu",
            "--batch_size", batch_size,
            "--output_path", str(out_dir),
        ],
        check=True,
        cwd=str(ROOT),
    )
    found = list(out_dir.rglob("results_*.json"))
    if not found:
        return {}
    data = json.loads(found[0].read_text(encoding="utf-8"))["results"]
    return {
        "copa_es": round(data["copa_es"]["acc,none"], 4),
        "copa_ca": round(data["copa_ca"]["acc,none"], 4),
        "xcopa_eu": round(data["xcopa_eu"]["acc,none"], 4),
    }


def collect_diagnostics(ckpt: Path, loops: list[int], out_path: Path) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m = AutoModelForCausalLM.from_pretrained(ckpt, trust_remote_code=True).cuda().eval()
    cfg = m.config
    if cfg.n_recurrent_layers == 0:
        diag = {"non_looped": True}
        out_path.write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
        return diag

    tok = AutoTokenizer.from_pretrained(ckpt)
    sample_file = ROOT / "evals/bpb_heldout/data/bpb_es.jsonl"
    texts = []
    if sample_file.exists():
        for line in sample_file.read_text(encoding="utf-8").splitlines()[:8]:
            texts.append(json.loads(line)["text"])
    if texts:
        ids = []
        for t in texts:
            enc = [1] + tok.encode(t, add_special_tokens=False)[:511]
            if len(enc) < 512:
                enc = enc + [1] * (512 - len(enc))
            ids.append(enc)
        x = torch.tensor(ids, dtype=torch.long, device="cuda")
    else:
        torch.manual_seed(0)
        x = torch.randint(0, cfg.vocab_size, (4, 256), device="cuda")

    stats = {
        "base_alpha_mean": round(F.softplus(m.model.state_update.base_alpha_raw).mean().item(), 4),
        "exit_prior": getattr(cfg, "loop_exit_prior", "first_only"),
        "loops": {},
    }
    kmax = cfg.loop_conditioning_max_loops
    use_cond = cfg.use_loop_conditioning
    prior_mode = getattr(cfg, "loop_exit_prior", "first_only")

    probs_by_k = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k in loops:
            hidden, states = m.model(x, num_loops=k, use_loop_conditioning=use_cond, return_loop_states=True)
            logits = m.lm_head(hidden).float()
            logp = F.log_softmax(logits, dim=-1)
            p = logp.exp()
            entropy = -(p * logp).sum(dim=-1).mean().item()
            probs_by_k[k] = (p, logp)

            step_stats = []
            for i in range(k):
                prev_s, cur_s = states[i].float(), states[i + 1].float()
                rel_delta = (cur_s - prev_s).norm(dim=-1).mean().item() / max(prev_s.norm(dim=-1).mean().item(), 1e-8)
                cos_sim = F.cosine_similarity(prev_s, cur_s, dim=-1).mean().item()
                entry = {
                    "loop": i + 1,
                    "rel_delta": round(rel_delta, 4),
                    "cos_sim": round(cos_sim, 4),
                }
                if use_cond:
                    c = m.model.loop_conditioner((i + 1) / k, min(k, kmax) / kmax)
                    prior = 1.0 if (prior_mode == "ones" or i == 0) else 0.0
                    ex = (prior + m.model.loop_seam.exit_gate(c)).float()
                    entry["exit_gate_mean"] = round(ex.mean().item(), 4)
                    entry["exit_gate_abs"] = round(ex.abs().mean().item(), 4)
                step_stats.append(entry)
            stats["loops"][f"k={k}"] = {
                "entropy": round(entropy, 4),
                "steps": step_stats,
            }

    k_ref = max(loops)
    p_ref, logp_ref = probs_by_k[k_ref]
    for k in loops:
        p_k, logp_k = probs_by_k[k]
        # KL(p_ref || p_k) = sum p_ref * (log p_ref - log p_k)
        kl = (p_ref * (logp_ref - logp_k)).sum(dim=-1).mean().item()
        stats["loops"][f"k={k}"]["kl_from_kmax"] = round(kl, 6)

    del m
    torch.cuda.empty_cache()
    out_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--loops", type=int, nargs="+")
    ap.add_argument("--out-root", type=Path)
    ap.add_argument("--batch-size", default="16")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--copa", action="store_true")
    ap.add_argument("--copa-loops", type=int, nargs="+", default=None)
    ap.add_argument("--diagnostics", action="store_true")
    args = ap.parse_args()

    ckpt = args.ckpt.resolve()
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    if cfg.get("n_recurrent_layers", 1) == 0:
        loops = [1]
    else:
        loops = args.loops if args.loops else [cfg["n_recurrent_loops"]]
    out_root = args.out_root.resolve() if args.out_root else (ckpt.parent / "evals")
    work_dir = out_root / "_loop_configs"
    work_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for k in loops:
        model_dir = make_loop_dir(ckpt, k, work_dir)
        suffix = f"_{args.dtype}" if args.dtype != "bfloat16" else ""
        out_dir = out_root / f"{ckpt.name}_k{k}{suffix}"
        print(f"=== Evaluating {ckpt.name} at k={k} ({args.dtype}) ===", flush=True)
        summary[f"k={k}"] = eval_one(model_dir, out_dir, args.batch_size, args.dtype, args.limit)

    if args.copa and args.limit is None:
        copa_loops = args.copa_loops if args.copa_loops else sorted({loops[0], loops[-1]})
        copa_summary = {}
        for k in copa_loops:
            model_dir = make_loop_dir(ckpt, k, work_dir)
            out_dir = out_root / f"{ckpt.name}_copa_k{k}"
            print(f"=== Evaluating COPA {ckpt.name} at k={k} ===", flush=True)
            copa_summary[f"k={k}"] = eval_copa(model_dir, out_dir, args.batch_size, args.dtype)
        summary["copa"] = copa_summary

    if args.diagnostics and args.limit is None:
        diag = collect_diagnostics(ckpt, loops, out_root / f"{ckpt.name}_diagnostics.json")
        print(json.dumps(diag, indent=2), flush=True)

    summary_name = f"{ckpt.name}_summary_{args.dtype}.json" if args.dtype != "bfloat16" else f"{ckpt.name}_summary.json"
    (out_root / summary_name).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
