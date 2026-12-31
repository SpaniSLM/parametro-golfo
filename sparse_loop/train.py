# Adaptación de Cauce Léxico, EduardGilM, PR 48, ab20aa9bd5613e848d2ba54f68bcc8bc413c8627. Apache-2.0.
# Variante de subbucles, controles y entrenamiento reanudable. Ver README.md.
"""Entrenamiento secuencial de Cauce con reutilización de bloques."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast, AutoModelForCausalLM
from modeling_cauce import CauceConfig, CauceLM
from optim import Optim

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
DATA = "rubenfb23/parametro-golfo-train"
REV = "afaac338583a34e7437504a26f2bfb12f7424285"
B, T, STEPS = 25, 1000, 20000
CUTS = {STEPS*p//100: f"ck_{p:03}" for p in (10,25,50,75,100)}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for piece in iter(lambda: f.read(2**20), b""):
            h.update(piece)
    return h.hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def rows():
    p = hf_hub_download(DATA, "data/train-00000-of-00004.parquet", repo_type="dataset", revision=REV)
    if digest(p) != "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766":
        raise ValueError("Parquet incorrecto")
    col = pq.read_table(p, columns=["tokens"]).column(0).combine_chunks()
    return torch.from_numpy(col.flatten().to_numpy().reshape(500000, T+1).astype("int32"))


def config(variant):
    return CauceConfig(variant=variant, tie_word_embeddings=False, xsa=True, gated=True,
                       hidden_size=640, intermediate_size=2816, pairs=65536)


def budget(net, opt):
    c = net.config
    n = sum(p.numel() for p in net.parameters())
    blocks = [sum(p.numel() for p in layer.parameters()) for layer in net.layers]
    # En la segunda visita se sustituye el banco original por otro del mismo tamaño.
    outside = n - sum(blocks)
    for i, layer in enumerate(net.layers):
        if hasattr(layer.sparse,"extra"):
            blocks[i] -= sum(p.numel() for p in layer.sparse.extra.parameters())
    active = outside + sum(blocks[i] for i in c.execution_order)
    # La suma anterior contiene routers de segunda pasada y los 16 expertos por uso.
    active -= sum(p.numel() for p in net.second.parameters())
    active -= 8*(c.experts-1)*2*c.hidden_size*c.expert_dim
    tokens = B*T*STEPS
    lookup = net.tokens.weight.numel() + net.pairs.weight.numel()
    attn = (T+1)*c.hidden_size*len(c.execution_order) + T*c.pointer
    parts = dict(modelo=6*(active-lookup)*tokens, atencion=6*attn*tokens,
                 muon=opt.flops()*STEPS, ema=3*n*STEPS, indices=16*tokens, routing=8*tokens*(32*c.experts+6*c.hidden_size), normuon=8*sum(p.numel() for group in opt.groups.values() for p in group)*STEPS)
    if net.lambdas is not None:
        # Reserva para producto, resta, reducción del gradiente y AdamW.
        parts["condicion"] = 4*c.experts*6*tokens + 4*32*STEPS
    if max(6*active*tokens, sum(parts.values())) > 3*10**17 or tokens != 500_000_000:
        raise ValueError("Fuera de presupuesto")
    return dict(parametros=n, activos=active, tokens=tokens, flops_6nd=6*active*tokens,
                flops=sum(parts.values()), desglose=parts)


def export(net, ema, tok, dest):
    # La ruta es exclusiva de esta receta. Un corte interrumpido se reconstruye.
    if dest.exists():
        if (dest/"complete.json").exists():
            return
        raise RuntimeError(f"Carpeta incompleta {dest}")
    with tempfile.TemporaryDirectory() as d:
        local = Path(d)/dest.name
        net.save_pretrained(local, state_dict=ema, safe_serialization=True)
        tok.save_pretrained(local)
        shutil.copyfile(TOKENIZER, local/"tokenizer.json")
        # Verifica la clase y los pesos exportados antes de consolidar el corte.
        restored = AutoModelForCausalLM.from_pretrained(local, trust_remote_code=True)
        assert restored.config.execution_order == net.config.execution_order
        for key, val in restored.state_dict().items():
            if not torch.equal(val, ema[key].cpu()):
                raise ValueError(f"Fallo de exportación {key}")
        tmp = dest.with_name(dest.name+".partial")
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(local, tmp)
        checks = {p.name: digest(p) for p in local.iterdir() if p.is_file()}
        if any(digest(tmp/k) != v for k,v in checks.items()):
            raise IOError("Copia a Drive incompleta")
        write(tmp/"complete.json", checks)
        tmp.rename(dest)


def save_state(out, state):
    # Dos generaciones. El archivo temporal se genera en el disco local.
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/"state.pt"
        torch.save(state, path)
        tmp = out/"state.partial"
        shutil.copyfile(path, tmp)
        if path.stat().st_size != tmp.stat().st_size:
            raise IOError("Estado incompleto")
        tmp.replace(out/f"state-{state['step']:05}.pt")
    for old in sorted(out.glob("state-*.pt"))[:-2]:
        old.unlink()


def restore(out, cfg, net, ema, opt):
    for path in sorted(out.glob("state-*.pt"), reverse=True):
        try:
            s = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            print("No se pudo leer", path.name, exc)
            continue
        if s["cfg"] != cfg:
            raise ValueError("Receta diferente, usa otra carpeta")
        net.load_state_dict(s["model"])
        for k, v in ema.items():
            v.copy_(s["ema"][k])
        opt.adam.load_state_dict(s["adam"])
        for dst, src in zip(opt.buffers, s["muon"], strict=True):
            dst.copy_(src)
        for dst,src in zip(opt.rows,s["rows"],strict=True):
            dst.copy_(src)
        torch.set_rng_state(s["cpu_rng"])
        if s["gpu_rng"] is not None:
            torch.cuda.set_rng_state(s["gpu_rng"])
        return s["step"], s["elapsed"], s["history"]
    if list(out.glob("state-*.pt")) or list(out.glob("ck_???")):
        raise RuntimeError("Sin estado válido. Conserva los archivos e inspecciona el run.")
    return 0, 0., []


def train(out, variant, seed, micro, stop, compile_blocks, interval):
    if micro < 1 or B % micro or not 1 <= stop <= STEPS or interval <= 0:
        raise ValueError("Microlote, intervalo o paso final incorrecto")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Selecciona una GPU con BF16, por ejemplo L4 o A100")
    if digest(TOKENIZER) != "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55":
        raise ValueError("Tokenizador incorrecto")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>",
                                  clean_up_tokenization_spaces=False)
    torch.manual_seed(seed)
    net = CauceLM(config(variant)).cuda().train()
    ema = {k: v.clone() for k,v in net.state_dict().items()}
    opt = Optim(net, B)
    cfg = dict(variante=variant, orden=net.config.execution_order, semilla=seed, lote=B, micro=micro,
               contexto=T, pasos=STEPS, compilar=compile_blocks, dataset=DATA, revision=REV,
               gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
               repo=os.getenv("GOLFO_COMMIT","local"),
               codigo={f: digest(Path(__file__).with_name(f)) for f in ("train.py","modeling_cauce.py","optim.py")},
               **budget(net, opt))
    out.mkdir(exist_ok=True, parents=True)
    recipe = out/"receta.json"
    if recipe.exists() and json.loads(recipe.read_text()) != cfg:
        raise ValueError("Cambió la receta o la GPU. Elige otra carpeta o recupera el entorno anterior.")
    if (out/"resumen.json").exists():
        print("Ya finalizado", out)
        return
    write(recipe, cfg)
    start, elapsed, history = restore(out, cfg, net, ema, opt)
    for cut, name in CUTS.items():
        dest = out/name
        if cut <= start and not (dest/"complete.json").exists():
            raise ValueError(f"Falta {name}, revisa Drive")
        if cut > start and dest.exists():
            # Si se interrumpió entre exportar y guardar estado, preservar el anterior.
            dest.rename(out/f"orphan-{name}-{time.time_ns()}")
    log = out/"log.jsonl"
    # El log puede ir por delante del último checkpoint tras una desconexión.
    tmp = out/"log.partial"
    tmp.write_text("".join(json.dumps(r)+"\n" for r in history))
    tmp.replace(log)
    print(json.dumps(cfg), "inicio", start, flush=True)
    if start >= stop:
        return
    data = rows()
    if compile_blocks:
        for layer in net.layers:
            layer.compile(dynamic=False)
    params = list(net.state_dict().values())
    prev_i, prev_time = start, elapsed
    t0 = time.monotonic() - elapsed
    with log.open("a", buffering=1) as stream:
        for i in range(start, stop):
            step = i+1
            net.zero_grad(set_to_none=True)
            loss = torch.zeros((), device="cuda")
            loads = torch.zeros(8,16,device="cuda")
            aux = torch.zeros((),device="cuda")
            for chunk in data[i*B:step*B].split(micro):
                batch = chunk.to("cuda", dtype=torch.long, non_blocking=True)
                with torch.autocast("cuda", torch.bfloat16):
                    part = net.objective(batch[:, :-1], batch[:, 1:]) * (micro/B)
                part.backward()
                loss += part.detach()
                loads += net.loads*(micro/B)
                aux += net.balance.detach()*(micro/B)
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            lr = opt.step(i, STEPS)
            torch._foreach_lerp_(list(ema.values()), params, max(1/step, .005))
            save = step == 200 or step in CUTS or step == stop or step % interval == 0
            if step <= 3 or step % 25 == 0 or save:
                torch.cuda.synchronize()
                elapsed = time.monotonic()-t0
                rate = (step-prev_i)*B*T/(elapsed-prev_time)
                prev_i, prev_time = step, elapsed
                rec = dict(lambdas=net.lambdas.detach().tolist() if net.lambdas is not None else None, paso=step, tokens=step*B*T, perdida=(loss-.01*aux).item(), balance=aux.item(), pico=loads.max().item(), cargas=loads.tolist(), grad=grad.item(), lr=lr,
                           segundos=elapsed, tok_s=round(rate), eta_h=round((STEPS-step)*B*T/rate/3600,3),
                           vram_gb=torch.cuda.max_memory_allocated()/1e9)
                history.append(rec)
                print(json.dumps(rec, allow_nan=False), file=stream)
                if net.lambdas is not None:
                    print("λ A/B/C/D", [round(v,5) for v in rec["lambdas"]], flush=True)
                print(f"{step:5}/{STEPS} | {step*B*T/1e6:6.2f} M | loss {rec['perdida']:.4f} | peak {rec['pico']:.1%} | "
                      f"grad {grad.item():.3f} | lr {lr:.5f} | {rate:,.0f} tok/s | "
                      f"{rec['vram_gb']:.1f} GB | ETA {rec['eta_h']:.2f} h", flush=True)
            if step in CUTS:
                export(net, ema, tok, out/CUTS[step])
                print("EMA", CUTS[step], flush=True)
            if save and step < STEPS:
                save_state(out, dict(cfg=cfg, step=step, elapsed=elapsed, model=net.state_dict(),
                           ema=ema, adam=opt.adam.state_dict(), muon=opt.buffers, rows=opt.rows, history=history,
                           cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()))
                print("Guardado", step, flush=True)
    if stop == STEPS:
        summary = dict(**cfg, segundos=elapsed, horas_gpu=elapsed/3600, tokens_por_s=round(cfg["tokens"]/elapsed),
                       vram_max_gb=max(r["vram_gb"] for r in history))
        write(out/"resumen.json", summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", choices=CauceConfig.routes, default="deep")
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--micro", type=int, default=5)
    ap.add_argument("--hasta", type=int, default=STEPS)
    ap.add_argument("--cada", type=int, default=1000)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--compilar", action="store_true")
    args = ap.parse_args()
    train(args.salida, args.variante, args.semilla, args.micro, args.hasta, args.compilar, args.cada)
