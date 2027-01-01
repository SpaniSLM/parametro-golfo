"""Evalúa los cortes completos y prepara un envío local, sin publicar."""
import argparse
import datetime
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"leaderboard"))
from comun import CORTES, PESOS, puntuar, comprobar


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def call(*args):
    subprocess.run([sys.executable,*map(str,args)], cwd=ROOT, check=True)


def evaluate(run):
    recipe = read(run/"receta.json")
    scores = {}
    for ck in CORTES:
        folder = run/ck
        if not (folder/"complete.json").exists():
            break
        checks = read(folder/"complete.json")
        for key in ["model.safetensors","config.json","modeling_cauce.py","tokenizer.json"]:
            if checks[key] != sha(folder/key):
                raise ValueError(f"{ck} dañado, revisa {key}")
        if sha(folder/"modeling_cauce.py") != sha(ROOT/"sparse_loop/modeling_cauce.py"):
            raise ValueError("Código del checkpoint diferente")
        cfg = read(folder/"config.json")
        if cfg["max_position_embeddings"] != 1000 or cfg["execution_order"] != recipe["orden"]:
            raise ValueError("Configuración incompatible")
        target = run/"eval"/ck
        target.mkdir(parents=True,exist_ok=True)
        res = target/f"results_{ck}.json"
        if not res.exists():
            with tempfile.TemporaryDirectory() as tmp:
                # Solo se ejecuta nuestra clase local, tras verificar la copia.
                model = Path(tmp)/ck
                model.mkdir()
                for name in checks:
                    if Path(name).name != name or (name.endswith(".py") and name!="modeling_cauce.py"):
                        raise ValueError(name)
                    shutil.copyfile(folder/name,model/name)
                result = Path(tmp)/"scores"
                call("-m","lm_eval","--model","hf","--model_args",
                     f"pretrained={model},trust_remote_code=True,prefix_token_id=1,max_length=1000",
                     "--tasks","spanislm_bpb_heldout","--include_path","evals/bpb_heldout/tasks",
                     "--batch_size","4","--output_path",result)
                [raw] = list(result.rglob("results_*.json"))
                puntuar(read(raw))
                shutil.copyfile(raw,target/"partial.tmp")
                (target/"partial.tmp").replace(res)
        points = puntuar(read(res))
        scores[ck] = dict(**points,ponderado=sum(points[k]*v for k,v in PESOS.items()))
        print(ck, scores[ck],flush=True)
        (run/"bpb.json").write_text(json.dumps(scores,indent=2))
    if not scores:
        print("Primer BPB disponible al llegar a 2.000 pasos.")


def prepare(run, code, hf, rev, authors):
    if not (run/"resumen.json").exists():
        raise ValueError("Falta terminar el entrenamiento")
    r = read(run/"resumen.json")
    if not re.fullmatch(r"https://github.com/[\w.-]+/[\w.-]+/commit/[0-9a-f]{40}",code):
        raise ValueError("Se necesita URL del commit del código con SHA completo")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+",hf) or not re.fullmatch("[0-9a-f]{40}",rev):
        raise ValueError("Se necesita repo HF y SHA completo de los pesos")
    name = f"routing16-{r['variante']}-s{r['semilla']}"
    year,w,_ = datetime.date.today().isocalendar()
    week = f"{year}-S{w:02d}"
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)/"leaderboard/envios"/week/name
        call("leaderboard/preparar_envio.py","--nombre",name,"--semana",week,"--run",run,
             "--eval",run/"eval","--salida",base)
        path = base/"envio.json"
        d = read(path)
        d.update(filas_repetidas=0,autores=[s.strip() for s in authors.split(",")],codigo=code,pesos=dict(repo=hf,revision=rev),
                 aporta=f"Sparse Subloops 16 (#162), variante {r['variante']} con 12 ejecuciones.",
                 cambios=[("Segunda pasada condicionada por las probabilidades anteriores con cuatro escalares" if r["variante"]=="conditioned" else "Control sin condicionamiento"),"RMSNorm, QK-Norm, RoPE, XSA, puertas, ReLU² y embeddings desacoplados",
                          "MoE top-1 en los cuatro bloques centrales, 16 expertos por bloque y FFN compartida",
                          "Memoria de pares y copia causal intradocumento",
                          "NorMuon + AdamW, EMA y lote 25",
                          f"Orden físico (índices desde cero) {r['orden']}"],
                 parametros=dict(totales=r["parametros"],activos=r["activos"]), flops=r["flops"],
                 como_se_cuentan_los_flops=(
                     "Convención Cauce #48. Activos cuenta cada uso de un bloque. 6D por parámetro "
                     "ejecutado (una rama experta por token y un router por uso) salvo tablas de entrada, más 6D[(T+1)dL+T*64], NorMuon sobre pesos únicos, "
                     f"EMA e índices. Desglose {r['desglose']}. Control 6ND desplegado {r['flops_6nd']}."),
                 hiperparametros=dict(orden=r["orden"],ancho=640,ffn=2816,cabezas=10,expertos=16,top_k=1,expert_dim=512,aux=.01,router=r["variante"],contexto=1000,
                     lote=25,micro=r["micro"],pasos=20000,precision="bf16",compilar=r["compilar"],
                     optimizador="NorMuon 0.010 WD .02 + AdamW betas=(.9,.96**.25)",
                     lr_adam="entrada .007, pares .006, otras matrices .0014, escalas .008",
                     schedule="warmup 30, descenso lineal 45% hasta 3%",ema="max(1/step,.005)"))
        path.write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
        call("leaderboard/generar.py","--comprobar",base)
        score = comprobar(base)["ponderado"]
        archive = shutil.make_archive(str(Path(tmp)/name),"zip",tmp,"leaderboard")
        output = run/f"envio-{week}-{name}.zip"
        shutil.copyfile(archive,output)
        print("Envío validado localmente",output,"BPB",score)
        print("Revisa autores y enlaces públicos. La validación no comprueba el contenido remoto.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--envio",action="store_true")
    for key in ("code","hf","rev","authors"):
        p.add_argument("--"+key,default="")
    a = p.parse_args()
    if a.envio:
        prepare(a.run.resolve(),a.code,a.hf,a.rev,a.authors)
    else:
        evaluate(a.run.resolve())
