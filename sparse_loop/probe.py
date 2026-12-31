"""Diagnóstico de routing sobre 128 filas fijas del primer corte de entrenamiento."""
import json
import sys
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from train import rows, config, CauceLM, CUTS, write, digest

REVISION = "f63e9922773e6caf0fc639d488cbfb705ca35a47"
REPO = "alberto-jant/Sparse-Subloops-16"


def stats(p,q):
    # Suficientes para agregar la referencia de independencia sobre todo el muestreo.
    a,b = p.argmax(-1),q.argmax(-1)
    mid = (p+q)*.5
    def entr(x):
        return -(x*x.clamp_min(1e-30).log()).sum(-1)
    js = entr(mid)-.5*(entr(p)+entr(q))
    return torch.cat([torch.stack([(a==b).float().sum(),js.sum()]),
                      torch.nn.functional.one_hot(a,p.size(-1)).sum(0),
                      torch.nn.functional.one_hot(b,p.size(-1)).sum(0)])


def metrics(s):
    a,b=s[2:].chunk(2)
    n=a.sum().item()
    null=(a@b).item()/n**2
    return dict(overlap=s[0].item()/n, expected=null, excess=s[0].item()/n-null,
                js_nats=max(0.,s[1].item()/n), tokens=int(n))


@torch.inference_mode()
def measure(net,data,device):
    net.eval()
    net.capture=True
    totals=torch.zeros(4,34,dtype=torch.float64,device=device)
    for batch in data.split(4):
        net.distributions(batch.to(device,dtype=torch.long))
        for idx in range(2,6):
            totals[idx-2]+=stats(*net.paired[idx])
    return {k:metrics(s) for k,s in zip("ABCD",totals.cpu())}


@torch.no_grad()
def drift(net):
    out={}
    for k,l in zip("ABCD",net.layers[2:6]):
        s=l.sparse
        if hasattr(s,"extra"):
            a=torch.cat([p.flatten() for p in s.bank.parameters()])
            b=torch.cat([p.flatten() for p in s.extra.parameters()])
            out[k]=float((a-b).norm()/((a.norm()+b.norm())*.5).clamp_min(1e-12))
    return out

def probe(run,mode):
    assert mode in ("control","local")
    device="cuda" if torch.cuda.is_available() else "cpu"
    variant="sub" if mode=="control" else json.loads((run/"receta.json").read_text())["variante"]
    indices=torch.linspace(0,49999,128).round().long()
    data=rows().index_select(0,indices)[:,:1000].contiguous()
    output=run/("routing-"+mode+".json")
    result=json.loads(output.read_text()) if output.exists() else {}
    net=CauceLM(config(variant)).to(device)
    print("Diagnóstico",mode,device,"128.000 posiciones por bloque y corte. FP32.",flush=True)
    for ck in CUTS.values():
        if mode=="control":
            f=Path(hf_hub_download(REPO,ck+"/model.safetensors",revision=REVISION))
        else:
            folder=run/ck
            if not (folder/"complete.json").exists():
                continue
            f=folder/"model.safetensors"
            assert digest(f)==json.loads((folder/"complete.json").read_text())[f.name]
        h=digest(f)
        if result.get(ck,{}).get("sha256")!=h:
            net.load_state_dict(load_file(str(f),device="cpu"),strict=True)
            result[ck]=dict(sha256=h,drift=drift(net),blocks=measure(net,data,device),
                            lambdas=None if net.lambdas is None else net.lambdas.detach().tolist())
            write(output,result)
        print(ck, "Distancia relativa entre bancos",result[ck]["drift"],flush=True)
        for k,r in result[ck]["blocks"].items():
            print(f"{k}  coincidencia de índice {r['overlap']:.2%}  independencia {r['expected']:.2%}  "
                  f"exceso {100*r['excess']:+.2f} pp  JS {r['js_nats']:.5f} nats",flush=True)


if __name__=="__main__":
    probe(Path(sys.argv[1]),sys.argv[2])
