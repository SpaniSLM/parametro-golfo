#!/bin/bash
# paola-ns5-afinidad (notas/prerregistro_ns5_afinidad.md). Corre en la instancia de paola-ns5 después de FIN.
# Aplica la lectura Afinidad léxica de la #371 (FranciscoAndreo, commit 95fb2951, Apache-2.0) al publico/ck_100 de paola-ns5.
# Idempotente; marcas en /root/job.log.
set -u
exec >> /root/job.log 2>&1
R=/root; V=$R/venv; G=$R/pg; W=$R/w; A=$R/afin; SRC=$A/src; PAQ=$W/afin/ck_100
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 HF_HOME=/root/hf HF_HUB_DISABLE_TELEMETRY=1 TRITON_DEFAULT_FP_FUSION=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
. $V/bin/activate
cd $G
echo "AFIN_INICIO $(date -u +%FT%TZ)"
while [ ! -f $R/TERMINADO ]; do sleep 60; done
BASE_SHA=ad9a287fdbdb5d414207c46d7d5c4e07e7ea8b149e25487468c19b76f23b1772
OUR=$(sha256sum $W/publico/ck_100/modeling_golfo_ultra.py | cut -d' ' -f1)
[ "$OUR" = "$BASE_SHA" ] || { echo "AFIN_FALLO modeling distinto: $OUR"; exit 1; }

# 1) soporte.safetensors: el publicado por la #372 (revisión fijada, sin token), verificado contra indices.json
if [ ! -f $A/soporte.safetensors ]; then
  python - "$A" <<'EOF' || { echo "AFIN_FALLO soporte"; exit 1; }
import shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download
a = Path(sys.argv[1])
rev = "75c0f1c257e6528c938640a040d7d6403aca8dc2"
for f in ("ck_100/soporte.safetensors", "ck_100/modeling_golfo_ultra.py"):
    p = hf_hub_download("FranJAndreo/ultragolfo-v9-afinidad-lexica", f, revision=rev, token=False)
    shutil.copyfile(p, a / ("publicado_" + f.split("/")[1]))
sys.path.insert(0, str(a / "src"))
from construir import check_index
check_index(a / "publicado_soporte.safetensors")
(a / "publicado_soporte.safetensors").rename(a / "soporte.safetensors")
print("SOPORTE_OK", flush=True)
EOF
fi
echo "AFIN_SOPORTE_OK $(date -u +%FT%TZ)"

# 2) paquete: publico/ck_100 + modify() + configure() + soporte; el modeling debe coincidir con el publicado
if [ ! -f $PAQ/.listo ]; then
  rm -rf $PAQ; mkdir -p $PAQ
  python - "$W/publico/ck_100" "$PAQ" "$A" <<'EOF' || { echo "AFIN_FALLO paquete"; exit 1; }
import hashlib, os, shutil, sys
from pathlib import Path
src, dst, a = map(Path, sys.argv[1:4])
sys.path.insert(0, str(a / "src"))
from construir import modify, configure, MODEL
for f in sorted(src.iterdir()):
    if not f.is_file() or f.name.startswith("."):
        continue
    if f.name == MODEL:
        data = modify(f.read_text(encoding="utf-8"))
        pub = (a / "publicado_modeling_golfo_ultra.py").read_bytes()
        assert data == pub, ("modeling distinto del publicado por la #372", len(data), len(pub))
        (dst / MODEL).write_bytes(data)
    elif f.name == "config.json":
        (dst / f.name).write_bytes(configure(f.read_bytes()))
    elif f.suffix == ".safetensors":
        os.link(f, dst / f.name)
    else:
        shutil.copyfile(f, dst / f.name)
os.link(a / "soporte.safetensors", dst / "soporte.safetensors")
for doc in ("NOTICE.md", "LICENSE.nanochat"):
    shutil.copyfile(a / "src" / doc, dst / ("AFINIDAD_" + doc))
print("PAQUETE", sorted(p.name for p in dst.iterdir()), flush=True)
EOF
  touch $PAQ/.listo
fi
echo "AFIN_PAQUETE_OK $(date -u +%FT%TZ)"

# 3) causalidad (comprobar.py de la #371)
if [ ! -f $A/causalidad.json ]; then
  ( cd $A/src && python comprobar.py --model $PAQ --device cuda --report $A/causalidad.json ) > $A/causalidad.log 2>&1 \
    || { echo "AFIN_FALLO causalidad $(tail -5 $A/causalidad.log | tr '\n' ' ' | cut -c1-500)"; exit 1; }
fi
echo "AFIN_CAUSALIDAD_OK $(date -u +%FT%TZ) $(tr -d '\n' < $A/causalidad.json | cut -c1-200)"

# 4) cordura: 64 filas de entreno, pérdida de afin no peor que la del publico/ck_100 en más de 0,05 nats (solo control)
if [ ! -f $A/cordura.json ]; then
  python - "$W/publico/ck_100" "$PAQ" "$G/datos/hf/data/train-00000-of-00004.parquet" "$A/cordura.json" <<'EOF' > $A/cordura.log 2>&1 \
    || { echo "AFIN_FALLO cordura $(tail -5 $A/cordura.log | tr '\n' ' ' | cut -c1-500)"; exit 1; }
import json, sys
import pyarrow.parquet as pq, torch
from transformers import AutoModelForCausalLM
base, paq, shard, out = sys.argv[1:5]
t = pq.read_table(shard, columns=["tokens"]).slice(499000, 64)
x = torch.tensor(t.column("tokens").to_pylist(), dtype=torch.long)[:, :1000].cuda()
res = {}
for nom, p in (("base", base), ("afin", paq)):
    m = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=torch.float32).cuda().eval()
    tot = 0.0
    with torch.no_grad():
        for i in range(0, 64, 4):
            tot += float(m(input_ids=x[i:i+4], labels=x[i:i+4]).loss) * 4
    res[nom] = tot / 64
    del m; torch.cuda.empty_cache()
res["ok"] = res["afin"] <= res["base"] + 0.05
json.dump(res, open(out, "w"))
print(res)
assert res["ok"], res
EOF
fi
echo "AFIN_CORDURA_OK $(tr -d '\n' < $A/cordura.json)"

# 5) examen único de ck_100, lote 1 como la #372
nom=afin_ck_100; dst=$W/eval/$nom
if [ ! -f $W/eval/$nom.bpb ]; then
  rm -rf $dst; t0=$(date +%s)
  ( export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    lm_eval --model hf --model_args "pretrained=$PAQ,prefix_token_id=1,max_length=1000,trust_remote_code=True,dtype=float32" \
      --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
      --batch_size 1 --output_path $dst --seed 0,1234,1234,1234 ) > $W/eval/$nom.log 2>&1 \
    || { echo "AFIN_FALLO examen $(tail -5 $W/eval/$nom.log | tr '\n' ' ' | cut -c1-600)"; exit 1; }
  python evals/bpb_heldout/tools/bpb_ponderado.py $dst | tail -4 > $W/eval/$nom.bpb
  echo "AFIN_EXAMEN_OK $(( $(date +%s) - t0 )) s"
fi
( cd $PAQ && sha256sum $(ls -A | grep -v '^\.') ) > $A/sha256_afin.txt
echo "AFIN_FIN $(tr '\n' ' ' < $W/eval/$nom.bpb) $(date -u +%FT%TZ)"
touch $R/AFIN_TERMINADO
