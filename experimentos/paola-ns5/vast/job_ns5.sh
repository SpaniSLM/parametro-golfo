#!/bin/bash
# paola-ns5: reentreno de paola-conjunta (#363/#364, pablosanchezcontento-afk@6b81ed4, Apache-2.0) con UN cambio:
# los expertos con los 5 pasos de Polar Express en espacio de Gram (muon_gram_ns5, en FP64) en lugar de los 3 primeros.
# La misma semilla (101), los mismos datos en el mismo orden y el mismo flop_target: el plan recorta pasos para pagarlo.
# Después, la misma tubería que la #364: ajuste posterior --ng-joint, paquetes de los 5 cortes, receta final de ck_100
# (mezcla 0,05 con ck_075 y -ln 256 en <bos>/<eos>) y un examen oficial por paquete, prerregistrado.
# Idempotente: el onstart lo relanza si la instancia se reinicia; el entreno reanuda desde run1/resume.pt.
# No sube nada a ningún sitio: los paquetes se descargan desde el Mac.
set -uo pipefail
exec >> /root/job.log 2>&1
echo "INICIO $(date -u +%FT%TZ)"
export DEBIAN_FRONTEND=noninteractive PYTHONUTF8=1 PYTHONUNBUFFERED=1 HF_HOME=/root/hf HF_HUB_DISABLE_TELEMETRY=1
export TRITON_DEFAULT_FP_FUSION=1   # como la imagen de Modal de la #363
R=/root; V=$R/venv; G=$R/pg; EXP=$G/experimentos/paola-ns5; W=$R/w
SHARD=$G/datos/hf/data/train-00000-of-00004.parquet
mkdir -p $W $HF_HOME

# 0) Entorno: el de la #363 (torch 2.16.0+cu132, transformers 4.57.6, lm-eval 0.4.13) y el shard oficial.
if [ ! -f $R/ENTORNO_OK ]; then
  apt-get update -qq && apt-get install -y -qq python3.12-venv python3-dev git build-essential >/dev/null || { echo FALLO_APT; exit 1; }
  rm -rf $G; mkdir -p $G && tar -xzf $R/code.tgz -C $G || { echo FALLO_TGZ; exit 1; }
  python3 -m venv $V && . $V/bin/activate && pip install -q --upgrade pip
  pip install -q torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132 || { echo FALLO_TORCH; exit 1; }
  pip install -q transformers==4.57.6 'lm_eval[hf]==0.4.13' datasets==4.4.2 pyarrow==27.0.0 'safetensors>=0.4.5' \
    huggingface_hub==0.36.2 'accelerate>=1.2.0' numpy==2.3.5 || { echo FALLO_PIP; exit 1; }
  pip freeze > $R/pip_freeze.txt; nvidia-smi > $R/nvidia_smi.txt
  touch $R/ENTORNO_OK
fi
. $V/bin/activate
python -c "import torch;print('TORCH',torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))"
if [ ! -f $R/SHARD_OK ]; then
  python - "$SHARD" <<'EOF' || { echo FALLO_SHARD; exit 1; }
import hashlib, os, sys
from huggingface_hub import hf_hub_download
p = hf_hub_download("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet", repo_type="dataset",
                    revision="afaac338583a34e7437504a26f2bfb12f7424285", token=False)
h = hashlib.sha256()
with open(p, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
        h.update(chunk)
assert h.hexdigest() == "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766", h.hexdigest()
os.makedirs(os.path.dirname(sys.argv[1]), exist_ok=True)
if not os.path.exists(sys.argv[1]):
    os.symlink(os.path.realpath(p), sys.argv[1])
print("shard OK", flush=True)
EOF
  touch $R/SHARD_OK
fi
echo "ENTORNO_OK $(date -u +%FT%TZ)"
cd $G || { echo FALLO_G; exit 1; }
export PYTHONPATH=$EXP

# 1) Pruebas antes de gastar horas: las de la memoria conjunta (CPU), la propia del cambio (GPU) y el plan (dry_run).
if [ ! -f $W/PRUEBAS_OK ]; then
  ( cd $EXP && python -m unittest pg_trainer.test_ng_joint ) > $W/test_ng_joint.log 2>&1 \
    || { echo "FALLO_TEST_NG $(tail -5 $W/test_ng_joint.log | tr '\n' ' ')"; exit 1; }
  echo "TEST_NG_OK $(tail -3 $W/test_ng_joint.log | tr '\n' ' ')"
  python $R/prueba_gram_ns5.py $EXP $W/prueba_gram.json > $W/prueba_gram.log 2>&1 \
    || { echo "FALLO_PRUEBA_GRAM $(tail -8 $W/prueba_gram.log | tr '\n' ' ' | cut -c1-900)"; exit 1; }
  echo "$(grep PRUEBA_GRAM $W/prueba_gram.log)"
  python - "$EXP/config_paola_ns5.json" "$W" <<'EOF' > $W/plan.log 2>&1 || { echo "FALLO_PLAN $(tail -8 $W/plan.log | tr '\n' ' ' | cut -c1-900)"; exit 1; }
import json, sys
from pathlib import Path
from pg_trainer.train import checkpoint_steps, main, parse_config
c = json.load(open(sys.argv[1]))
w = Path(sys.argv[2])
c.update(out=str(w / "plan"), dry_run=True)
(w / "config_plan.json").write_text(json.dumps(c, indent=1))
plan = main(["--config", str(w / "config_plan.json")])
cuts = checkpoint_steps(parse_config(["--config", str(w / "config_plan.json")]), plan)
aud = plan.get("flops_audit") or {}
opt = aud.get("optimizer_per_step", {})
res = {"total_steps": plan["total_steps"], "rows_used": plan["rows_used"], "flop_target": plan["flop_target"],
       "flops_total_executed": plan["flops_total_executed"], "cortes": {str(k): v for k, v in sorted(cuts.items())},
       "expert_optimizer": aud.get("expert_optimizer"), "newton_schulz_por_paso": opt.get("newton_schulz"),
       "filas_repetidas": aud.get("filas_repetidas")}
(w / "plan.json").write_text(json.dumps(res, indent=1) + "\n")
print("PLAN", json.dumps(res), flush=True)
# 12.247 pasos en la #363 con ns3 (1,0007e12 FLOPs de Newton-Schulz por paso); ns5 cobra +3,48e11 por paso
assert res["expert_optimizer"] == "muon_gram_ns5", res
assert res["flops_total_executed"] <= 2.9713e17 and 12000 <= res["total_steps"] < 12247, res
assert 1.30e12 < res["newton_schulz_por_paso"] < 1.40e12, res
EOF
  echo "PLAN_OK $(cat $W/plan.json | tr -d '\n ' | cut -c1-600)"
  touch $W/PRUEBAS_OK
fi

# 2) Entreno (una H200; reanuda desde run1/resume.pt, que se guarda cada 1.000 pasos y en cada corte).
if [ ! -f $W/ENTRENO_OK ]; then
  python - "$EXP/config_paola_ns5.json" "$W/config_run.json" "$W/run1" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.update(out=sys.argv[3], save_every=1000)
json.dump(c, open(sys.argv[2], "w"), indent=1)
EOF
  echo "ENTRENO_INICIO $(date -u +%FT%TZ) $( [ -f $W/run1/resume.pt ] && echo reanuda || echo desde_cero)"
  python -m pg_trainer.train --config $W/config_run.json >> $W/train.log 2>&1 \
    || { echo "FALLO_ENTRENO $(date -u +%FT%TZ) $(tail -8 $W/train.log | tr '\n' ' ' | cut -c1-900)"; exit 1; }
  python -c "import json,sys; r=json.load(open(sys.argv[1])); assert not r['parcial']; print('ENTRENO_OK', r['segundos'], 's', r['tokens_por_s'], 'tok/s', r['vram_max_gb'], 'GB', r['flops_total_executed'])" \
    $W/run1/resumen.json && [ -f $W/run1/ck_100/model.safetensors ] || { echo FALLO_RESUMEN; exit 1; }
  touch $W/ENTRENO_OK
fi
echo "ENTRENO_OK $(date -u +%FT%TZ)"

# 3) Ajuste posterior de la #364 (ajuste.sh): --ng-joint, interpolación 0,2 con ck_075, rutas6; paquetes; receta final.
export CUBLAS_WORKSPACE_CONFIG=:4096:8
P=$EXP/pg_posthoc
if [ ! -f $W/post1/posthoc_audit.json ]; then
  rm -rf $W/post1
  echo "AJUSTE_INICIO $(date -u +%FT%TZ)"
  python $P/fit_posthoc_v9.py --device cuda --source $W/run1 --output $W/post1 --shard $SHARD \
    --cache $W/cache-posthoc --interp-ck075-weight 0.2 --rutas rutas6 --table-device auto --ng-joint > $W/ajuste.log 2>&1 \
    || { echo "FALLO_AJUSTE $(tail -8 $W/ajuste.log | tr '\n' ' ' | cut -c1-900)"; exit 1; }
fi
echo "AJUSTE_OK $(date -u +%FT%TZ) $(tr -d '\n ' < $W/post1/posthoc_audit.json | cut -c1-500)"
for C in ck_100 ck_075 ck_050 ck_025 ck_010; do
  [ -f $W/publico/$C/model.safetensors ] || { rm -rf $W/publico/$C; python $P/release.py $W/post1/$C $W/publico/$C >> $W/release.log 2>&1 \
    || { echo "FALLO_RELEASE $C $(tail -5 $W/release.log | tr '\n' ' ')"; exit 1; }; }
done
if [ ! -f $W/final/ck_100/config.json ]; then
  rm -rf $W/final/ck_100; mkdir -p $W/final
  python $EXP/montar_final.py $W/publico/ck_100 $W/publico/ck_075 $W/final/ck_100 $EXP > $W/montar.log 2>&1 \
    || { echo "FALLO_MONTAR $(tail -5 $W/montar.log | tr '\n' ' ')"; exit 1; }
fi
echo "PAQUETES_OK $(date -u +%FT%TZ) $(du -sh $W/publico $W/final 2>/dev/null | tr '\n\t' '  ')"
[ -f $W/pr149_ck100.json ] || python $R/pr149.py $W/final/ck_100 $W/pr149_ck100.json > $W/pr149.log 2>&1
echo "PR149 $(tr -d '\n' < $W/pr149_ck100.json 2>/dev/null | cut -c1-300)"

# 4) Exámenes oficiales (examinar.sh de la #364: lm-eval 0.4.13, BPB heldout, FP32, prefijo 1, ventana 1000, lote 4,
#    sin red). Uno por paquete, una sola vez; el control es ck_100 sin mezcla ni penalización.
examinar() {  # $1 = paquete, $2 = nombre
  local paq=$1 nom=$2 dst=$W/eval/$2
  [ -f $W/eval/$nom.bpb ] && return 0
  rm -rf $dst; mkdir -p $W/eval
  local t0=$(date +%s)
  ( export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    lm_eval --model hf --model_args "pretrained=$paq,prefix_token_id=1,max_length=1000,trust_remote_code=True,dtype=float32" \
      --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
      --batch_size 4 --output_path $dst --seed 0,1234,1234,1234 ) > $W/eval/$nom.log 2>&1 \
    || { echo "FALLO_EXAMEN $nom $(tail -5 $W/eval/$nom.log | tr '\n' ' ' | cut -c1-600)"; return 1; }
  python evals/bpb_heldout/tools/bpb_ponderado.py $dst | tail -4 > $W/eval/$nom.bpb.tmp && mv $W/eval/$nom.bpb.tmp $W/eval/$nom.bpb
  echo "EXAMEN_OK $nom $(( $(date +%s) - t0 )) s $(tr '\n' ' ' < $W/eval/$nom.bpb) $(date -u +%FT%TZ)"
}
examinar $W/final/ck_100 ck_100 || exit 1
for C in ck_075 ck_050 ck_025 ck_010; do examinar $W/publico/$C $C || exit 1; done
examinar $W/publico/ck_100 control_ck_100 || exit 1

# 5) Huellas de lo que se publicará (ck_010..ck_075 de publico/, ck_100 de final/).
if [ ! -f $W/sha256.json ]; then
  python - "$W" <<'EOF'
import hashlib, json, sys
from pathlib import Path
w = Path(sys.argv[1]); out = {}
for c in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
    d = w / ("final" if c == "ck_100" else "publico") / c
    for f in sorted(d.iterdir()):
        if f.is_file() and not f.name.startswith("."):
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
            out[f"{c}/{f.name}"] = {"sha256": h.hexdigest(), "bytes": f.stat().st_size}
(w / "sha256.json").write_text(json.dumps(out, indent=1) + "\n")
print("SHA256_OK", len(out), "ficheros", flush=True)
EOF
fi
echo "FIN $(date -u +%FT%TZ)"
touch $R/TERMINADO
