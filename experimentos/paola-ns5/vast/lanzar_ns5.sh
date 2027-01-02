#!/bin/bash
# Alquila UNA instancia de Vast para paola-ns5, sube job_ns5.sh, prueba_gram_ns5.py, pr149.py y el código, y lo arranca.
# Uso: lanzar_ns5.sh OFERTA PUJA|bajo_demanda ETIQUETA [DISCO_GB]
#   OFERTA: id de la oferta; PUJA en $/h (interrumpible) o bajo_demanda; ETIQUETA: cervantes-<algo>.
# Escribe la instancia, IP y puerto en ../lanzadas.txt. No toca ninguna otra instancia.
set -uo pipefail
OF=$1; BID=$2; LAB=$3; DISK=${4:-400}
cd "$(dirname "$0")"
for f in job_ns5.sh prueba_gram_ns5.py ../pr149.py ns5_code.tgz; do [ -f "$f" ] || { echo "FALTA $f"; exit 1; }; done
case "$LAB" in cervantes-*) ;; *) echo "ETIQUETA debe empezar por cervantes-"; exit 1;; esac
ONSTART="bash -c '[ -f /root/job_ns5.sh ] && [ ! -f /root/TERMINADO ] && (setsid nohup bash /root/job_ns5.sh >/dev/null 2>&1 < /dev/null &)'"
EXTRA=(); [ "$BID" = bajo_demanda ] || EXTRA=(--bid_price "$BID")
out=$(vastai create instance "$OF" --image nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04 --disk "$DISK" --ssh --direct \
      ${EXTRA[@]+"${EXTRA[@]}"} --label "$LAB" --onstart-cmd "$ONSTART" --raw 2>&1)
id=$(echo "$out" | python3 -c "import json,sys
try: print(json.load(sys.stdin).get('new_contract') or '')
except Exception: print('')")
[ -n "$id" ] || { echo "FALLO_CREAR $LAB: $(echo "$out" | head -c 300)"; exit 1; }
echo "CREADA $LAB instancia=$id oferta=$OF puja=$BID disco=$DISK $(date -u +%FT%TZ)"
st=""; ip=""; port=""
for i in $(seq 1 45); do
  read -r st ip port < <(vastai show instance "$id" --raw 2>/dev/null | python3 -c "
import json,sys
try:
    i=json.load(sys.stdin); p=(i.get('ports') or {}).get('22/tcp') or [{}]
    print(i.get('actual_status'), i.get('public_ipaddr'), p[0].get('HostPort'))
except Exception: print('desconocido - -')")
  if [ "$st" = running ] && [ "$port" != None ] && [ "$port" != - ]; then
    ssh -o ConnectTimeout=15 -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p "$port" root@"$ip" true 2>/dev/null && break
  fi
  sleep 20
done
if [ "$st" != running ]; then echo "NO_ARRANCA $LAB instancia=$id estado=$st (no se destruye sola: decidir a mano)"; exit 2; fi
S="-o ConnectTimeout=20 -o BatchMode=yes -o StrictHostKeyChecking=accept-new"
scp -q $S -P "$port" job_ns5.sh prueba_gram_ns5.py ../pr149.py root@"$ip":/root/ \
 && scp -q $S -P "$port" ns5_code.tgz root@"$ip":/root/code.tgz \
 && ssh $S -p "$port" root@"$ip" 'chmod +x /root/job_ns5.sh; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; df -h /root | tail -1; setsid nohup bash /root/job_ns5.sh > /dev/null 2>&1 < /dev/null & sleep 3; head -2 /root/job.log' 2>&1 | grep -v "Have fun\|Welcome to vast" \
 || { echo "FALLO_SUBIDA $LAB instancia=$id"; exit 3; }
echo "$id $LAB $ip $port $OF $BID $(date -u +%FT%TZ)" >> ../lanzadas.txt
echo "LANZADA $LAB instancia=$id ssh -p $port root@$ip"
