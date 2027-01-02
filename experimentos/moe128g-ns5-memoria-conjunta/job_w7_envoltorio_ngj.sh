#!/bin/bash
# El onstart de la instancia lanza /root/job_w7.sh si no existe /root/TERMINADO: ahora toca el entreno conjunto.
# Un solo trabajo a la vez: si ya hay uno vivo, o si otro está arrancando (cerrojo), este sale sin hacer nada.
exec 9>/root/ngj/job.lock
flock -n 9 || exit 0
pgrep -f "bash /root/ngj/job_ngj.sh" >/dev/null && exit 0
exec bash /root/ngj/job_ngj.sh
