#!/bin/bash
# Resume WallX production after A/B verdict. Launches one prod_queue per GPU.
# Usage: prod_resume.sh [trio|duo]   (trio = gpu1,gpu2,gpu0; duo = gpu1,gpu2)
set -uo pipefail
M=/mnt/public/hhx/Sim/v2/takeover_wallx
S=$M/scripts
MODE=${1:-trio}
setsid nohup bash $S/prod_queue.sh 1 fold_clothes 400 6020 > $M/logs/prod_fold.log 2>&1 < /dev/null &
echo "[resume] fold gpu1 srv6020 pid=$!"
sleep 5
setsid nohup bash $S/prod_queue.sh 2 pour_liquid_into_cup 400 6027 > $M/logs/prod_pour_g2.log 2>&1 < /dev/null &
echo "[resume] pour gpu2 srv6027 pid=$!"
if [ "$MODE" = "trio" ]; then
  sleep 5
  setsid nohup bash $S/prod_queue.sh 0 pour_liquid_into_cup 400 6027 > $M/logs/prod_pour_g0.log 2>&1 < /dev/null &
  echo "[resume] pour gpu0 srv6027 pid=$!"
fi
sleep 2
ps -eo pid,args | awk "/prod_queue.sh/ && !/awk/" | cut -c1-110
