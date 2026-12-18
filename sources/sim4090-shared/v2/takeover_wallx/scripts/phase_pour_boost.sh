#!/bin/bash
# After offset experiment finishes: put 3 more clients on pour (b3) to reach the 20-success target.
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
D=/mnt/public/hhx/Sim/v2/dagger_v1/wallx
M=/mnt/public/hhx/Sim/v2/takeover_wallx
MED=/mnt/public/hhx/Sim/rd_media_dagger/wallx
for p in $(ps -eo pid,args | awk "/run_offset_worker.sh/ && !/awk/ {print \$1}"); do kill -TERM $p 2>/dev/null; echo "[boost] stop offset worker $p"; done
sleep 2
for p in $(ps -eo pid,args | awk "/run_dagger_chain.sh [012] (fold_clothes|pour_liquid_into_cup) [0-9]+ .*offset_exp/ && !/awk/ {print \$1}"); do kill -TERM $p 2>/dev/null; done
sleep 2
for p in $(ps -eo pid,args | awk "/cwy\/robodojo-x1pro\/env\/bin\/python/ && /takeover_wallx.py/ {print \$1}"); do
  e=$(tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep "^CUDA_VISIBLE_DEVICES=")
  case "$e" in CUDA_VISIBLE_DEVICES=0|CUDA_VISIBLE_DEVICES=1|CUDA_VISIBLE_DEVICES=2) kill -9 $p 2>/dev/null;; esac
done
sleep 2
setsid nohup env RD_DAGGER_MEDIA=$MED WALLX_MAX_ATTEMPTS=3 bash $S/run_dagger_chain.sh 0 pour_liquid_into_cup 400 $D/cells_pour_t05_trim40.txt 6027 $D > $M/logs/dagger_pour_boost_g0.log 2>&1 < /dev/null &
sleep 4
setsid nohup env RD_DAGGER_MEDIA=$MED WALLX_MAX_ATTEMPTS=3 bash $S/run_dagger_chain.sh 1 pour_liquid_into_cup 400 $D/cells_pour_t05_trim40.txt 6027 $D > $M/logs/dagger_pour_boost_g1.log 2>&1 < /dev/null &
sleep 4
setsid nohup env RD_DAGGER_MEDIA=$MED WALLX_MAX_ATTEMPTS=3 bash $S/run_dagger_chain.sh 2 pour_liquid_into_cup 400 $D/cells_pour_t05_trim40.txt 6027 $D > $M/logs/dagger_pour_boost_g2.log 2>&1 < /dev/null &
echo "[boost] 3 pour clients launched $(date)"
