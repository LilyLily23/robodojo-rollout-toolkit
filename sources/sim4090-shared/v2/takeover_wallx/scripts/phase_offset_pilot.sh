#!/bin/bash
# src2 -> offset 12-cell pilot on all 4 gpus (one offset per client)
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
M=/mnt/public/hhx/Sim/v2/takeover_wallx
C=/mnt/public/hhx/Sim/v2/offset_exp/wallx/cfg
for p in $(ps -eo pid,args | awk "/fold_src2_watchdog.sh/ && !/awk/ {print \$1}"); do kill -TERM $p 2>/dev/null; echo "[pilot] stop src2wd $p"; done
for p in $(ps -eo pid,args | awk "/fold_src2_watchdog|dagger_src2/ && !/awk/ {print \$1}"); do kill -TERM $p 2>/dev/null; done
sleep 2
i=0
for off in pre20 pre10 at post10; do
  setsid nohup bash $S/run_offset_worker.sh $i $C/offset_pilot_${off}.txt > $M/logs/offset_pilot_${off}.out 2>&1 < /dev/null &
  echo "[pilot] offset=$off gpu$i launched"
  i=$((i+1))
  sleep 4
done
