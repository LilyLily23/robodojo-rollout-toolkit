#!/bin/bash
# Pull gpu0/gpu1 out of src2 for the 12-cell offset pilot. Stops them gracefully:
# hold file prevents src2 watchdog relaunch; stop file makes new procs exit between cells;
# then kill chain+sim (in-flight cell lost <= few minutes).
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
M=/mnt/public/hhx/Sim/v2/takeover_wallx
O=/mnt/public/hhx/Sim/v2/offset_exp/wallx
touch /tmp/wallx_src2_hold_gpu0 /tmp/wallx_src2_hold_gpu1
touch /tmp/wallx_stop_gpu0 /tmp/wallx_stop_gpu1
sleep 5
for g in 0 1; do
  for p in $(ps -eo pid,args | awk "/run_dagger_chain.sh $g fold_clothes 500 .*src2/ && !/awk/ {print \$1}"); do kill -TERM $p 2>/dev/null; echo "[pilot] stop src2 chain gpu$g $p"; done
done
sleep 2
for p in $(ps -eo pid,args | awk "/cwy\/robodojo-x1pro\/env\/bin\/python/ && /takeover_wallx.py/ {print \$1}"); do
  e=$(tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep "^CUDA_VISIBLE_DEVICES=")
  case "$e" in CUDA_VISIBLE_DEVICES=0|CUDA_VISIBLE_DEVICES=1) kill -9 $p 2>/dev/null; echo "[pilot] kill src2 sim $p ($e)";; esac
done
sleep 3
setsid nohup bash $S/run_offset_worker.sh 0 $O/cfg/pilot2_g0.txt > $M/logs/pilot2_g0.out 2>&1 < /dev/null &
echo "[pilot] gpu0 pilots (pre20+at) launched"
sleep 4
setsid nohup bash $S/run_offset_worker.sh 1 $O/cfg/pilot2_g1.txt > $M/logs/pilot2_g1.out 2>&1 < /dev/null &
echo "[pilot] gpu1 pilots (pre10+post10) launched"
