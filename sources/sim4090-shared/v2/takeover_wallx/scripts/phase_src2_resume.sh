#!/bin/bash
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
M=/mnt/public/hhx/Sim/v2/takeover_wallx
rm -f /tmp/wallx_src2_hold_gpu0 /tmp/wallx_src2_hold_gpu1 /tmp/wallx_stop_gpu0 /tmp/wallx_stop_gpu1
for p in $(ps -eo pid,args | awk "/run_offset_worker.sh/ && !/awk/ {print \$1}"); do kill -TERM $p 2>/dev/null; done
sleep 2
for p in $(ps -eo pid,args | awk "/cwy\/robodojo-x1pro\/env\/bin\/python/ && /takeover_wallx.py/ {print \$1}"); do
  e=$(tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep "^CUDA_VISIBLE_DEVICES=")
  case "$e" in CUDA_VISIBLE_DEVICES=0|CUDA_VISIBLE_DEVICES=1) kill -9 $p 2>/dev/null;; esac
done
echo "[src2-resume] holds cleared; watchdog will relaunch gpu0/1"
