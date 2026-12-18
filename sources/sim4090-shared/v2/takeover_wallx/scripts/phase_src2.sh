#!/bin/bash
# switch from fold retry -> fold src2 (4 clients, b3). Safe to run once retry pending==0.
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
M=/mnt/public/hhx/Sim/v2/takeover_wallx
for p in $(ps -eo pid,args | awk "/dagger_retry_watchdog.sh/ && !/awk/ {print \$1}"); do kill -TERM $p 2>/dev/null; echo "[src2] stop retrywd $p"; done
for p in $(ps -eo pid,args | awk "/dagger_switcher.sh/ && !/awk/ {print \$1}"); do kill -TERM $p 2>/dev/null; echo "[src2] stop switcher $p"; done
sleep 2
setsid nohup bash $S/fold_src2_watchdog.sh > $M/logs/fold_src2_watchdog.log 2>&1 < /dev/null &
echo "[src2] watchdog started $(date)"
