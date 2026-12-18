#!/bin/bash
# switch from fold src2 -> offset full (3 clients) + pour (1 client)
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
M=/mnt/public/hhx/Sim/v2/takeover_wallx
C=/mnt/public/hhx/Sim/v2/offset_exp/wallx/cfg
for p in $(ps -eo pid,args | awk "/fold_src2_watchdog.sh|run_offset_worker.sh|run_pour_single.sh/ && !/awk/ {print \$1}"); do kill -TERM $p 2>/dev/null; echo "[full] stop $p"; done
sleep 2
# stop all leftover selenium: src2 + offset pilot sims/chains
for p in $(ps -eo pid,args | awk "/run_dagger_chain.sh/ && !/awk/ {print \$1}"); do kill -TERM $p 2>/dev/null; done
sleep 2
for p in $(ps -eo pid,args | awk "/cwy\/robodojo-x1pro\/env\/bin\/python/ && /takeover_wallx.py/ {print \$1}"); do kill -9 $p 2>/dev/null; done
sleep 3
rm -f /tmp/pour_stop
setsid nohup bash $S/run_offset_worker.sh 0 $C/offset_cfg_g0.txt > $M/logs/offset_worker_g0.out 2>&1 < /dev/null &
echo "[full] offset gpu0"
sleep 4
setsid nohup bash $S/run_offset_worker.sh 1 $C/offset_cfg_g1.txt > $M/logs/offset_worker_g1.out 2>&1 < /dev/null &
echo "[full] offset gpu1"
sleep 4
setsid nohup bash $S/run_offset_worker.sh 2 $C/offset_cfg_g2.txt > $M/logs/offset_worker_g2.out 2>&1 < /dev/null &
echo "[full] offset gpu2"
sleep 4
setsid nohup bash $S/run_pour_single.sh 3 > $M/logs/pour_single.out 2>&1 < /dev/null &
echo "[full] pour gpu3 launched $(date)"
