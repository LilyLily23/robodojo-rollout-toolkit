#!/bin/bash
# Wait until A100 policy servers are reachable through all required node1 tunnels,
# then relaunch the 8-worker full-T production fleet (unfreeze 12:15).
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/relaunch_wait.log
mkdir -p /opt/rd_home/logs
PORTS=(7201 7202 7206 7207 7208 7209 7210 7212)
deadline=$(( $(date +%s) + 1800 ))
echo "$(date +%H:%M:%S) waiting for policy servers on: ${PORTS[*]}" >> "$LOG"
while [ "$(date +%s)" -lt "$deadline" ]; do
  ok=1; stat=""
  for p in "${PORTS[@]}"; do
    h=$(curl -s -o /dev/null -w '%{http_code}' --max-time 4 http://127.0.0.1:$p/)
    stat="$stat $p=$h"
    [ "$h" = "426" ] || ok=0
  done
  echo "$(date +%H:%M:%S) health:$stat" >> "$LOG"
  [ "$ok" = "1" ] && break
  sleep 20
done
if [ "$ok" != "1" ]; then echo "$(date +%H:%M:%S) TIMEOUT servers still down; not relaunching" >> "$LOG"; exit 1; fi
echo "$(date +%H:%M:%S) servers UP -> relaunch 8 workers (full T, batch=4)" >> "$LOG"
MW(){ setsid nohup bash "$ROOT/ops_cluster/w_tk_node1.sh" "$1" "$2" "$3" "$4" 8 > "/opt/rd_home/logs/$5" 2>&1 < /dev/null & sleep 2; }
rm -f /opt/rd_home/swept_*
MW 1 stack_blocks 7201 "0"                 wA_gpu1_7201.log
MW 4 stack_blocks 7209 "1,2,3,4,5,6,7"     wG_gpu4_7209.log
MW 3 insert_tubes 7202 "0"                 wB_gpu3_7202.log
MW 5 insert_tubes 7208 "6"                 wC_gpu5_7208_it.log
MW 7 insert_tubes 7206 "3"                 wD_gpu7_7206.log
MW 2 insert_tubes 7207 "5"                 wE_gpu2_7207.log
MW 0 insert_tubes 7210 "7,4"               wF_gpu0_7210.log
MW 6 insert_tubes 7212 "1,2"               wH_gpu6_7212.log
sleep 2
for p in $(pgrep -f auto_sweep_node1.sh 2>/dev/null); do kill "$p" 2>/dev/null; done
setsid nohup bash "$ROOT/ops_cluster/auto_sweep_node1.sh" >/dev/null 2>&1 < /dev/null &
echo "$(date +%H:%M:%S) relaunch done: workers=$(pgrep -fc cluster_worker.sh) rollout=$(pgrep -fc takeover_rollout.py)" >> "$LOG"
