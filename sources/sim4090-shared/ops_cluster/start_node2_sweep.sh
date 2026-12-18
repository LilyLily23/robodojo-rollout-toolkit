#!/bin/bash
# node2 收尾 sweep: switch all 5 tk workers to SLOT_LIST=0..7 (global scan).
# Trigger only when node2 slots(4-7) pending <=10 (Lead 08:52 rule).
# Same topology/ports; CELL_ORDER=spread (default in ops/cluster_worker.sh), RD_OBS_SHRINK=2.
set -uo pipefail
K=/mnt/public/hhx/Sim/ops_cluster/kill_worker_tree.sh
W=/mnt/public/hhx/Sim/ops_cluster/w_tk_node2.sh
L=/opt/rd_home/logs
mkdir -p "$L"
echo "[sweep] stopping current workers $(date +%H:%M:%S)"
for pid in $(ps -eo pid,args | grep "ops/cluster_worker" | grep -v grep | awk '{print $1}'); do bash "$K" "$pid" | tail -1; done
sleep 3
echo "[sweep] tk procs left=$(ps -eo pid,args | grep -E "takeover_rollout|run_tcurve|ops/cluster_worker" | grep -v grep | wc -l)"
bash /mnt/public/hhx/Sim/ops_cluster/purge_kit_state.sh
echo "[sweep] starting 5 workers with SLOT_LIST=0,1,2,3,4,5,6,7 $(date +%H:%M:%S)"
setsid nohup bash "$W" 3 stack_blocks 7211 "0,1,2,3,4,5,6,7" 8 > "$L/w_tk_sweep_g3_7211.log" 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$W" 4 stack_blocks 7214 "0,1,2,3,4,5,6,7" 8 > "$L/w_tk_sweep_g4_7214.log" 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$W" 6 insert_tubes 7212 "0,1,2,3,4,5,6,7" 8 > "$L/w_tk_sweep_g6_7212.log" 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$W" 5 insert_tubes 7212 "0,1,2,3,4,5,6,7" 8 > "$L/w_tk_sweep_g5_7212.log" 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$W" 7 insert_tubes 7213 "0,1,2,3,4,5,6,7" 8 > "$L/w_tk_sweep_g7_7213.log" 2>&1 < /dev/null &
sleep 3
echo "[sweep] started"
