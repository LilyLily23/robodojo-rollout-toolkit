#!/bin/bash
# Restore node2 6 tk workers (original topology, full-T, RD_BATCH=4).
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
W=$OPS/w_tk_node2.sh
L=/opt/rd_home/logs
mkdir -p "$L"
setsid nohup bash "$W" 3 stack_blocks 7211 "4,5" 8 > "$L/w_restore_sb45_g3_7211.log" 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$W" 4 stack_blocks 7214 "6,7" 8 > "$L/w_restore_sb67_g4_7214.log" 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$W" 6 insert_tubes 7212 "4" 8 > "$L/w_restore_it4_g6_7212.log" 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$W" 5 insert_tubes 7212 "6" 8 > "$L/w_restore_it6_g5_7212.log" 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$W" 7 insert_tubes 7213 "5,7" 8 > "$L/w_restore_it57_g7_7213.log" 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$W" 4 insert_tubes 7215 "0,1,2,3,4,5,6,7" 8 > "$L/w_restore_it4b_g4_7215.log" 2>&1 < /dev/null &
sleep 3
echo "6 workers launched"
