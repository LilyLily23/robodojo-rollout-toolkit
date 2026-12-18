#!/bin/bash
# Start node2 5 tk workers in CELL_ORDER=spread mode.
# Topology: sb#1 g3/7211/4,5  sb#2 g4/7214/6,7  it#1 g6/7212/4  it#2 g5/7212/6  it#3 g7/7213/5,7
set -uo pipefail
W=/mnt/public/hhx/Sim/ops_cluster/w_tk_node2.sh
L=/opt/rd_home/logs
mkdir -p "$L"
setsid nohup bash "$W" 3 stack_blocks 7211 "4,5" 8 > "$L/w_tk_node2_g3_7211.log" 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$W" 4 stack_blocks 7214 "6,7" 8 > "$L/w_tk_node2_g4_7214_s67.log" 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$W" 6 insert_tubes 7212 "4" 8 > "$L/w_tk_node2_g6_7212_s4.log" 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$W" 5 insert_tubes 7212 "6" 8 > "$L/w_tk_node2_g5_7212_s6.log" 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$W" 7 insert_tubes 7213 "5,7" 8 > "$L/w_tk_node2_g7_7213_s57.log" 2>&1 < /dev/null &
sleep 3
echo "started 5 workers"
