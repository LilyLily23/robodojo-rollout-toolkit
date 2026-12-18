#!/bin/bash
# node2 stack_bowls_random takeover worker (R2SI expert server; one client per server).
# usage: w_bowls_node2.sh <gpu> <server_port> <slot_list> <slot_n>
set -uo pipefail
GPU=${1:?usage: w_bowls_node2.sh <gpu> <port> <slots> <slot_n>}
PORT=${2:?}; SLOTS=${3:?}; SLOT_N=${4:?}
ulimit -n 1048576 2>/dev/null || true
H=/opt/rd_home/w_bowls_g${GPU}_p${PORT}
mkdir -p "$H" /opt/rd_home/logs /opt/rd_cell_logs
export RD_CLUSTER_HOME=$H
export CELL_LOG_DIR=/opt/rd_cell_logs
export RD_OBS_SHRINK=2
export RD_PROF=1
export RD_T_FILTER=""
export RD_BATCH=${RD_BATCH:-4}
bash /mnt/public/hhx/Sim/ops_cluster/purge_kit_state.sh
exec bash /mnt/public/hhx/Sim/ops/cluster_worker.sh "$GPU" stack_bowls_random "$PORT" "$SLOTS" "$SLOT_N"
