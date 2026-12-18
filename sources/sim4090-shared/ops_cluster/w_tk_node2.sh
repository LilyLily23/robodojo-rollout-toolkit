#!/bin/bash
# node2 hardened takeover worker (restored 2026-10-29 12:10: full-T, batch, no filter)
# usage: w_tk_node2.sh <gpu> <task> <server_port> <slot_list> <slot_n>
set -uo pipefail
GPU=${1:?usage: w_tk_node2.sh <gpu> <task> <port> <slots> <slot_n>}
TASK=${2:?}; PORT=${3:?}; SLOTS=${4:?}; SLOT_N=${5:?}
ulimit -n 1048576 2>/dev/null || true
H=/opt/rd_home/w_g${GPU}_p${PORT}
mkdir -p "$H" /opt/rd_home/logs /opt/rd_cell_logs
export RD_CLUSTER_HOME=$H
export CELL_LOG_DIR=/opt/rd_cell_logs
export RD_OBS_SHRINK=2
export RD_PROF=1
# full-T production (per-task T filter cancelled by Lead 2026-10-29 14:15)
export RD_T_FILTER=""
export RD_BATCH=${RD_BATCH:-4}
bash /mnt/public/hhx/Sim/ops_cluster/purge_kit_state.sh
exec bash /mnt/public/hhx/Sim/ops/cluster_worker.sh "$GPU" "$TASK" "$PORT" "$SLOTS" "$SLOT_N"
