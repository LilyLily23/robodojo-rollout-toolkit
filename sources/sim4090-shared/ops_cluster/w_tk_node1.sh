#!/bin/bash
# node1 hardened takeover worker.
# usage: w_tk_node1.sh <gpu> <task> <server_port> <slot_list> <slot_n>
# - fd limit, per-worker node-local HOME, node-local per-cell logs
# - trims shared Kit crash artifacts before start (root cause of startup SIGSEGV cascade)
# - renderer/physics pinning via official RD_KIT_ARGS (cluster_worker.sh honors caller value)
# - RD_OBS_SHRINK=2 (validated safe: Lead A/B 2x shrink attempt1 success, ~2.5x faster update_obs), RD_PROF=1
set -uo pipefail
GPU=${1:?usage: w_tk_node1.sh <gpu> <task> <port> <slots> <slot_n>}
TASK=${2:?}; PORT=${3:?}; SLOTS=${4:?}; SLOT_N=${5:?}
ulimit -n 1048576 2>/dev/null || true
H=/opt/rd_home/w_g${GPU}_p${PORT}
mkdir -p "$H" /opt/rd_home/logs /opt/rd_cell_logs
export RD_CLUSTER_HOME=$H
export CELL_LOG_DIR=/opt/rd_cell_logs
export PYTHONUNBUFFERED=1
export RD_OBS_SHRINK=${RD_OBS_SHRINK:-2}
export RD_PROF=1
export RD_BATCH=${RD_BATCH:-4}
# full-T grid mode (unfreeze 12:15): no tail filter
export RD_T_FILTER=${RD_T_FILTER:-}
export PER_CELL_TIMEOUT=${PER_CELL_TIMEOUT:-7200}
export CELL_ORDER=${CELL_ORDER:-spread}
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
bash /mnt/public/hhx/Sim/ops_cluster/purge_kit_state.sh
exec bash /mnt/public/hhx/Sim/ops/cluster_worker.sh "$GPU" "$TASK" "$PORT" "$SLOTS" "$SLOT_N"
