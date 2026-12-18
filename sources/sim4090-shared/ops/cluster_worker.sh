#!/bin/bash
# cluster_worker.sh -- one Isaac takeover worker on a cluster node (v2, 2026-10-28).
#
# Usage: cluster_worker.sh <gpu> <task> <port> <slot_list> <slot_n>
#   e.g. cluster_worker.sh 3 stack_blocks 7201 "1,2,3" 8
#
# The (SLOT_LIST, SLOT_N) pair is the FLEET-WIDE cell ownership: every cell id
# hashes to crc32(cell_id) % SLOT_N; this worker runs only the owned slots.
# Two workers must never share a slot. The Lead owns this assignment; see
# STATUS.md for the current table.
#
# Self-healing: run_tcurve.sh is resume-aware, so a restart (Kit segfault,
# tunnel drop, watchdog) simply continues with the next unfinished cell.
#
# Environment overrides: T_ORDER, CELL_ORDER, RD_ROOT, PYTHON, CELL_LOG_DIR,
# HOME/XDG overrides if the node needs its own Kit cache (see cluster-isaac
# findings in tasks/cluster_isaac_notes.md).
set -uo pipefail
GPU=${1:?usage: cluster_worker.sh <gpu> <task> <port> <slot_list> <slot_n>}
TASK=${2:?}; PORT=${3:?}; SLOTS=${4:?}; SLOT_N=${5:?}

B=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim
export HOME=${RD_CLUSTER_HOME:-/tmp/rd_home_$(hostname)}
mkdir -p "$HOME"
export XDG_CACHE_HOME=$HOME/.cache XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share
# Pin renderer/physics GPU: on these nodes the 8 GPUs are shared with other
# tenants; unpinned Kit may pick a busy device (x1pro's known-good launch script
# always pins these settings). Override with RD_KIT_ARGS_EXTRA if needed.
export RD_KIT_ARGS="${RD_KIT_ARGS:---/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false}"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
export RD_ROOT_DATA=$ROOT
export RD_DATA_ROOTS=$ROOT
export RD_OBS_SHRINK=${RD_OBS_SHRINK:-2}   # validated 2x transport shrink (4x fewer bytes)
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHON=$B/env/bin/python
export T_ORDER=${T_ORDER:-"0 0.15 0.3 0.5 0.7 0.9"}
export CELL_ORDER=${CELL_ORDER:-spread}
export SLOT_LIST=$SLOTS SLOT_N=$SLOT_N
export CELL_LOG_DIR=${CELL_LOG_DIR:-/tmp/rd_cell_logs}
mkdir -p "$CELL_LOG_DIR"
cd "$ROOT" || exit 1

while true; do
  bash run_tcurve.sh "$TASK" "$PORT" "$ROOT"
  echo "=== cluster_worker $TASK gpu=$GPU slot=$SLOTS/$SLOT_N restart $(date +%H:%M:%S) ==="
  sleep 15
done
