#!/bin/bash
# Usage: w_tk_loop.sh <gpu> <task> <ports> <shard_idx> <shard_n>
# Self-healing: run_tcurve.sh is resume-aware, so relaunching after any crash
# (Kit segfault, watchdog exit, tunnel drop) simply continues unfinished cells.
GPU=$1; TASK=$2; PORTS=$3; SIDX=$4; SN=$5
B=/mnt/public/cwy/robodojo-x1pro
NODE_HOME=/tmp/rd_home_$(hostname)
mkdir -p "$NODE_HOME"
export HOME=$NODE_HOME XDG_CACHE_HOME=$NODE_HOME/.cache XDG_CONFIG_HOME=$NODE_HOME/.config XDG_DATA_HOME=$NODE_HOME/.local/share
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo RD_ROOT_DATA=/mnt/public/hhx/Sim
export PYTHON=$B/env/bin/python
export CUDA_VISIBLE_DEVICES=$GPU SHARD_IDX=$SIDX SHARD_N=$SN
export T_ORDER="${T_ORDER:-0 0.15 0.3 0.5 0.7 0.9}"
cd /mnt/public/hhx/Sim || exit 1
while true; do
  bash run_tcurve.sh "$TASK" "$PORTS" /mnt/public/hhx/Sim
  echo "=== w_tk_loop $TASK shard $SIDX/$SN restart $(date +%H:%M:%S) ==="
  sleep 20
done
