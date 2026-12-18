#!/bin/bash
# Usage: w_farm_retry.sh <gpu> <task> <selector> <layouts> <log> [server_port]
GPU=$1; TASK=$2; SEL=$3; RNG=$4; LOG=$5; PORT=${6:-6111}
B=/mnt/public/cwy/robodojo-x1pro
export NODE_HOME=/tmp/rd_home_$(hostname)
mkdir -p $NODE_HOME
export HOME=$NODE_HOME XDG_CACHE_HOME=$NODE_HOME/.cache XDG_CONFIG_HOME=$NODE_HOME/.config XDG_DATA_HOME=$NODE_HOME/.local/share
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
export RD_OBS_SHRINK=${RD_OBS_SHRINK:-2}   # validated 2x transport shrink
export CUDA_VISIBLE_DEVICES=$GPU
cd /mnt/public/hhx/Sim
while true; do
  $B/env/bin/python /mnt/public/hhx/Sim/farm_rollout.py --task "$TASK" --selector "$SEL" --layouts "$RNG" \
    --server "$PORT" --out /mnt/public/hhx/Sim/farm --headless --enable_cameras >> "$LOG" 2>&1
  echo "=== w_farm_retry pass $i port=$PORT exit=$? $(date +%H:%M:%S) ===" >> "$LOG"
  sleep 10
done
