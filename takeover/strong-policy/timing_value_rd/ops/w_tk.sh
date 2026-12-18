#!/bin/bash
# Usage: w_tk.sh <gpu> <task> <ports> <shard_idx> <shard_n>
GPU=$1; TASK=$2; PORTS=$3; SIDX=$4; SN=$5
B=/mnt/public/cwy/robodojo-x1pro
export NODE_HOME=/tmp/rd_home_$(hostname)
mkdir -p $NODE_HOME
export HOME=$NODE_HOME XDG_CACHE_HOME=$NODE_HOME/.cache XDG_CONFIG_HOME=$NODE_HOME/.config XDG_DATA_HOME=$NODE_HOME/.local/share
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo RD_ROOT_DATA=/mnt/public/hhx/Sim
export CUDA_VISIBLE_DEVICES=$GPU SHARD_IDX=$SIDX SHARD_N=$SN
cd /mnt/public/hhx/Sim
export PYTHON=$B/env/bin/python
exec bash run_tcurve.sh "$TASK" "$PORTS" /mnt/public/hhx/Sim
