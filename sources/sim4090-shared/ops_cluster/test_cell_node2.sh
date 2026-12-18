#!/bin/bash
# usage: test_cell_node2.sh <gpu> <python-script> [script args...]
set -uo pipefail
GPU=${1:?}; SCRIPT=${2:?}; shift 2
B=/mnt/public/cwy/robodojo-x1pro
ulimit -n 1048576 2>/dev/null || true
H=/opt/rd_home/test_g${GPU}
mkdir -p "$H" /opt/rd_home/logs /opt/rd_cell_logs
export HOME=$H XDG_CACHE_HOME=$H/.cache XDG_CONFIG_HOME=$H/.config XDG_DATA_HOME=$H/.local/share
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
export RD_ROOT_DATA=/mnt/public/hhx/Sim
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONUNBUFFERED=1
export RD_OBS_SHRINK=1
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
cd /mnt/public/hhx/Sim || exit 1
bash /mnt/public/hhx/Sim/ops_cluster/purge_kit_state.sh
exec "$B/env/bin/python" "$SCRIPT" "$@"
