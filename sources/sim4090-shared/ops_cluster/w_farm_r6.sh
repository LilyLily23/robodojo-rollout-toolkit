#!/bin/bash
# farm r6 wrapper: like w_farm_node2.sh but with configurable OUT tree + RD_FARM_RECORD/RD_MEDIA_ROOT.
# usage: w_farm_r6.sh <gpu> <task> <selector> <layouts> <port> <out> <media> <log>
set -uo pipefail
GPU=${1:?}; TASK=${2:?}; SEL=${3:?}; RNG=${4:?}; PORT=${5:?}; OUT=${6:?}; MEDIA=${7:?}; LOG=${8:?}
B=/mnt/public/cwy/robodojo-x1pro
ulimit -n 1048576 2>/dev/null || true
H=/opt/rd_home/w_farm_g${GPU}
mkdir -p "$H" /opt/rd_home/logs
export HOME=$H XDG_CACHE_HOME=$H/.cache XDG_CONFIG_HOME=$H/.config XDG_DATA_HOME=$H/.local/share
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
export RD_OBS_SHRINK=${RD_OBS_SHRINK:-2}
export RD_FARM_RECORD=1
export RD_MEDIA_ROOT=$MEDIA
export CUDA_VISIBLE_DEVICES=$GPU
cd /mnt/public/hhx/Sim || exit 1
bash /mnt/public/hhx/Sim/ops_cluster/purge_kit_state.sh
i=0
while true; do
  i=$((i+1))
  echo "=== w_farm_r6 pass $i start $(date +%H:%M:%S) gpu=$GPU task=$TASK sel=$SEL port=$PORT out=$OUT media=$MEDIA ===" >> "$LOG"
  "$B/env/bin/python" /mnt/public/hhx/Sim/farm_rollout.py --task "$TASK" --selector "$SEL" --layouts "$RNG" \
    --server "$PORT" --out "$OUT" --headless --enable_cameras >> "$LOG" 2>&1
  echo "=== w_farm_r6 pass $i exit=$? $(date +%H:%M:%S) ===" >> "$LOG"
  sleep 10
done
