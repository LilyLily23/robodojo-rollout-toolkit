#!/bin/bash
# v2 expert/takeover single-purpose batch worker (clean env; media to node-local disk).
# usage: v2_expert_launch.sh <task> <L> <gpu> <port> <cells_file> <logfile>
set -uo pipefail
TASK=${1:?}; L=${2:?}; GPU=${3:?}; PORT=${4:?}; CELLS=${5:?}; LOGF=${6:?}
ROOT=/mnt/public/hhx/Sim; B=/mnt/public/cwy/robodojo-x1pro
H=/opt/rd_home/v2_g${GPU}
mkdir -p "$H" /opt/rd_media /opt/rd_home/logs
exec env -i \
  PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  HOME="$H" \
  RD_ROOT="$ROOT/projects/RoboDojo" RD_ROOT_DATA="$ROOT" RD_DATA_ROOTS="$ROOT" \
  RD_MEDIA_ROOT=/opt/rd_media RD_OBS_SHRINK=2 RD_PROF=1 RD_BATCH=1 RD_MAX_ATTEMPTS="${RD_MAX_ATTEMPTS:-3}" \
  CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=8 \
  OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES \
  PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json \
  LD_LIBRARY_PATH="$B/sysroot/usr/lib/x86_64-linux-gnu" \
  "$B/env/bin/python" "$ROOT/takeover_rollout.py" \
  --task "$TASK" --L "$L" --cells-file "$CELLS" --claim \
  --out "$ROOT/v2/takeover" --server "$PORT" --headless --enable_cameras \
  > "$LOGF" 2>&1
