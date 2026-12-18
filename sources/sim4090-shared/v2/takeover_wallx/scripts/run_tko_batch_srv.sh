#!/bin/bash
# Batch WallX rollout with explicit expert server port (default 6020).
# Usage: run_tko_batch_srv.sh <gpu> <task> <L> <cells_file> [server_port]
set -uo pipefail
GPU=${1:?}; TASK=${2:?}; L=${3:?}; CELLS=${4:?}; SRV=${5:-6020}
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
SCR=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
META=/mnt/public/hhx/Sim/v2/takeover_wallx
export RD_ROOT=$ROOT
export HOME=/tmp/rd_home_wallx_batch_$$; mkdir -p "$HOME"
export XDG_CACHE_HOME=$HOME/.cache XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$ROOT:$ROOT/XPolicyLab:$SCR
export RD_MEDIA_ROOT=/opt/rd_media_wallx/takeover
export RD_OBS_SHRINK=1
export ROBODOJO_RUN_ID=wallx_${TASK}_batch_$(date +%Y%m%d_%H%M%S)
export ROBODOJO_MAX_BASH_RETRIES=1
cd "$SCR" || exit 1
echo "[tko_batch_srv] task=$TASK gpu=$GPU server=$SRV L=$L cells=$CELLS start $(date)"
exec "$BASE/env/bin/python" -u "$SCR/takeover_wallx.py" \
  --task "$TASK" --L "$L" --cells-file "$CELLS" --server "$SRV" \
  --out "$META" --headless --enable_cameras --claim
