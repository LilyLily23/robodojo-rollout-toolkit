#!/bin/bash
# foreground diagnostic: run_tko_fg.sh <gpu> <port> <task> <L> <cells> [driver]
set -uo pipefail
GPU=${1:?}; PORT=${2:?}; TASK=${3:?}; LTASK=${4:?}; CELLS=${5:?}
DRV=${6:-/mnt/public/hhx/Sim/v2/takeover_restore/bin/takeover_restore.py}
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
SCR=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
RST=/mnt/public/hhx/Sim/v2/takeover_restore
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops/tko
export RD_ROOT=$ROOT
export HOME=/tmp/rd_fg_g${GPU}; mkdir -p "$HOME/.cache" "$HOME/.config" "$HOME/.local/share"
export XDG_CACHE_HOME=$HOME/.cache XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$ROOT:$ROOT/XPolicyLab:$SCR:$RST/bin:$OPS
export RD_OBS_SHRINK=1 RD_TKO_SKIP_DONE=0 RD_TKO_CAPTURE=${RD_TKO_CAPTURE:-1}
echo "[fg $(date -Is)] gpu=$GPU port=$PORT drv=$(basename $DRV) capture=$RD_TKO_CAPTURE"
"$BASE/env/bin/python" -u "$DRV" --L "$LTASK" --task "$TASK" --cells-file "$CELLS" \
  --server "$PORT" --out /mnt/public/hhx/Sim/v2/farm_r1124/tko_fg --headless --enable_cameras
echo "[fg] EXIT=$?"
