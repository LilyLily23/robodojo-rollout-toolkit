#!/bin/bash
# Run one WallX takeover/t=0 cell on a cluster node (client) against A100 WallX server.
# Usage: run_takeover_wallx.sh <gpu> <task> <selector> <layout> <t> <L> [traj] [--cells-file F] ...
set -uo pipefail
GPU=${1:?}; TASK=${2:?}; SEL=${3:?}; LAY=${4:?}; T=${5:?}; L=${6:?}; shift 6 || true
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
SCR=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
META=/mnt/public/hhx/Sim/v2/takeover_wallx
export RD_ROOT=$ROOT
export HOME=/tmp/rd_home_wallx_${TASK}_s${SEL}_l${LAY}_$$; mkdir -p "$HOME"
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
export ROBODOJO_RUN_ID=wallx_${TASK}_s${SEL}_l${LAY}_t${T}_$(date +%Y%m%d_%H%M%S)
export ROBODOJO_MAX_BASH_RETRIES=1
ARGS=(--task "$TASK" --selector "$SEL" --layout "$LAY" --t "$T" --L "$L"
      --server 6020 --out "$META" --headless --enable_cameras --claim)
if [ "$#" -gt 0 ] && [ -n "${1:-}" ] && [ "$1" != "--" ]; then ARGS+=(--traj "$1"); shift; fi
exec "$BASE/env/bin/python" -u "$SCR/takeover_wallx.py" "${ARGS[@]}" "$@"
