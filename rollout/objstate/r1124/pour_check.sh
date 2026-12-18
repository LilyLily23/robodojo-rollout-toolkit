#!/bin/bash
# Default-path check for the validate_capture cloth patch: a POUR cell, capture on,
# garment flag UNSET (strict default), restore-only, into a scratch out dir so the
# production tree is untouched.  Numbers are compared with the production baseline
# attempt1_capture_checks.json of the same cell.
# pour_check.sh <gpu> <out_dir>
set -uo pipefail
GPU=${1:?}; OUT=${2:?}
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
SCR=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
RST=/mnt/public/hhx/Sim/v2/takeover_restore
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops/tko
DRV=$OPS/takeover_restore_r1124.py
FARM=/mnt/public/hhx/Sim/v2/farm_r1124/clean1/pour_liquid_into_cup/selector0/layout12
mkdir -p "$OUT" /tmp/rd_pchk_g${GPU}/{cache,config,data}
export HOME=/tmp/rd_pchk_g${GPU}
export XDG_CACHE_HOME=$HOME/cache XDG_CONFIG_HOME=$HOME/config XDG_DATA_HOME=$HOME/data
export RD_ROOT=$ROOT
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$ROOT:$ROOT/XPolicyLab:$SCR:$RST/bin:$OPS
export RD_OBS_SHRINK=1 RD_TKO_CAPTURE=1 RD_TKO_CAPTURE_CHECK4=1 RD_TKO_RESTORE_ONLY=1
unset RD_TKO_GARMENT_MATCH || true
cd "$HOME"
echo "[pourcheck $(date -Is)] gpu=$GPU out=$OUT strict-default"
"$BASE/env/bin/python" -u "$DRV" --task pour_liquid_into_cup --selector 0 --layout 12 \
  --t 0.055 --L 400 --traj "$FARM/traj.npz" --mode restore \
  --restore-objstate "$FARM/objstate.npz" --restore-step 47 --restore-max-lookback 16 \
  --server 6099 --out "$OUT" --headless --enable_cameras
echo "[pourcheck] EXIT=$?"
