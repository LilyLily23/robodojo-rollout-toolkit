#!/bin/bash
# single-cell takeover (historically proven path).
# run_tko_one.sh <gpu> <port> <task> <selector> <layout> <t> <L> <traj> <objstate> <restore_step>
set -uo pipefail
GPU=${1:?}; PORT=${2:?}; TASK=${3:?}; SEL=${4:?}; LAY=${5:?}; TT=${6:?}; LTASK=${7:?}
TRAJ=${8:?}; OBJ=${9:?}; STEP=${10:?}
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
SCR=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
RST=/mnt/public/hhx/Sim/v2/takeover_restore
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops/tko
DRV=${RD_TKO_DRIVER:-$OPS/takeover_restore_r1124.py}
export RD_ROOT=$ROOT
export HOME=/tmp/rd_one_g${GPU}; mkdir -p "$HOME/.cache" "$HOME/.config" "$HOME/.local/share"
export XDG_CACHE_HOME=$HOME/.cache XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$ROOT:$ROOT/XPolicyLab:$SCR:$RST/bin:$OPS
export RD_OBS_SHRINK=1 RD_TKO_CAPTURE=${RD_TKO_CAPTURE:-1} RD_TKO_CAPTURE_CHECK4=${RD_TKO_CAPTURE_CHECK4:-1}
cd "$HOME"
echo "[one $(date -Is)] gpu=$GPU port=$PORT $TASK s$SEL l$LAY t=$TT step=$STEP drv=$(basename $DRV) cap=$RD_TKO_CAPTURE"
"$BASE/env/bin/python" -u "$DRV" --task "$TASK" --selector "$SEL" --layout "$LAY" \
  --t "$TT" --L "$LTASK" --traj "$TRAJ" --mode restore --restore-objstate "$OBJ" \
  --restore-step "$STEP" --restore-max-lookback ${RD_TKO_MAXLB:-16} --server "$PORT" --out /mnt/public/hhx/Sim/v2/farm_r1124/tko \
  --headless --enable_cameras
echo "[one] EXIT=$?"
