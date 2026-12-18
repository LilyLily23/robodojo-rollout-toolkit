#!/bin/bash
# one takeover lane with CAPTURE ON:  run_tko.sh <gpu> <port> <task> <L> <cells_file>
set -uo pipefail
GPU=${1:?}; PORT=${2:?}; TASK=${3:?}; LTASK=${4:?}; CELLS=${5:?}
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
SCR=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
RST=/mnt/public/hhx/Sim/v2/takeover_restore
OUTR=/mnt/public/hhx/Sim/v2/farm_r1124/tko
LOG=/mnt/public/hhx/Sim/v2/farm_r1124/logs
mkdir -p "$OUTR" "$LOG"
export RD_ROOT=$ROOT
export HOME=/tmp/rd_w_g${GPU}; mkdir -p "$HOME/.cache" "$HOME/.config" "$HOME/.local/share"
export XDG_CACHE_HOME=$HOME/.cache XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$ROOT:$ROOT/XPolicyLab:$SCR:$RST/bin:/mnt/public/hhx/Sim/v2/farm_r1124/ops/tko
export RD_OBS_SHRINK=1
export RD_TKO_SKIP_DONE=1
# ---- THE FLAG THAT SILENTLY FAILED LAST TIME ----
export RD_TKO_CAPTURE=1
export RD_TKO_CAPTURE_CHECK4=${RD_TKO_CAPTURE_CHECK4:-1}
echo "[r1124-tko $(date -Is)] START gpu=$GPU port=$PORT task=$TASK L=$LTASK cells=$CELLS RD_TKO_CAPTURE=$RD_TKO_CAPTURE"
env | grep -c RD_TKO_CAPTURE
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops/tko
DRV=${RD_TKO_DRIVER:-$OPS/takeover_restore_r1124.py}
echo "[r1124-tko] driver=$DRV"
setsid nohup "$BASE/env/bin/python" -u "$DRV" \
    --L "$LTASK" --task "$TASK" --cells-file "$CELLS" --server "$PORT" \
    --out "$OUTR" --headless --enable_cameras --claim --restore-max-lookback ${RD_TKO_MAXLB:-16} >> "$LOG/tko_${TASK}_g${GPU}_p${PORT}.log" 2>&1 < /dev/null &
echo "launched pid=$!"
