#!/bin/bash
# run_worker_vpp2.sh <gpu> <port> <task> <L_task> <cells_file> <out_route>
# Isaac (node1, 4090) worker driving the restore+anchor takeover against the
# VPP2 policy server on the A100, reached through an ssh -L tunnel on 127.0.0.1.
set -uo pipefail
GPU=${1:?gpu}; PORT=${2:?port}; TASK=${3:?task}; LTASK=${4:?L}
CELLS=${5:?cells}; OUTR=${6:?out_route}
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
SCR=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
RST=/mnt/public/hhx/Sim/v2/takeover_restore
DRV=/mnt/public/hhx/Sim/v2/takeover_vpp2/bin
LOG=/mnt/public/hhx/Sim/v2/takeover_vpp2/logs
mkdir -p "$OUTR" "$LOG"
export RD_ROOT=$ROOT
export HOME=/tmp/rd_v_g${GPU}; mkdir -p "$HOME/.cache" "$HOME/.config" "$HOME/.local/share"
export XDG_CACHE_HOME=$HOME/.cache XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$ROOT:$ROOT/XPolicyLab:$SCR:$RST/bin:$DRV
# transport: the A100 link is ~6 MB/s; VPP2 resizes to a 240x416 composite anyway,
# so halving each camera side cuts upload 3.6x for a mean 0.55 % action delta (A/B, this run).
export RD_OBS_SHRINK=${RD_OBS_SHRINK:-2}
export RD_MEDIA_ROOT=/tmp/rd_media_g${GPU}
mkdir -p "$RD_MEDIA_ROOT"
export RD_TKO_SKIP_DONE=1
export RD_TKO_DEPLOY=XPolicyLab.policy.VPP2.deploy
export RD_TKO_EXPERT=VPP2
export ROBODOJO_RUN_ID=vpp2_g${GPU}_p${PORT}_$(date +%Y%m%d_%H%M%S)_$$
export RD_TASK=$TASK RD_L=$LTASK
echo "[vpp2-worker $(date -Is)] START gpu=$GPU port=$PORT task=$TASK L=$LTASK cells=$CELLS out=$OUTR shrink=$RD_OBS_SHRINK"
exec "$BASE/env/bin/python" -u "$DRV/takeover_restore_vpp2.py" \
    --L "$LTASK" --task "$TASK" --cells-file "$CELLS" --server "$PORT" \
    --out "$OUTR" --headless --enable_cameras --claim
