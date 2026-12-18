#!/bin/bash
# single-cell snapshot-only re-render (batch mode of these drivers dies silently in this env).
# run_snap_one.sh <gpu> <task> <selector> <layout> <t> <L> <snap_npz> <suffix_npz> <switch_step> <outdir>
set -uo pipefail
GPU=${1:?}; TASK=${2:?}; SEL=${3:?}; LAY=${4:?}; TT=${5:?}; LTASK=${6:?}
SNAP=${7:?}; SUF=${8:?}; SW=${9:?}; OUT=${10:?}; TRAJ=${11:?}; MAN=${12:?}
STAGE=/mnt/public/hhx/Sim/v2
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
mkdir -p "$OUT/logs"
rt=/tmp/snaponce_g${GPU}_$$
mkdir -p "$rt"/{cache,config,data}
export HOME=$rt XDG_CACHE_HOME=$rt/cache XDG_CONFIG_HOME=$rt/config XDG_DATA_HOME=$rt/data
export RD_ROOT=$ROOT
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=6 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$STAGE/_verdict_eval/fixed:$STAGE/takeover_wallx/scripts:$ROOT:$ROOT/XPolicyLab:$STAGE/takeover_restore/bin
export RD_OBS_SHRINK=1 RD_OBS_INTERVAL=1 RD_TKO_SKIP_DONE=0
export ROBODOJO_RUN_ID=snapone_${TASK}_s${SEL}_l${LAY}_$$
cd "$rt"
echo "[snapone $(date -Is)] gpu=$GPU $TASK s$SEL l$LAY t=$TT switch=$SW"
"$BASE/env/bin/python" -u "$STAGE/_verdict_eval/fixed/rerender_arm4.py" \
  --task "$TASK" --selector "$SEL" --layout "$LAY" --t "$TT" --L "$LTASK" \
  --mode restore --traj "$TRAJ" --restore-objstate "$SNAP" --restore-step "$SW" --restore-max-lookback 16 \
  --rerender --rerender-manifest "$MAN" --rerender-suffix-npz "$SUF" --rerender-objstate "$SNAP" \
  --refresh-surface --estimate-fluid-velocity --server 6099 \
  --out "$OUT" --headless --enable_cameras
echo "[snapone] EXIT=$?"
