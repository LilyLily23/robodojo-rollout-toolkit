#!/bin/bash
# snapshot-only re-render of one r1124 cell: restore from attempt<N>_objstate_takeover.npz only
# (no per-step archive), replay the recorded suffix, FXAA, 3-cam mp4 + real verdict.
# usage: run_snap_rr_r1124.sh <gpu> <stem> <outroot>
set -uo pipefail
GPU=${1:?}; STEM=${2:?}; ROOT_OUT=${3:?}
STAGE=/mnt/public/hhx/Sim/v2
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
JOBS=$ROOT_OUT/jobs/jobs.json
out=$ROOT_OUT/$STEM/out
mkdir -p "$out/logs"
read -r task L cells man <<< "$(python3 - "$STEM" "$JOBS" <<'PY'
import json,sys
j=[x for x in json.load(open(sys.argv[2])) if x["stem"]==sys.argv[1]][0]
print(j["task"], j["L"], j["cells"], j["manifest"])
PY
)"
rt=/tmp/tko_snap_g${GPU}_$$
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
export ROBODOJO_RUN_ID=snap_rr1124_${STEM}_$$
cd "$rt"
echo "[snaprr $(date -Is)] gpu=$GPU stem=$STEM task=$task L=$L"
"$BASE/env/bin/python" -u "$STAGE/_verdict_eval/fixed/rerender_arm4.py" \
  --task "$task" --L "$L" --cells-file "$cells" --mode restore \
  --rerender --rerender-manifest "$man" --refresh-surface --estimate-fluid-velocity --server 6099 \
  --out "$out" --headless --enable_cameras
echo "[snaprr] EXIT=$?"
