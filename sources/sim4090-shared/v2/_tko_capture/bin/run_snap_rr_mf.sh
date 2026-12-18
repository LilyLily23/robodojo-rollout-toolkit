#!/bin/bash
# Snapshot-only re-render of one cell: restore from attempt1_objstate_takeover.npz
# (no per-step archive) -> replay the recorded suffix -> verdict + 3-cam mp4.
# usage: run_snap_rr.sh <gpu> <stem>
set -uo pipefail
gpu=${1:?}; stem=${2:?}
stage=/mnt/public/hhx/Sim/v2
base=/mnt/public/cwy/robodojo-x1pro
root=/mnt/public/hhx/Sim/projects/RoboDojo
snap=$stage/_tko_capture/out/snap_mf
out=$snap/$stem/out
mkdir -p "$out/logs"
read -r task L cells man <<< "$(python3 - "$stem" <<'PY'
import json,sys
j=[x for x in json.load(open("/mnt/public/hhx/Sim/v2/_tko_capture/out/snap_mf/jobs.json")) if x["stem"]==sys.argv[1]][0]
print(j["task"], j["L"], j["cells"], j["manifest"])
PY
)"
rt=/tmp/tko_snap_g${gpu}_$$
mkdir -p "$rt"/{cache,config,data}
export HOME=$rt XDG_CACHE_HOME=$rt/cache XDG_CONFIG_HOME=$rt/config XDG_DATA_HOME=$rt/data
export RD_ROOT=$root
export RD_KIT_ARGS="--/renderer/activeGpu=${gpu} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$base/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=6 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$gpu
export PYTHONPATH=$stage/_verdict_eval/fixed:$stage/takeover_wallx/scripts:$root:$root/XPolicyLab:$stage/takeover_restore/bin
export RD_OBS_SHRINK=1 RD_OBS_INTERVAL=1 RD_TKO_SKIP_DONE=0
export ROBODOJO_RUN_ID=snap_rrmf_${stem}_$$
cd "$rt"
exec "$base/env/bin/python" -u "$stage/_verdict_eval/fixed/rerender_arm4.py" \
  --task "$task" --L "$L" --cells-file "$cells" --mode restore \
  --rerender --rerender-manifest "$man" --refresh-surface --estimate-fluid-velocity --server 6099 \
  --out "$out" --headless --enable_cameras > "$out/logs/${stem}.log" 2>&1
