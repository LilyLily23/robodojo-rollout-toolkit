#!/bin/bash
# One takeover-capture cell: restore -> snapshot_takeover -> §4 checks -> exit.
# usage: run_capture.sh <gpu> <task> <selector> <layout> <t> <switch_step> <L> <pass> <tag>
set -uo pipefail
gpu=${1:?}; task=${2:?}; sel=${3:?}; lay=${4:?}; tt=${5:?}; sw=${6:?}; L=${7:?}; pass=${8:?}; tag=${9:?}
stage=/mnt/public/hhx/Sim/v2
base=/mnt/public/cwy/robodojo-x1pro
drv=$stage/takeover_restore/bin/takeover_restore.py
root=/mnt/public/hhx/Sim/projects/RoboDojo
case "$pass" in clean1) fp=farm_clean_r1;; clean2) fp=farm_clean_r2;; *) fp=farm_${pass};; esac
farm=$stage/$fp/${task}/selector${sel}/layout${lay}
out=${RD_TKO_MF_OUT:-$stage/_tko_capture/out/cap_mf}
mkdir -p "$out"
mkdir -p "$out/logs"
rt=/tmp/tko_capmf_g${gpu}_$$
mkdir -p "$rt"/{cache,config,data}
export HOME=$rt XDG_CACHE_HOME=$rt/cache XDG_CONFIG_HOME=$rt/config XDG_DATA_HOME=$rt/data
export RD_ROOT=$root
export RD_KIT_ARGS="--/renderer/activeGpu=${gpu} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$base/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=6 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$gpu
export PYTHONPATH=$stage/takeover_wallx/scripts:$root:$root/XPolicyLab:$stage/takeover_restore/bin
export RD_OBS_SHRINK=1 RD_OBS_INTERVAL=1
export RD_TKO_RESTORE_ONLY=1 RD_TKO_CAPTURE=1 RD_TKO_CAPTURE_CHECK4=1 RD_TKO_WARM_CONVERGE=1
export ROBODOJO_RUN_ID=tko_capmf_${tag}_$(date +%Y%m%d_%H%M%S)_$$
cd "$rt"
exec "$base/env/bin/python" -u "$drv" --task "$task" --selector "$sel" --layout "$lay" \
  --t "$tt" --L "$L" --traj "$farm/traj.npz" --server 6099 \
  --mode restore --restore-objstate "$farm/objstate.npz" --restore-step "$sw" \
  --restore-pre "${RD_TKO_MF_PRE:-16}" --restore-anchor-mode "${RD_TKO_MF_MODE:-static}" --restore-settle 0 \
  --out "$out" --headless --enable_cameras > "$out/logs/${tag}.log" 2>&1
