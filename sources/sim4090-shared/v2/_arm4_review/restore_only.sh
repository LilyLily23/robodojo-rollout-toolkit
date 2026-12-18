#!/bin/bash
set -euo pipefail
gpu=${1:?gpu}
cells=${2:?cells}
manifest=${3:?manifest}
out=${4:?out}
task=${5:?task}
length=${6:?length}
shift 6
stage=/mnt/public/hhx/Sim/v2
base=/mnt/public/cwy/robodojo-x1pro
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
arm4_config=${ARM4_RUNTIME_DIR:-/tmp/arm4_review_cache_${gpu}}
mkdir -p "$arm4_config"/{cache,config,data} "$out"
export XDG_CACHE_HOME=$arm4_config/cache XDG_CONFIG_HOME=$arm4_config/config XDG_DATA_HOME=$arm4_config/data
export RD_KIT_ARGS="--/renderer/activeGpu=${gpu} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$base/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$gpu
export PYTHONPATH=$here:$stage/takeover_wallx/scripts:$RD_ROOT:$RD_ROOT/XPolicyLab:$stage/takeover_restore/bin
export RD_OBS_SHRINK=1 RD_TKO_SKIP_DONE=0
export ROBODOJO_RUN_ID=arm4_review_g${gpu}_$(date +%Y%m%d_%H%M%S)_$$
cd "$arm4_config"
export RD_TKO_RESTORE_ONLY=1
export PYTHONPATH="$here/production/takeover_wallx/scripts:$PYTHONPATH"
exec "$base/env/bin/python" -u "$here/production/takeover_restore/bin/takeover_restore.py" \
  --L "$length" --task "$task" --cells-file "$cells" --server 6080 \
  --out "$out" --mode restore --headless --enable_cameras --dump-frames "$out/frames" "$@"
