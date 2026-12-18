#!/bin/bash
# run_restore.sh <gpu> <port> <cells_file> [extra driver args...]
#
# One Isaac worker for the approach-A restore pipeline.  Modelled on the b3
# worker recipe (same Kit/GPU pinning) with two differences:
#   * RD_RESTORE_MODE=drift -> RD_TKO_DRIFT_ONLY=1, i.e. restore + re-warm +
#     measure drift and exit.  Needs NO policy server, so the physics canary can
#     run before any WallX server exists.
#   * the driver lives in .../takeover_restore/bin, which is also on PYTHONPATH
#     so `import restore_a` resolves.
set -uo pipefail
GPU=${1:?gpu}; PORT=${2:?port}; CELLS=${3:?cells file}; shift 3
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
SCR=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
RST=/mnt/public/hhx/Sim/v2/takeover_restore
LOG=$RST/logs
mkdir -p "$RST/out" "$RST/drift" "$LOG"

export RD_ROOT=$ROOT
export HOME=/tmp/rd_restore_home_g${GPU}; mkdir -p "$HOME/.cache" "$HOME/.config" "$HOME/.local/share"
export XDG_CACHE_HOME=$HOME/.cache XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$ROOT:$ROOT/XPolicyLab:$SCR:$RST/bin
export RD_OBS_SHRINK=1
export RD_TKO_SKIP_DONE=0
export ROBODOJO_RUN_ID=rst_g${GPU}_p${PORT}_$(date +%Y%m%d_%H%M%S)_$$

if [ "${RD_RESTORE_MODE:-}" = "drift" ]; then
  export RD_TKO_DRIFT_ONLY=1
fi

echo "[restore $(date -Is)] START node=$(hostname) gpu=$GPU port=$PORT cells=$CELLS mode=${RD_RESTORE_MODE:-full} extra=$*"
exec "$BASE/env/bin/python" -u "$RST/bin/takeover_restore.py" \
    --L "${RD_L:?RD_L required}" --task "${RD_TASK:?RD_TASK required}" \
    --cells-file "$CELLS" --server "$PORT" --out "${RD_OUT:-$RST/out}" \
    --headless --enable_cameras "$@"
