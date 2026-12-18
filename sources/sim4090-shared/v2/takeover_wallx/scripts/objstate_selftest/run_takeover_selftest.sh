#!/bin/bash
set -uo pipefail
GPU=${1:-0}; EXTRA=${2:-0}; TAG=${3:-st}
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
SCR=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
ST=$SCR/objstate_selftest
OBJROOT=${OBJROOT:-/opt/rd_home/loc/objstate_pilot}
CELLS=${CELLS:-/opt/rd_home/loc/cells_objstate/pilot_mk0.txt}
export RD_ROOT=$ROOT
export HOME=/tmp/rd_selftest_$$; mkdir -p "$HOME"
export XDG_CACHE_HOME=$HOME/.cache XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$ROOT:$ROOT/XPolicyLab:$SCR:$ST
export RD_BOOT_WATCHDOG_S=900
export RD_TKO_RESTORE_ONLY=1 RD_TKO_EXTRA_RESETS=$EXTRA
OUT=/tmp/tko_selftest_${TAG}_$(hostname)
FRAMES=/tmp/frames_selftest_${TAG}_$(hostname)
rm -rf "$OUT" "$FRAMES"; mkdir -p "$OUT"
echo "TKO_SELFTEST start host=$(hostname) gpu=$GPU extra_resets=$EXTRA objroot=$OBJROOT cells=$CELLS $(date +%H:%M:%S)"
"$BASE/env/bin/python" -u "$ST/takeover_wallx.py" --task make_kong --L 600 --server 6020 \
  --cells-file "$CELLS" --restore-objstate-dir "$OBJROOT" --restore-settle 0 --restore-warmup 8 \
  --out "$OUT" --dump-frames "$FRAMES" --headless --enable_cameras 2>&1 | grep -E "^\[tko\]|^\[objstate\]|Traceback|Error|CELLEND|CELLFAIL|BATCH SUMMARY|restore row|diagnostic" | tail -25
echo "TKO_SELFTEST done host=$(hostname) extra_resets=$EXTRA rc=$? frames=$(ls $FRAMES/*/*/ 2>/dev/null | wc -l) $(date +%H:%M:%S)"
