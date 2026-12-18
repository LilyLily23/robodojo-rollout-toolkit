#!/bin/bash
# Env-patch self-test for the two 2026-11-06 fixes in projects/RoboDojo:
#   A) env/camera_manager/capture/tiled_capture_manager.py  (render-product leak)
#      pre-patch: every `env.reset()` after the first brightened the frame by ~+20.6 grey
#   B) env/scene_manager/scene_manager.py                   (room leak, "Rooms" plural)
#      pre-patch: every `env.reset()` stacked another visible room (~+5.6 grey)
#
# Usage:  bash run_selftest.sh <gpu>            # A + B  (~5-6 min per node)
#         FAST=1 bash run_selftest.sh <gpu>     # A only (~2-3 min per node)
#
# PASS means: A_max_delta <= 0.10 grey and B deltas <= 2.0 / 2.5 grey.
# Pre-patch reference numbers on the same probes: A = +20.98, B(reset2) = +20.6,
# B(reset3) = +13.6 -- so a broken env fails by a wide margin, never marginally.
# A PASS/FAIL line is printed at the end: search the log for "SELFTEST_RESULT".
set -uo pipefail
GPU=${1:-0}
FAST=${FAST:-0}
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
SCR=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
ST=$SCR/objstate_selftest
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

HOST=$(hostname)
OUT=/tmp/objstate_selftest_${HOST}_$$
mkdir -p "$OUT"
echo "SELFTEST START host=$HOST gpu=$GPU fast=$FAST out=$OUT time=$(date +%H:%M:%S)"

A_LOG=$OUT/probe_a.log
"$BASE/env/bin/python" -u "$ST/probe_capture_reset.py" --task insert_tubes --selector 0 --layout 10 \
    --out "$OUT" --headless --enable_cameras > "$A_LOG" 2>&1
grep -E "^\[cr\]" "$A_LOG" | tail -8
A_MAX=$(grep -oE 'delta vs reset1 = [-+][0-9.]+' "$A_LOG" | awk '{print $NF}' | tr -d '+' \
        | awk '{v=$1<0?-$1:$1; if (v>m) m=v} END {printf "%.4f", (m=="" ? 99 : m)}')
echo "SELFTEST_A host=$HOST max_delta=$A_MAX"

if [ "$FAST" = "1" ]; then
    B_D2="skipped"; B_D3="skipped"; B_OK=1
else
    B_LOG=$OUT/probe_b.log
    "$BASE/env/bin/python" -u "$ST/probe_reset2.py" --task insert_tubes --selector 0 --layout 10 \
        --n-idle-renders 5 --out "$OUT" --headless --enable_cameras > "$B_LOG" 2>&1
    grep -E "^\[r2\] (A_reset1|C_reset2|E_reset3|delta)" "$B_LOG" | tail -8
    B_D2=$(grep -oE 'delta reset2 - reset1 = [-+][0-9.]+' "$B_LOG" | awk '{print $NF}' | tr -d '+' | tail -1)
    B_D3=$(grep -oE 'delta reset3 - reset1 = [-+][0-9.]+' "$B_LOG" | awk '{print $NF}' | tr -d '+' | tail -1)
    B_D2=${B_D2:-99}; B_D3=${B_D3:-99}
    B_OK=1
    awk -v a="$B_D2" 'BEGIN{exit !((a<0?-a:a)<=2.0)}' || B_OK=0
    awk -v a="$B_D3" 'BEGIN{exit !((a<0?-a:a)<=2.5)}' || B_OK=0
    echo "SELFTEST_B host=$HOST delta2=$B_D2 delta3=$B_D3"
fi

A_OK=1
awk -v a="$A_MAX" 'BEGIN{exit !((a<0?-a:a)<=0.10)}' || A_OK=0
VERDICT=PASS
if [ "$A_OK" != "1" ] || [ "$B_OK" != "1" ]; then VERDICT=FAIL; fi
echo "SELFTEST_RESULT host=$HOST A_max_delta=$A_MAX A_PASS=$A_OK B_delta2=$B_D2 B_delta3=$B_D3 B_PASS=$B_OK => $VERDICT"
if [ "$VERDICT" = "FAIL" ]; then
    echo "SELFTEST_HINT: check projects/RoboDojo/env/camera_manager/capture/tiled_capture_manager.py (patch A)"
    echo "SELFTEST_HINT: check projects/RoboDojo/env/scene_manager/scene_manager.py delete_fixture_prims (patch B)"
    echo "SELFTEST_HINT: rollback files from *.bak_* next to them and rerun"
fi
echo "SELFTEST ARTEFACTS: $OUT (pictures: $OUT/capreset_insert_tubes, $OUT/reset2_insert_tubes_s0_l10)"
