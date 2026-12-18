#!/bin/bash
# one farm worker lane:  launch_farm.sh <gpu> <port> <pass> <task> <selector> [extra layouts]
set -uo pipefail
GPU=${1:?}; PORT=${2:?}; PASS=${3:?}; TASK=${4:?}; SEL=${5:?}; EXTRA=${6:-}
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops
OUT=/mnt/public/hhx/Sim/v2/farm_r1124
LOG=$OUT/logs/farm_${PASS}_${TASK}_s${SEL}_g${GPU}.log
LAY=$(cat $OPS/queue/${PASS}__${TASK}__selector${SEL}.txt)
[ -n "$EXTRA" ] && LAY="$LAY,$EXTRA"
[ -n "${RD_LAYOUTS_OVERRIDE:-}" ] && LAY="$RD_LAYOUTS_OVERRIDE"
mkdir -p "$OUT/logs" "$HOME/.cache" "$HOME/.config" "$HOME/.local/share"
export RD_ROOT=$ROOT RD_OBS_SHRINK=1
export PYTHONPATH=$ROOT:$ROOT/XPolicyLab:$OPS
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=6 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export ROBODOJO_RUN_ID=farm_r1124_${PASS}_${TASK}_s${SEL}_$(date +%H%M%S)
export RD_FARM_MAX_UPTIME_S=${RD_FARM_MAX_UPTIME_S:-5400}
echo "[r1124-farm $(date -Is)] START gpu=$GPU port=$PORT pass=$PASS task=$TASK sel=$SEL n_layouts=$(echo $LAY | tr ',' '\n' | wc -l)"
setsid nohup "$BASE/env/bin/python" -u "$OPS/farm_rollout_r1124.py" \
  --task "$TASK" --selector "$SEL" --layouts "$LAY" --server "$PORT" \
  --out "$OUT/$PASS" --headless --enable_cameras --objstate --objstate-every 1 \
  > "$LOG" 2>&1 < /dev/null &
echo "launched pid=$! log=$LOG"
