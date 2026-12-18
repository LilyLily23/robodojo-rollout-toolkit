#!/bin/bash
# node1 farm queue (1 group: Pi_05 server on gpu6:6013; Isaac worker on gpu7)
# RD_FARM_RECORD=1 -> record/chunks.npz + record/obs/q*_cam_*.jpg (STAC/SampleDispersion + labeling UI)
# rotation: make_kong -> put_bottles_into_dustbin -> stack_bowls -> build_tower (all selector2 first), then selector0/1.
set -uo pipefail
GPU=${1:-7}; PORT=${2:-6013}
OUT=/mnt/public/hhx/Sim/v2/farm
B=/mnt/public/cwy/robodojo-x1pro
LOG=/opt/rd_home/logs/farm_queue.log
GRACE_S=${GRACE_S:-480}
mkdir -p /opt/rd_home/logs /opt/rd_media
H=/opt/rd_home/w_farm_g${GPU}; mkdir -p "$H"
export HOME=$H XDG_CACHE_HOME=$H/.cache XDG_CONFIG_HOME=$H/.config XDG_DATA_HOME=$H/.local/share
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
export RD_OBS_SHRINK=${RD_OBS_SHRINK:-2}
export RD_MEDIA_ROOT=${RD_MEDIA_ROOT:-/opt/rd_media}
export RD_FARM_RECORD=${RD_FARM_RECORD:-1}
export CUDA_VISIBLE_DEVICES=$GPU
ulimit -n 1048576 2>/dev/null || true
cd /mnt/public/hhx/Sim || exit 1
sync_meta() { ( cd "$OUT" && find . -type f \( -name episode.json -o -name traj.npz \) -exec cp --parents -f {} /mnt/public/hhx/Sim/v2/farm_sync/node1/ \; ) >> "$LOG" 2>&1; }
remaining() { python3 - "$1" "$2" "$3" <<PYEOF
import os,sys
task,sel,N=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
skipf=f"/opt/rd_home/farm_skip_{task}_s{sel}.txt"
skip=set(int(x) for x in open(skipf).read().split()) if os.path.exists(skipf) else set()
rem=[i for i in range(N) if i not in skip and not os.path.exists(f"/mnt/public/hhx/Sim/v2/farm/{task}/selector{sel}/layout{i}/episode.json")]
print(",".join(map(str,rem)))
PYEOF
}
mark_skip(){ echo "$3" >> "/opt/rd_home/farm_skip_$1_s$2.txt"; echo "$(date +%H:%M:%S) skip $1 s$2 layout$3" >> "$LOG"; }
ITEMS=("make_kong:2:65" "put_bottles_into_dustbin:2:55" "stack_bowls:2:85" "build_tower:2:55" "make_kong:0:65" "make_kong:1:65" "put_bottles_into_dustbin:0:55" "put_bottles_into_dustbin:1:55" "stack_bowls:0:85" "stack_bowls:1:85" "build_tower:0:55" "build_tower:1:55")
echo "=== QUEUE START $(date -Iseconds) gpu=$GPU port=$PORT record=${RD_FARM_RECORD} media_root=${RD_MEDIA_ROOT} ===" >> "$LOG"
for item in "${ITEMS[@]}"; do
  IFS=: read -r TASK SEL N <<< "$item"
  echo "=== item $TASK sel$SEL N=$N $(date +%H:%M:%S) ===" >> "$LOG"
  while true; do
    REM=$(remaining "$TASK" "$SEL" "$N")
    [ -z "$REM" ] && { echo "=== item DONE $TASK s$SEL $(date +%H:%M:%S) ===" >> "$LOG"; break; }
    QLOG=/opt/rd_home/logs/q_${TASK}_s${SEL}_$(date +%H%M%S).log
    echo "=== pass $TASK s$SEL remaining=$REM log=$QLOG $(date +%H:%M:%S) ===" >> "$LOG"
    "$B/env/bin/python" /mnt/public/hhx/Sim/farm_rollout.py --task "$TASK" --selector "$SEL" --layouts "$REM" \
        --server "$PORT" --out "$OUT" --headless --enable_cameras >> "$QLOG" 2>&1 &
    PID=$!
    EP0=$(find "$OUT/$TASK/selector$SEL" -name episode.json 2>/dev/null | wc -l)
    stale=0
    while kill -0 "$PID" 2>/dev/null; do
      sleep 30
      EP=$(find "$OUT/$TASK/selector$SEL" -name episode.json 2>/dev/null | wc -l)
      if [ "$EP" -gt "$EP0" ]; then EP0=$EP; stale=0; else stale=$((stale+30)); fi
      if [ "$stale" -ge "$GRACE_S" ]; then
        echo "=== WATCHDOG kill $TASK s$SEL stale=${stale}s $(date +%H:%M:%S) ===" >> "$LOG"
        PG=$(ps -o pgid= -p "$PID" 2>/dev/null | tr -d " "); [ -n "$PG" ] && kill -9 -"$PG" 2>/dev/null; kill -9 "$PID" 2>/dev/null
        FIRST=$(echo "$REM" | cut -d, -f1); mark_skip "$TASK" "$SEL" "$FIRST"
        break
      fi
    done
    wait "$PID" 2>/dev/null
    sync_meta
    echo "=== pass end $(date +%H:%M:%S) ===" >> "$LOG"
    sleep 5
  done
done
echo "=== QUEUE DONE $(date -Iseconds) ===" >> "$LOG"
