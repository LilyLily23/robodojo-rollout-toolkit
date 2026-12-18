#!/bin/bash
# Single-cell farm lane for r1124 (one process per cell -> sidesteps the Carb
# recursive-mutex assert that killed long-lived farm processes every ~27 min).
#
# farm_lane.sh <gpu> <port> <tag> [max_cells] [min_free_mib]
#
# Claims cells from <root>/queue/pending/*.cell by atomic mv into queue/claimed,
# gates on free VRAM immediately before each launch, runs the producer for ONE
# layout, records wall time in logs/timing_<tag>.tsv.
set -uo pipefail
GPU=${1:?gpu}; PORT=${2:?port}; TAG=${3:?tag}; MAXC=${4:-9999}; MINFREE=${5:-9500}
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
OUT=/mnt/public/hhx/Sim/v2/farm_r1124
OPS=$OUT/ops
PEND=$OUT/queue/pending
CLAIM=$OUT/queue/claimed
LOG=$OUT/logs
mkdir -p "$LOG" "$CLAIM" "$HOME/.cache" "$HOME/.config" "$HOME/.local/share"
export RD_ROOT=$ROOT RD_OBS_SHRINK=1
export PYTHONPATH=$ROOT:$ROOT/XPolicyLab:$OPS
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=6 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_FARM_MAX_UPTIME_S=0
export ROBODOJO_RUN_ID=farmcell_r1124_${TAG}_$(date +%H%M%S)
LOGF=$LOG/lane_${TAG}_g${GPU}.log
TIM=$LOG/timing_${TAG}.tsv
: > "$TIM"
echo "[lane $(date -Is)] START tag=$TAG gpu=$GPU port=$PORT max=$MAXC minfree=$MINFREE" >> "$LOGF"
n=0; nok=0; nfail=0; empty=0
while :; do
  cell=""
  for f in "$PEND"/*.cell; do
    [ -e "$f" ] || break
    dst="$CLAIM/$(basename "$f").$TAG"
    if mv "$f" "$dst" 2>/dev/null; then cell="$dst"; break; fi
  done
  if [ -z "$cell" ]; then
    empty=$((empty+1))
    if [ "$empty" -ge 5 ]; then echo "[lane $(date -Is)] queue empty -> exit n=$n" >> "$LOGF"; break; fi
    echo "[lane $(date -Is)] queue empty (transient $empty/5) -> retry in 20s" >> "$LOGF"
    sleep 20; continue
  fi
  empty=0
  n=$((n+1))
  if [ "$n" -gt "$MAXC" ]; then echo "[lane] max reached"; break; fi
  IFS=$'\t' read -r PASS TASK SEL LAY < "$cell"
  d="$OUT/$PASS/$TASK/selector$SEL/layout$LAY"
  if [ -f "$d/episode.json" ]; then
    echo "[lane $(date -Is)] SKIP already-done $PASS $TASK s$SEL l$LAY" >> "$LOGF"
    rm -f "$cell"; continue
  fi
  ok=0; FREE=0
  for _ in $(seq 1 180); do
    FREE=$(nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    if [ -n "${FREE:-}" ] && [ "$FREE" -ge "$MINFREE" ]; then ok=1; break; fi
    sleep 10
  done
  if [ "$ok" != 1 ]; then
    echo "[lane $(date -Is)] GATE-FAIL gpu$GPU free=${FREE}MiB $PASS $TASK s$SEL l$LAY -> requeue" >> "$LOGF"
    mv "$cell" "$PEND/retry_$(basename "$cell" | sed "s/\.$TAG$//")_$RANDOM.cell" 2>/dev/null || true
    sleep 30; continue
  fi
  echo "[lane $(date -Is)] CELL $n $PASS $TASK s$SEL l$LAY free=${FREE}MiB" >> "$LOGF"
  t0=$(date +%s)
  timeout 1500 "$BASE/env/bin/python" -u "$OPS/farm_rollout_r1124.py" \
    --task "$TASK" --selector "$SEL" --layouts "$LAY" --server "$PORT" \
    --out "$OUT/$PASS" --headless --enable_cameras --objstate --objstate-every 1 >> "$LOGF" 2>&1
  rc=$?
  t1=$(date +%s); dt=$((t1-t0))
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$PASS" "$TASK" "$SEL" "$LAY" "$rc" "$dt" "$(date -Is)" >> "$TIM"
  if [ -f "$d/episode.json" ]; then nok=$((nok+1)); else nfail=$((nfail+1)); fi
  echo "[lane $(date -Is)] CELLDONE $n rc=$rc dt=${dt}s ok=$nok fail=$nfail" >> "$LOGF"
  rm -f "$cell"
done
echo "[lane $(date -Is)] DONE n=$n ok=$nok fail=$nfail" >> "$LOGF"
