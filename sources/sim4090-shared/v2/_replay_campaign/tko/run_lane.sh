#!/bin/bash
# One lane = one pinned GPU. Pulls cells from a queue file, claims each cell on the
# shared filesystem (so node1 and node2 never duplicate work), gates on free GPU
# memory before every cell, and records wall time per cell.
#
# usage: run_lane.sh <host_label> <gpu_index> <queue.tsv> <outroot> [flags...]
set -uo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
host=${1:?host}; gpu=${2:?gpu}; q=${3:?queue}; out=${4:?outroot}; shift 4
flags=("$@")
gate=${GATE_MIB:-9500}
claims=$out/claims
logdir=$out/logs
mkdir -p "$out" "$claims" "$logdir"
lane_log=$logdir/lane_g${gpu}.log
echo "$(date -Is) LANE_START host=$host gpu=$gpu queue=$q flags=${flags[*]:-none}" >> "$lane_log"

run_cell() {
  local cell=$1 stem claim t0 t1 rc free ok attempt
  stem=$(echo "$cell" | tr '/' '_')
  if [ -f "$out/$cell/rerender.json" ]; then
    echo "$(date -Is) SKIP_DONE $cell" >> "$lane_log"; return 0
  fi
  claim="$claims/$stem"
  if ! mkdir "$claim" 2>/dev/null; then
    if [ -f "$claim/ts" ] && [ -n "$(find "$claim/ts" -mmin +40 2>/dev/null)" ]; then
      rm -rf "$claim"; mkdir "$claim" 2>/dev/null || return 0
    else
      echo "$(date -Is) SKIP_CLAIMED $cell" >> "$lane_log"; return 0
    fi
  fi
  date -Is > "$claim/ts"; echo "host=$host gpu=$gpu pid=$$" > "$claim/owner"
  ok=0
  for attempt in $(seq 1 240); do
    free=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
           | awk -F, -v g="$gpu" '($1+0)==g{print $2+0}')
    if [ -n "${free:-}" ] && [ "$free" -ge "$gate" ]; then ok=1; break; fi
    echo "$(date -Is) WAIT_GPU gpu=$gpu free=${free:-?}<$gate try=$attempt $cell" >> "$lane_log"
    sleep 30
  done
  if [ "$ok" -ne 1 ]; then
    echo "$(date -Is) GIVEUP_GPU gpu=$gpu $cell" >> "$lane_log"; rm -rf "$claim"; return 0
  fi
  t0=$(date +%s)
  ARM4_RUNTIME_DIR=/tmp/arm4_ve_g${gpu} timeout -k 30 2400 \
    python3 "$here/rerender_cells.py" --gpu "$gpu" --out "$out" "${flags[@]}" "$cell" \
    > "$logdir/${stem}.log" 2>&1
  rc=$?
  t1=$(date +%s)
  if [ -f "$out/$cell/rerender.json" ]; then
    echo "$(date -Is) DONE gpu=$gpu rc=$rc wall=$((t1-t0))s $cell" >> "$lane_log"
  else
    echo "$(date -Is) FAIL gpu=$gpu rc=$rc wall=$((t1-t0))s $cell" >> "$lane_log"
  fi
  rm -rf "$claim"
}

for round in 1 2 3; do
  echo "$(date -Is) ROUND $round start gpu=$gpu" >> "$lane_log"
  while IFS= read -r cell; do
    [ -z "${cell:-}" ] && continue
    case "$cell" in \#*) continue;; esac
    run_cell "$cell"
  done < "$q"
  # stop early when every cell in this queue has a result
  missing=0
  while IFS= read -r cell; do
    [ -z "${cell:-}" ] && continue
    case "$cell" in \#*) continue;; esac
    [ -f "$out/$cell/rerender.json" ] || missing=$((missing+1))
  done < "$q"
  echo "$(date -Is) ROUND $round end gpu=$gpu missing=$missing" >> "$lane_log"
  [ "$missing" -eq 0 ] && break
done
echo "$(date -Is) LANE_END host=$host gpu=$gpu" >> "$lane_log"
