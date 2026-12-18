#!/bin/bash
# node2 per-worker auto-sweep (Lead rule 2026-10-29 09:00, mirrors cluster-isaac auto_sweep_node1.sh):
#   As soon as a worker's OWN slots have pending==0, restart THAT worker alone with
#   SLOT_LIST=0,1,...,7 so the idle GPU joins the global tail mop-up.
#   .claim on the shared disk is atomic per cell path => cross-worker/machine safe.
# node2 workers: sb45 gpu3/7211/slots4,5 | sb67 gpu4/7214/slots6,7
#                it4  gpu6/7212/slots4   | it6  gpu5/7212/slots6 | it57 gpu7/7213/slots5,7
# Usage: auto_sweep_node2.sh [--once]
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/auto_sweep_node2.log
MARK=/opt/rd_home
mkdir -p /opt/rd_home/logs
TAGS=(sb45 sb67 it4 it6 it57)
GPUS=(3 4 6 5 7)
TASKS=(stack_blocks stack_blocks insert_tubes insert_tubes insert_tubes)
PORTS=(7211 7214 7212 7212 7213)
SLOTS=("4,5" "6,7" "4" "6" "5,7")
LOGF=(w_tk_node2_sweep_sb45_g3_7211.log w_tk_node2_sweep_sb67_g4_7214.log w_tk_node2_sweep_it4_g6_7212.log w_tk_node2_sweep_it6_g5_7212.log w_tk_node2_sweep_it57_g7_7213.log)

pending(){ (cd "$ROOT" && python3 cell_queue.py --task "$1" --data-roots "$ROOT" --out-root "$ROOT" \
  --slots "$2" --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread 2>/dev/null | wc -l); }

# kill a worker tree by root pid/process-group, then clean its escaped (orphan) cell procs.
kill_worker(){
  local gpu=$1 task=$2 port=$3
  for p in $(pgrep -f "cluster_worker.sh ${gpu} ${task} ${port} " 2>/dev/null); do
    PG=$(ps -o pgid= -p "$p" 2>/dev/null | tr -d ' ')
    [ -n "${PG:-}" ] && kill -9 -"$PG" 2>/dev/null
    echo "  killed worker root=$p pgid=${PG:-?}" >> "$LOG"
  done
  sleep 3
  # escaped cells (no live cluster_worker.sh ancestor) for this task+port
  for p in $(pgrep -f "takeover_rollout.py --task ${task}" 2>/dev/null); do
    cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null || true)
    case "$cmd" in *"--server ${port} "*) ;; *) continue ;; esac
    q=$p; live=0
    for _ in 1 2 3 4 5 6 7; do
      q=$(ps -o ppid= -p "$q" 2>/dev/null | tr -d ' ')
      [ -z "$q" ] && break
      [ "$q" = "1" ] && break
      c=$(tr '\0' ' ' < /proc/$q/cmdline 2>/dev/null || true)
      case "$c" in *cluster_worker.sh*) live=1; break ;; esac
    done
    if [ "$live" = "0" ]; then
      PG=$(ps -o pgid= -p "$p" 2>/dev/null | tr -d ' ')
      [ -n "${PG:-}" ] && kill -9 -"$PG" 2>/dev/null
      echo "  killed escaped cell pid=$p pgid=${PG:-?} (task=$task port=$port)" >> "$LOG"
    fi
  done
  sleep 1
}

sweep_one(){
  local i=$1 tag=${TAGS[$1]} gpu=${GPUS[$1]} task=${TASKS[$1]} port=${PORTS[$1]} slots=${SLOTS[$1]}
  echo "$(date +%H:%M:%S) SWEEP $tag (gpu$gpu $task:$port slots=$slots) own-pending=0 -> SLOT_LIST=0..7" >> "$LOG"
  kill_worker "$gpu" "$task" "$port"
  bash "$ROOT/ops_cluster/purge_kit_state.sh"
  # NOTE: pin single-cell mode (RD_BATCH=1) until the batch grayscale is approved fleet-wide;
  # post-grayscale start the daemon with RD_BATCH_SWEEP=4 to sweep in batch mode.
  RD_BATCH=${RD_BATCH_SWEEP:-1} setsid nohup bash "$ROOT/ops_cluster/w_tk_node2.sh" "$gpu" "$task" "$port" "0,1,2,3,4,5,6,7" 8 \
    > "/opt/rd_home/logs/${LOGF[$i]}" 2>&1 < /dev/null &
  sleep 2
  date '+%Y-%m-%d %H:%M:%S' > "$MARK/swept_node2_${tag}"
  echo "$(date +%H:%M:%S) SWEEP $tag relaunched with SLOT_LIST=0..7 RD_BATCH=${RD_BATCH_SWEEP:-1}" >> "$LOG"
}

if [ "${1:-}" = "--once" ]; then
  for i in "${!TAGS[@]}"; do
    n=$(pending "${TASKS[$i]}" "${SLOTS[$i]}")
    printf "%-5s gpu=%s task=%-12s port=%s slots=%-4s pending=%-4s swept=%s\n" \
      "${TAGS[$i]}" "${GPUS[$i]}" "${TASKS[$i]}" "${PORTS[$i]}" "${SLOTS[$i]}" "$n" \
      "$([ -f "$MARK/swept_node2_${TAGS[$i]}" ] && echo yes || echo no)"
  done
  echo "GLOBAL pending: stack_blocks=$(pending stack_blocks 0,1,2,3,4,5,6,7)  insert_tubes=$(pending insert_tubes 0,1,2,3,4,5,6,7)"
  exit 0
fi

exec 9>/opt/rd_home/auto_sweep_node2.lock
flock -n 9 || { echo "already running"; exit 1; }
echo "=== auto_sweep_node2 start $(date '+%F %T') ===" >> "$LOG"
while true; do
  for i in "${!TAGS[@]}"; do
    tag=${TAGS[$i]}
    [ -f "$MARK/swept_node2_${tag}" ] && continue
    n=$(pending "${TASKS[$i]}" "${SLOTS[$i]}")
    if [ "$n" -eq 0 ]; then sweep_one "$i"; fi
  done
  sleep 120
done
