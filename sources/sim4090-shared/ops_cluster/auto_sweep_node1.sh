#!/bin/bash
# Per-worker auto-sweep, table-driven (/opt/rd_home/worker_table.tsv).
# When a worker's own slots have pending==0 (all T), restart THAT worker with slots 0-7.
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/auto_sweep.log
TABLE=/opt/rd_home/worker_table.tsv
mkdir -p /opt/rd_home/logs
export RD_BATCH=${RD_BATCH:-4}
export RD_T_FILTER=${RD_T_FILTER:-}
pending(){ (cd "$ROOT" && python3 cell_queue.py --task "$1" --data-roots "$ROOT" --out-root "$ROOT" --slots "$2" --slot-n 8 ${RD_T_FILTER:+--t-filter "$RD_T_FILTER"} 2>/dev/null | wc -l); }
sweep_one(){
  local tag=$1 gpu=$2 task=$3 port=$4 log=$5
  echo "$(date +%H:%M:%S) SWEEP worker=$tag gpu$gpu $task:$port own slots empty -> SLOT_LIST=0..7" >> "$LOG"
  for p in $(pgrep -f "cluster_worker.sh ${gpu} ${task} ${port} " 2>/dev/null); do PG=$(ps -o pgid= -p "$p" 2>/dev/null|tr -d ' '); [ -n "$PG" ] && kill -9 -"$PG" 2>/dev/null; done
  sleep 2
  for p in $(ps -eo pid,args | awk '/[t]akeover_rollout.py/ {print $1}'); do
    tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q -- "--server ${port} " && kill -9 "$p" 2>/dev/null
  done
  sleep 1
  setsid nohup bash "$ROOT/ops_cluster/w_tk_node1.sh" "$gpu" "$task" "$port" "0,1,2,3,4,5,6,7" 8 > "/opt/rd_home/logs/$log" 2>&1 < /dev/null &
  sleep 2
  sed -i "s#^${tag}\t.*#${tag}\t${gpu}\t${task}\t${port}\t0,1,2,3,4,5,6,7\t${log}#" "$TABLE"
  date '+%Y-%m-%d %H:%M:%S' > "/opt/rd_home/swept_${tag}_${port}"
  echo "$(date +%H:%M:%S) SWEEP worker=$tag relaunched (sweep)" >> "$LOG"
}
if [ "${1:-}" = "--once" ]; then
  while IFS=$'\t' read -r tag gpu task port slots log; do
    [ -z "${tag:-}" ] && continue
    n=$(pending "$task" "$slots")
    printf "%s gpu=%s %s:%s slots=%-12s pending=%-4s swept=%s\n" "$tag" "$gpu" "$task" "$port" "$slots" "$n" "$([ -f "/opt/rd_home/swept_${tag}_${port}" ] && echo yes || echo no)"
  done < "$TABLE"
  exit 0
fi
while true; do
  snap=""
  while IFS=$'\t' read -r tag gpu task port slots log; do
    [ -z "${tag:-}" ] && continue
    n=$(pending "$task" "$slots")
    snap="$snap ${tag}=${n}"
    [ -f "/opt/rd_home/swept_${tag}_${port}" ] && continue
    [ "$n" -eq 0 ] && sweep_one "$tag" "$gpu" "$task" "$port" "$log"
  done < "$TABLE"
  echo "$(date +%H:%M:%S) per-worker pending:$snap" >> "$LOG"
  sleep 120
done
