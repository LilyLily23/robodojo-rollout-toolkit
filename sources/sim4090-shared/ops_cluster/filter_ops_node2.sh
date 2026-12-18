#!/bin/bash
# node2 filter-mode ops daemon: sb->it conversion after sb tail drained + long trend log.
# Lead 12:00: sb workers -> insert_tubes (filter 0.5,0.7,0.9) via 7216->6022 / 7217->6024 once sb tail=0.
set -uo pipefail
G=/mnt/public/hhx/Sim
OPS=$G/ops_cluster
LOG=/opt/rd_home/logs/filter_trend.log
mkdir -p /opt/rd_home/logs
pending_n(){ (cd "$G" && python3 cell_queue.py --task "$1" --data-roots "$G" --out-root "$G" --slots "$2" --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread --t-filter "$3" 2>/dev/null | wc -l); }
pending_t(){ (cd "$G" && python3 cell_queue.py --task "$1" --data-roots "$G" --out-root "$G" --slots "$2" --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread --t-filter "$3" 2>/dev/null | awk -F"\t" '{print $3}' | sort | uniq -c | tr "\n" " "); }
success_count(){ local tot=0 suc=0 f s; for f in "$G"/takeover/$1/selector*/layout*/t$2/best_of_3.json; do [ -f "$f" ] || continue; tot=$((tot+1)); s=$(python3 -c "import json,sys;print(1 if json.load(open(sys.argv[1])).get('success') else 0)" "$f" 2>/dev/null || echo 0); suc=$((suc+s)); done; echo "$tot:$suc"; }
convert_sb(){
  local tag=$1 gpu=$2 slots=$3 port=$4
  [ -f "/opt/rd_home/conv_node2_$tag" ] && return 0
  local pn; pn=$(pending_n stack_blocks "$slots" "0.9")   # only sb t0.9 is S4-binding; sb t0.7 can be deferred
  [ "${pn:-0}" -ne 0 ] && return 0
  echo "[$(date +%H:%M:%S)] CONVERT $tag sb->it gpu$gpu slots=$slots -> port $port (sb tail drained)" >> "$LOG"
  for pid in $(ps -eo pid,args | grep "cluster_worker.sh $gpu stack_blocks" | grep -v grep | awk '{print $1}'); do bash "$OPS/kill_worker_tree.sh" "$pid" "" | tail -1; done
  sleep 2
  bash "$OPS/purge_kit_state.sh"
  setsid nohup bash "$OPS/w_tk_node2.sh" "$gpu" insert_tubes "$port" "0,1,2,3,4,5,6,7" 8 > "/opt/rd_home/logs/w_tk_conv_${tag}_p${port}.log" 2>&1 < /dev/null &
  date '+%F %T' > "/opt/rd_home/conv_node2_$tag"
  echo "[$(date +%H:%M:%S)] CONVERT $tag relaunched as insert_tubes" >> "$LOG"
}
i=0
while true; do
  i=$((i+1))
  convert_sb sb45 3 "4,5" 7216
  convert_sb sb67 4 "6,7" 7217
  if [ $((i % 5)) -eq 0 ]; then
    {
    echo "=== $(date '+%F %T') ==="
    echo "pending it_union(0-7): $(pending_t insert_tubes 0,1,2,3,4,5,6,7 0.5,0.7,0.9)"
    echo "pending sb_union(0-7): $(pending_t stack_blocks 0,1,2,3,4,5,6,7 0.7,0.9)"
    echo "success it0.5=$(success_count insert_tubes 0.5) it0.7=$(success_count insert_tubes 0.7) it0.9=$(success_count insert_tubes 0.9) sb0.9=$(success_count stack_blocks 0.9)"
    echo "faults strike_poison=$(grep -a 'STRIKE\|POISON' $G/logs/tcurve_*.log 2>/dev/null | wc -l) oom=$(cat /opt/rd_cell_logs/batch_*.log 2>/dev/null | grep -acE 'CUDA out of memory|Out of memory') crash_1013=$(find /mnt/public/cwy/robodojo-x1pro/env/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1 -name 'crash_*.txt' -newermt '10:13' 2>/dev/null | wc -l)"
    echo "reuse=$(cat /opt/rd_cell_logs/batch_*.log 2>/dev/null | grep -ac 'cells_done_this_proc=[1-9]') builds=$(cat /opt/rd_cell_logs/batch_*.log 2>/dev/null | grep -ac 'env built in')"
    echo "workers=$(ps -eo args | grep -c 'ops/cluster_worker') auto_sweep=$(pgrep -f '[a]uto_sweep_node2.sh' | wc -l) gpu_free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr '\n' '/')"
    } >> "$LOG"
  fi
  sleep 120
done
