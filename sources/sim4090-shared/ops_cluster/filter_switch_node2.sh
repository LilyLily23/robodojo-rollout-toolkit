#!/bin/bash
# Immediate switch of all 6 node2 tk workers to per-task RD_T_FILTER (Lead 12:00).
# it workers: 0.5,0.7,0.9 ; sb workers: 0.7,0.9 ; auto_sweep stays paused.
set -uo pipefail
G=/mnt/public/hhx/Sim
OPS=$G/ops_cluster
LOG=/opt/rd_home/logs/filter_switch_node2.log
mkdir -p /opt/rd_home/logs
{
echo "=== filter switch start $(date '+%F %T') ==="
for pid in $(pgrep -f "[/]mnt/public/hhx/Sim/ops_cluster/tail_switch_node2.sh" 2>/dev/null); do echo "kill tail_switch $pid"; kill "$pid" 2>/dev/null; done
for pid in $(pgrep -f "[/]mnt/public/hhx/Sim/ops_cluster/auto_sweep_node2.sh" 2>/dev/null); do echo "kill auto_sweep $pid"; kill "$pid" 2>/dev/null; done
sleep 2
for spec in "3 stack_blocks 7211" "4 stack_blocks 7214" "6 insert_tubes 7212" "5 insert_tubes 7212" "7 insert_tubes 7213" "4 insert_tubes 7215"; do
  set -- $spec; gpu=$1; task=$2; port=$3
  for pid in $(ps -eo pid,args | grep "cluster_worker.sh ${gpu} ${task} ${port} " | grep -v grep | awk '{print $1}'); do
    bash "$OPS/kill_worker_tree.sh" "$pid" "$port" | tail -2
  done
done
sleep 2
for port in 7211 7214 7212 7213 7215; do
  for pid in $(ps -eo pid,ppid,args | awk -v p="$port" '$2==1 && index($0,"takeover_rollout.py") && index($0,"--server "p" "){print $1}'); do
    PG=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' '); echo "kill escaped pid=$pid pgid=${PG:-?}"; [ -n "${PG:-}" ] && kill -9 -"$PG" 2>/dev/null
  done
done
sleep 1
echo "tk procs left=$(ps -eo pid,args | grep -E 'takeover_rollout|run_tcurve|ops/cluster_worker' | grep -v grep | wc -l)"
bash "$OPS/purge_kit_state.sh"
setsid nohup bash "$OPS/w_tk_node2.sh" 3 stack_blocks 7211 "4,5" 8 > /opt/rd_home/logs/w_tk_filter_g3_7211.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$OPS/w_tk_node2.sh" 4 stack_blocks 7214 "6,7" 8 > /opt/rd_home/logs/w_tk_filter_g4_7214.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$OPS/w_tk_node2.sh" 6 insert_tubes 7212 "4" 8 > /opt/rd_home/logs/w_tk_filter_g6_7212.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$OPS/w_tk_node2.sh" 5 insert_tubes 7212 "6" 8 > /opt/rd_home/logs/w_tk_filter_g5_7212.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$OPS/w_tk_node2.sh" 7 insert_tubes 7213 "5,7" 8 > /opt/rd_home/logs/w_tk_filter_g7_7213.log 2>&1 < /dev/null &
sleep 2
setsid nohup bash "$OPS/w_tk_node2.sh" 4 insert_tubes 7215 "0,1,2,3,4,5,6,7" 8 > /opt/rd_home/logs/w_tk_filter_g4_7215_it4b.log 2>&1 < /dev/null &
sleep 20
echo "--- workers ---"; ps -eo pid,etime,args | grep -E "ops/cluster_worker" | grep -v grep | cut -c1-120
echo "--- env RD_T_FILTER ---"
for pid in $(ps -eo pid,args | grep "[t]akeover_rollout.py" | awk '{print $1}'); do echo -n "pid $pid: "; tr "\0" "\n" < /proc/$pid/environ 2>/dev/null | grep -E "^RD_T_FILTER=|^CUDA_VISIBLE_DEVICES=|^SLOT_LIST=|^RD_BATCH=" | tr "\n" " "; echo; done
echo "--- pending_by_t per worker ---"
for spec in "sb45:stack_blocks:4,5:0.7,0.9" "sb67:stack_blocks:6,7:0.7,0.9" "it4:insert_tubes:4:0.5,0.7,0.9" "it6:insert_tubes:6:0.5,0.7,0.9" "it57:insert_tubes:5,7:0.5,0.7,0.9" "it4b:insert_tubes:0,1,2,3,4,5,6,7:0.5,0.7,0.9"; do
  tag=${spec%%:*}; rest=${spec#*:}; task=${rest%%:*}; rest2=${rest#*:}; slots=${rest2%%:*}; filt=${rest2##*:}
  echo -n "$tag ($filt): "
  (cd "$G" && python3 cell_queue.py --task "$task" --data-roots "$G" --out-root "$G" --slots "$slots" --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread --t-filter "$filt" 2>/dev/null | awk -F"\t" '{print $3}' | sort | uniq -c | tr "\n" " ")
  echo
done
echo "--- batch pass lines ---"
for f in tcurve_stack_blocks_s4-5 tcurve_stack_blocks_s6-7 tcurve_insert_tubes_s4 tcurve_insert_tubes_s6 tcurve_insert_tubes_s5-7 tcurve_insert_tubes_s0-1-2-3-4-5-6-7; do l=$(grep -a "BATCH pass=" "$G/logs/$f.log" 2>/dev/null | tail -1); [ -n "$l" ] && echo "$f: $l"; done
echo "=== filter switch done $(date '+%F %T') ==="
} 2>&1 | tee -a "$LOG"
