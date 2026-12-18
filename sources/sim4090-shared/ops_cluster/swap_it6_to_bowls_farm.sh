#!/bin/bash
# Stop it6 (GPU5, port7212, slots6) safely (tree kill, no port-based orphan sweep to avoid it4),
# then start stack_bowls_random farm worker on GPU5 with local Pi_05 6011.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
{
echo "=== swap it6 -> bowls farm start $(date +%F_%T) ==="
# find it6 root pid: cluster_worker.sh 5 insert_tubes 7212 6 
roots=$(ps -eo pid,args | awk '$0 ~ /cluster_worker\.sh 5 insert_tubes 7212 6( |$)/ && !/awk/ {print $1}')
echo "it6 root(s)=$roots"
killtree(){
  local p=$1
  local kids; kids=$(ps -eo pid,ppid | awk -v p="$p" '$2==p {print $1}')
  for k in $kids; do killtree "$k"; done
  kill -TERM "$p" 2>/dev/null
}
for r in $roots; do killtree "$r"; done
sleep 4
for r in $roots; do pkill -KILL -P "$r" 2>/dev/null; kill -9 "$r" 2>/dev/null; done
# leftover check by HOME marker (it6 = w_g5_p7212)
sleep 2
left=$(ps -eo pid,args | grep "w_g5_p7212" | grep -v grep | wc -l)
echo "it6 leftover procs (w_g5_p7212)=$left"
if [ "$left" -gt 0 ]; then
  for pid in $(ps -eo pid,args | grep "w_g5_p7212" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
  sleep 1
  echo "after force kill: $(ps -eo pid,args | grep "w_g5_p7212" | grep -v grep | wc -l)"
fi
# start farm on GPU5
bash "$OPS/purge_kit_state.sh"
setsid nohup bash "$OPS/w_farm_node2.sh" 5 stack_bowls_random 0 "0-49" 6011 > /dev/null 2>&1 < /dev/null &
sleep 5
echo "farm procs: $(ps -eo pid,etime,args | grep "[f]arm_rollout" | cut -c1-95 | tr '\n' ' ')"
echo "tk workers left=$(ps -eo args | grep -c "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh")"
} 2>&1 | tee -a "$L/swap_it6_bowls_farm.log"
