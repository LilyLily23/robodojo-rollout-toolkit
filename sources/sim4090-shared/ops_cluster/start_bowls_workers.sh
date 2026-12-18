#!/bin/bash
# Start available stack_bowls_random workers (GPU3->7218, GPU5->7221, GPU7->7222) when tunnel 426.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
W=$OPS/w_bowls_node2.sh
L=/opt/rd_home/logs
start_one(){
  local gpu=$1 port=$2 slots=$3 name=$4
  if ps -eo args | grep "cluster_worker.sh ${gpu} stack_bowls_random ${port} " | grep -v grep | grep -q .; then echo "$name already running"; return; fi
  code=$(curl -s -m 3 -o /dev/null -w "%{http_code}" "http://127.0.0.1:${port}/")
  if [ "$code" != "426" ]; then echo "$name: tunnel $port=$code -> skip"; return; fi
  setsid nohup bash "$W" "$gpu" "$port" "$slots" 8 > "$L/w_bowls_${name}_g${gpu}_p${port}.log" 2>&1 < /dev/null &
  sleep 3
  echo "$name started gpu=$gpu port=$port slots=$slots"
}
start_one 3 7218 "0,1,2,3,4,5,6,7" w1
start_one 5 7221 "0,1,2,3,4,5,6,7" w2
start_one 7 7222 "0,1,2,3,4,5,6,7" w3
sleep 10
echo "=== workers ==="; ps -eo pid,etime,args | grep "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh" | grep -v grep | cut -c1-118
echo "=== bowls procs ==="; ps -eo pid,etime,args | grep "[c]luster_worker.sh.*stack_bowls_random" | wc -l
