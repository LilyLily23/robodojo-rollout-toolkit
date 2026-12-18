#!/bin/bash
# Start bowls workers: w1 GPU3->7223, w3 GPU4->7225 (it4b co-located). w2 GPU5->7224 after farm.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
start(){
  local gpu=$1 port=$2 name=$3
  if ps -eo args | grep -F "cluster_worker.sh" | grep -F "stack_bowls_random $port" | grep -v grep | grep -q .; then echo "$name already running"; return; fi
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/")
  if [ "$code" != "426" ]; then echo "$name tunnel $port=$code skip"; return; fi
  setsid nohup env RD_EXPERT_OBS_INTERVAL=1 bash "$OPS/w_bowls_node2.sh" "$gpu" "$port" "0,1,2,3,4,5,6,7" 8 > "$L/w_bowls_${name}_g${gpu}_p${port}.log" 2>&1 < /dev/null &
  echo "$name started gpu=$gpu port=$port"
}
start 3 7223 w1
start 4 7225 w3
sleep 25
echo "=== workers ==="; ps -eo pid,etime,args | grep "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh" | grep -v grep | cut -c1-118
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
