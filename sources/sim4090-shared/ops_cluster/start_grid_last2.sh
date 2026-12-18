#!/bin/bash
# Wait for official eval to finish (or 12 min), then start it57 (GPU3) + it4b (GPU3 double) tk workers.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
LOG=$L/start_grid_last2.log
exec >> "$LOG" 2>&1
echo "=== start_grid_last2 $(date +%F_%T) ==="
for i in $(seq 1 36); do
  if ! ps -eo args | grep -F "eval_client/main.py" | grep -v grep | grep -q .; then echo "official eval done at $(date +%H:%M:%S)"; break; fi
  sleep 20
done
# kill any leftover official python
for pid in $(ps -eo pid,args | grep -F "eval_client/main.py" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
sleep 3
echo "GPU3 after official:"; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader | sed -n 4p
start(){ local gpu=$1 task=$2 port=$3 slots=$4 name=$5
  setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_tk_node2.sh" "$gpu" "$task" "$port" "$slots" 8 > "$L/w_tk_${name}_g${gpu}_p${port}.log" 2>&1 < /dev/null &
  echo "started $name gpu=$gpu task=$task port=$port slots=$slots"
}
start 3 insert_tubes 7235 "5,7" it57
start 3 insert_tubes 7233 "0,1,2,3,4,5,6,7" it4b
sleep 25
echo "=== workers ==="; ps -eo pid,etime,args | grep "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh" | grep -v grep | cut -c1-118
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
echo "=== done $(date +%H:%M:%S) ==="
