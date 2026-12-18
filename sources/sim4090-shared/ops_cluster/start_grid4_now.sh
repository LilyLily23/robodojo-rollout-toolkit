#!/bin/bash
# Start 4 of 6 tk workers now (GPUs 4,5,6,7) while official cmp uses GPU3; 6 tunnels created.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
LOG=$L/start_grid4_now.log
exec >> "$LOG" 2>&1
echo "=== start_grid4_now $(date +%F_%T) ==="
kill_tree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_tree "$c"; done; kill -9 "$r" 2>/dev/null; }
mk_tunnel(){ local lp=$1 rp=$2
  for pid in $(ps -eo pid,args | grep -F -- "-L ${lp}:localhost:" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
  setsid nohup ssh -N -p 41275 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no -L "${lp}:localhost:${rp}" root@113.56.214.18 >> "$L/tunnel_${lp}.log" 2>&1 < /dev/null &
  sleep 2
  echo "tunnel $lp -> $rp = $(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:${lp}/)"
}
mk_tunnel 7230 6021
mk_tunnel 7231 6022
mk_tunnel 7232 6023
mk_tunnel 7233 6024
mk_tunnel 7234 6025
mk_tunnel 7235 6022
# clean stale claims for bowls task (no workers)
find /mnt/public/hhx/Sim/takeover/stack_bowls_random -name ".claim" -type d 2>/dev/null | while read -r c; do rm -rf "$c"; done
echo "claims_left=$(find /mnt/public/hhx/Sim/takeover/stack_bowls_random -name '.claim' 2>/dev/null | wc -l)"
start(){ local gpu=$1 task=$2 port=$3 slots=$4 name=$5
  setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_tk_node2.sh" "$gpu" "$task" "$port" "$slots" 8 > "$L/w_tk_${name}_g${gpu}_p${port}.log" 2>&1 < /dev/null &
  echo "started $name gpu=$gpu task=$task port=$port slots=$slots"
}
start 4 stack_blocks 7232 "4,5" sb45
start 5 stack_blocks 7230 "6,7" sb67
start 6 insert_tubes 7231 "0,1" it4
start 7 insert_tubes 7233 "2,3" it6
sleep 20
echo "=== workers ==="; ps -eo pid,etime,args | grep "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh" | grep -v grep | cut -c1-118
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
echo "=== done $(date +%H:%M:%S) ==="
