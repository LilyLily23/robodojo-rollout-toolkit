#!/bin/bash
# Clean bowls/smoke, recreate tunnel 7223->6012, run one smoke with default pacing (per-step obs, get_action per 48-step chunk).
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
echo "=== bowls_v3 $(date +%F_%T) ==="
kill_subtree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_subtree "$c"; done; kill -9 "$r" 2>/dev/null; }
for pid in $(ps -eo pid,args | grep -F "ops/cluster_worker.sh" | grep -F "stack_bowls_random" | grep -v grep | awk '{print $1}'); do echo "kill bowls worker $pid"; kill_subtree "$pid"; done
for pid in $(ps -eo pid,args | grep -F "smoke_bowls.sh" | grep -v grep | awk '{print $1}'); do echo "kill smoke $pid"; kill_subtree "$pid"; done
sleep 3
for pid in $(ps -eo pid,args | grep -F "takeover_rollout.py --task stack_bowls_random" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
echo "--- recreate tunnel 7223->6012 (kill old 7218) ---"
for pid in $(ps -eo pid,args | grep -F "ssh -N" | grep -F "-L 7218:localhost:6012" | grep -v grep | awk '{print $1}'); do echo "kill old tunnel $pid"; kill -9 "$pid" 2>/dev/null; done
setsid nohup ssh -N -p 41275 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no -L 7223:localhost:6012 root@113.56.214.18 >> "$L/tunnel_7223.log" 2>&1 < /dev/null &
sleep 3
for p in 7218 7221 7222 7223; do echo "tunnel $p=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/)"; done
echo "--- launch smoke GPU4 port 7223 default pacing ---"
setsid nohup env SMOKE_GPU=4 SMOKE_PORT=7223 bash "$OPS/smoke_bowls.sh" > "$L/smoke_bowls3.log" 2>&1 < /dev/null &
sleep 6
echo "workers=$(ps -eo args | grep -F 'ops/cluster_worker.sh' | grep -v grep | wc -l) smoke=$(ps -eo args | grep -F 'smoke_bowls.sh' | grep -v grep | wc -l)"
echo "=== done $(date +%H:%M:%S) ==="
