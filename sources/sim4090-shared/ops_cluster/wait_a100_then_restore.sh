#!/bin/bash
# Pause node2 tk workers while A100 VPP2 comes up; auto-restore when tunnels 426.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
LOG=/opt/rd_home/logs/wait_a100_restore.log
{
echo "=== PAUSE tk for A100 warmup $(date '+%F %T') ==="
# pause auto_sweep (keep farm + Pi_05 untouched)
for pid in $(pgrep -f "auto_sweep_node2" 2>/dev/null); do echo "kill auto_sweep $pid"; kill "$pid" 2>/dev/null; done
# kill 6 tk workers by their cluster_worker tree
for pid in $(ps -eo pid,args | grep "ops/cluster_worker" | grep -v grep | awk '{print $1}'); do bash "$OPS/kill_worker_tree.sh" "$pid" | tail -1; done
sleep 2
echo "tk_left=$(ps -eo pid,args | grep -E 'takeover_rollout|run_tcurve|ops/cluster_worker' | grep -v grep | wc -l) farm_left=$(ps -eo args | grep -c '[f]arm_rollout')"
# poll A100 tunnels
ok=0
for i in $(seq 1 60); do
  codes=""
  for p in 7211 7212 7213 7214 7215; do codes="$codes $(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/)"; done
  echo "[wait] $(date +%H:%M:%S) tunnels:$codes"
  n426=$(echo "$codes" | tr ' ' '\n' | grep -c 426)
  [ "$n426" -ge 4 ] && { ok=1; break; }
  sleep 15
done
if [ "$ok" = "1" ]; then
  echo "=== A100 TUNNELS UP -> restore 6 workers $(date '+%F %T') ==="
  bash "$OPS/start_node2_6workers.sh"
  sleep 20
  RD_BATCH_SWEEP=4 setsid nohup bash "$OPS/auto_sweep_node2.sh" > /dev/null 2>&1 < /dev/null &
  sleep 2
  echo "workers=$(ps -eo args | grep -c 'ops/cluster_worker') auto_sweep=$(ps -eo args | grep -c '[a]uto_sweep_node2')"
else
  echo "=== A100 TUNNELS STILL DOWN after 15min; leaving tk paused, farm running ==="
fi
} 2>&1 | tee -a "$LOG"
