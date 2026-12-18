#!/bin/bash
# Wait until BOTH 6025 (7211) and 6026 (7212) are 426, then restore 6 workers + auto_sweep.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
LOG=/opt/rd_home/logs/wait_a100_restore.log
{
echo "=== WAIT A100 v2 start $(date +%F %T) ==="
ok=0
for i in $(seq 1 80); do
  c1=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:7211/)
  c2=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:7212/)
  c3=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:7213/)
  c4=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:7214/)
  c5=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:7215/)
  echo "[wait] $(date +%H:%M:%S) 7211=$c1 7212=$c2 7213=$c3 7214=$c4 7215=$c5"
  if [ "$c1" = "426" ] && [ "$c2" = "426" ] && [ "$c3" = "426" ] && [ "$c4" = "426" ] && [ "$c5" = "426" ]; then ok=1; break; fi
  sleep 10
done
if [ "$ok" = "1" ]; then
  echo "=== ALL 5 TUNNELS 426 -> restore 6 workers $(date +%F %T) ==="
  bash "$OPS/start_node2_6workers.sh"
  sleep 20
  RD_BATCH_SWEEP=4 setsid nohup bash "$OPS/auto_sweep_node2.sh" > /dev/null 2>&1 < /dev/null &
  sleep 2
  echo "workers=$(ps -eo args | grep -c ops/cluster_worker) auto_sweep=$(ps -eo args | grep -c [a]uto_sweep_node2)"
else
  echo "=== TIMEOUT: tunnels not all 426; tk left paused ==="
fi
} 2>&1 | tee -a "$LOG"
