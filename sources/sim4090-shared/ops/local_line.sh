#!/bin/bash
# local_line.sh v2 -- local desktop production line (2026-10-28 rewrite).
#
# Topology: 2 takeover workers (one per task, global slots 0/8) + 1 farm
# worker for insert_tubes selector1 seeds. 3 Isaac instances <= ~27 GB VRAM
# (budget <= 40 GB on the user's desktop). Every worker has its OWN ssh tunnel
# (ops/tunnels_local.sh) -- the old single shared ssh TCP stream was the
# measured bottleneck (0.55 MB/s per worker).
#
# Fleet-wide cell ownership: stack_blocks slot 0/8 = local; slot 1..4 = cluster
# nodes; insert_tubes slot 0/8 = local, 1..4 = cluster. Changing SLOT here
# without changing the cluster side would double-run cells -- keep in sync with
# the cluster launch command recorded in STATUS.md.
set -uo pipefail
L=/media/star/Work/Sim/timing_value_rd
cd "$L" || exit 1
mkdir -p logs

# 1) dedicated tunnels (idempotent; --watch keeps them alive)
pkill -9 -f "tunnels_local.sh --watch" 2>/dev/null
setsid nohup bash "$L/ops/tunnels_local.sh" --watch >> logs/tunnel_sup.log 2>&1 < /dev/null &
sleep 3

# 2) farm worker: insert_tubes selector1 is the current seed-quota gap
setsid nohup bash "$L/ops/farm_retry.sh" insert_tubes 1 0-29 "$L/logs/farm_it_sel1.log" 7105 \
  > /dev/null 2>&1 < /dev/null &
sleep 40

# 3) takeover workers (one task each, local slot 0)
setsid nohup bash "$L/ops/w_tk_local.sh" stack_blocks 7101 0 8 > logs/line_tk_sb.log 2>&1 < /dev/null &
sleep 35
setsid nohup bash "$L/ops/w_tk_local.sh" insert_tubes 7102 0 8 > logs/line_tk_it.log 2>&1 < /dev/null &
sleep 10

echo "LOCAL_LINE_UP $(date +%H:%M:%S) procs=$(ps -eo args | grep -cE '[t]akeover_rollout.py --task|[f]arm_rollout.py --task')"
for p in 7101 7102 7103 7104 7105; do
  printf 'tunnel %s = %s\n' "$p" "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/)"
done
