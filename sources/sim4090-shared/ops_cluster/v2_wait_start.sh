#!/bin/bash
# Wait until all 4 VPP2 ports answer 426 through the node1 tunnels, then launch
# 8 v2 expert workers (2 per server) + status/quota daemons.
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/v2_wait_start.log
mkdir -p /opt/rd_home/logs
PORTS_SRV=(6021 6022 6023 6024)
LPORTS=(7230 7231 7232 7233 7234 7235 7236 7237)
declare -A TASK=( [7230]=fold_clothes [7231]=fold_clothes [7232]=pour_liquid_into_cup [7233]=pour_liquid_into_cup [7234]=make_kong [7235]=make_kong [7236]=build_tower [7237]=build_tower )
declare -A L=( [fold_clothes]=500 [pour_liquid_into_cup]=400 [make_kong]=600 [build_tower]=1050 )
declare -A GPU=( [7230]=0 [7231]=1 [7232]=2 [7233]=3 [7234]=4 [7235]=5 [7236]=6 [7237]=7 )
echo "$(date '+%F %T') wait_start armed (needs 7230-7237 = 426)" >> "$LOG"
while true; do
  ok=1; st=""
  for p in 7230 7231 7232 7233 7234 7235 7236 7237; do
    h=$(curl -s -o /dev/null -w '%{http_code}' --max-time 4 http://127.0.0.1:$p/); st="$st $p=$h"; [ "$h" = "426" ] || ok=0
  done
  echo "$(date '+%F %T') health:$st" >> "$LOG"
  [ "$ok" = "1" ] && break
  sleep 30
done
echo "$(date '+%F %T') ALL 426 -> launching 8 v2 workers" >> "$LOG"
for p in 7230 7231 7232 7233 7234 7235 7236 7237; do
  t=${TASK[$p]}; g=${GPU[$p]}; cw=$([ "$p" = "7230" ] || [ "$p" = "7232" ] || [ "$p" = "7234" ] || [ "$p" = "7236" ] && echo 0 || echo 1)
  setsid nohup bash "$ROOT/ops_cluster/v2_expert_launch.sh" "$t" "${L[$t]}" "$g" "$p" "/opt/rd_home/cells_v2/${t}.w${cw}.txt" "/opt/rd_home/logs/v2_${t}_${p}.log" >/dev/null 2>&1 < /dev/null &
  sleep 2
  echo "$(date '+%F %T') launched task=$t gpu=$g port=$p cells=${t}.w${cw}" >> "$LOG"
done
sleep 3
for d in v2_status.sh v2_quota_watch.sh; do
  if ! pgrep -f "$d" >/dev/null; then setsid nohup bash "$ROOT/ops_cluster/$d" >/dev/null 2>&1 < /dev/null & fi
done
sleep 3
echo "$(date '+%F %T') workers=$(ps -eo args | grep -c '[t]akeover_rollout.py.*v2') status=$(pgrep -fc v2_status.sh) quota=$(pgrep -fc v2_quota_watch.sh)" >> "$LOG"
