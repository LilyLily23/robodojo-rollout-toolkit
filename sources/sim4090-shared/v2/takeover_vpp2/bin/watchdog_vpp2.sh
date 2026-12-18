#!/bin/bash
# Keep the VPP2 split run alive: policy server on the A100 (reached through the
# node1 ssh -L tunnel) + 5 Isaac workers on node1.
#   * server: only restarted when NO process exists on the A100 (trap: never
#     double-load a server that is still loading)
#   * worker: relaunched on a gpu that has no live worker, capped per gpu/hour
V=/mnt/public/hhx/Sim/v2/takeover_vpp2
D=/mnt/public/hhx/Sim/v2/takeover_4090
CELLS=$V/cells/vpp2_all.txt
OUT=$D/out/vpp2
LOG=$V/logs/watchdog_vpp2.log
GPU_LIST="5 7 3"
mkdir -p "$V/logs"
say() { echo "[wd $(date -Is)] $*" >> "$LOG"; }

mypids() { pgrep -f "takeover_restore_vpp2.py" || true; }
gpu_of() { tr '\0' '\n' < /proc/$1/environ 2>/dev/null | grep -m1 '^CUDA_VISIBLE_DEVICES=' | cut -d= -f2; }
server_ok() {
  timeout 40 /mnt/public/cwy/robodojo-x1pro/env/bin/python - <<'PY' >/dev/null 2>&1
import sys
R = "/mnt/public/hhx/Sim/projects/RoboDojo"
sys.path.insert(0, R); sys.path.insert(0, R + "/XPolicyLab")
from client_server.ws.model_client import WsModelClient
mc = WsModelClient(url="ws://127.0.0.1:19960", evaluation_id="wd", trial_id="wd",
                   action_case_id="wd", ws_ping_interval_s=15.0, ws_ping_timeout_s=15.0)
# connectivity only: constructing the client performs the ws handshake.
# Deliberately NO model call -- a stray reset()/infer() from the watchdog must
# never touch a worker's per-client observation history.
PY
}
declare -A relaunch
say "watchdog start (pid $$)"
while true; do
  # --- server ---
  if ! ss -tln 2>/dev/null | grep -q ':19960'; then
    say "tunnel listener missing (self-restarting loop handles it)"
  elif ! server_ok; then
    say "server unresponsive; checking A100 process"
    if ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no -p 41275 root@113.56.214.18 \
         'pgrep -f setup_policy_server.py >/dev/null' 2>/dev/null; then
      say "A100 server process alive -> adopting it, NOT restarting"
    else
      say "RESTARTING VPP2 server on A100"
      ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no -p 41275 root@113.56.214.18 \
        'setsid nohup bash /tmp/vpp2_server.sh > /tmp/vpp2_server.log 2>&1 < /dev/null &' 2>/dev/null
      sleep 240
    fi
  fi
  # --- workers ---
  pids=$(mypids)
  n=$(echo "$pids" | grep -c . || true)
  declare -A havecnt=()
  for p in $pids; do g=$(gpu_of $p); havecnt[$g]=$(( ${havecnt[$g]:-0} + 1 )); done
  if [ "$n" -lt 3 ]; then
    for g in $GPU_LIST; do
      # expected workers per gpu: 5->1, 7->2, 3->1, 6->1
      want=1
      cur=${havecnt[$g]:-0}
      [ "$cur" -ge "$want" ] && continue
      # cap: at most 10 relaunches per gpu. node1 is a shared box and external
      # SIGKILLs of our workers were observed (~2/h, no traceback, host memory
      # fine); a cap of 3 would permanently drop a worker slot mid-run.
      cnt=${relaunch[$g]:-0}
      if [ "$cnt" -ge 10 ]; then continue; fi
      relaunch[$g]=$((cnt+1))
      lg=$V/logs/wrk_wd_g${g}_$(date +%Y%m%d_%H%M%S).log
      say "worker missing on gpu=$g -> relaunch #$((cnt+1)) log=$lg"
      setsid nohup bash $V/bin/run_worker_vpp2.sh "$g" 19960 make_kong 600 "$CELLS" "$OUT" \
        > "$lg" 2>&1 < /dev/null &
      sleep 45
    done
  else
    say "workers alive=$n ok, cells_done=$(find $OUT -name best_of_3.json 2>/dev/null | wc -l)"
  fi
  sleep 120
done
