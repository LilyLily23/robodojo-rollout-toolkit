#!/bin/bash
# Supervisor for the SECOND VPP2 chain: task build_tower, the 55 cells WallX already
# failed at b3 -- the population the "WallX b3 failed -> VPP2" rule hands over.
# ADDITIVE. It never touches the make_kong line (watchdog_vpp2.sh, port 19960):
#   its own server   A100 gpu2 :19961  task_name=build_tower (/tmp/vpp2bt_server.sh)
#   its own tunnel   node1 127.0.0.1:19961 -> A100 127.0.0.1:19961
#   its own workers  driver takeover_restore_bt.py, out route out/vpp2bt
# Readiness is `ss -tln` ONLY: curl returns 000 on these boxes (ws raises
# InvalidUpgrade), so a curl probe would declare a healthy server dead.
# This loop only ever STARTS things -- it contains no pkill/SIGKILL at all, so it
# cannot reap the sibling chain (whose cmdline differs only by one character).
V=/mnt/public/hhx/Sim/v2/takeover_vpp2
D=/mnt/public/hhx/Sim/v2/takeover_4090
CELLS=$V/cells/bt_fail55.txt
OUT=$D/out/vpp2bt
LOG=$V/logs/watchdog_vpp2bt.log
PORT=19961
GPU_LIST="6 4 7"          # gpu6 is effectively ours; gpu4 is elastic shared tenancy
# Measured worker footprint 9.0 GiB (gpu6). gpu4 is NOT ours: other tenants hold
# 17 GiB there and grab VRAM *after* our preflight, so 9.5 GiB of headroom is not
# enough - require 16 GiB there and give up after a few tries instead of thrashing
# (each failed attempt costs a ~2 min Isaac boot that competes with the good worker).
min_free_for()   { case "$1" in 4) echo 16000;; *) echo 9500;; esac; }
max_relaunch_for() { case "$1" in 4) echo 6;;     *) echo 150;;  esac; }
A100="ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no -p 41275 root@113.56.214.18"
mkdir -p "$V/logs"
say() { echo "[wdbt $(date -Is)] $*" >> "$LOG"; }

mypids() { pgrep -f "$V/bin/takeover_restore_bt\.py" || true; }
gpu_of() { tr '\0' '\n' < /proc/$1/environ 2>/dev/null | grep -m1 '^CUDA_VISIBLE_DEVICES=' | cut -d= -f2; }
listening() { ss -tln 2>/dev/null | grep -qE ":$PORT[[:space:]]"; }
# A node1 listener alone only proves `ssh -L` bound its local socket -- it does NOT
# prove the A100 server is up. A TCP connect through the tunnel does prove the whole
# path (tunnel + server accept). Still never curl (curl always returns 000 here).
path_ok() {
  # Full ws handshake, NOT a bare TCP connect: a bare connect+close makes the ws
  # server raise "InvalidMessage: did not receive a valid HTTP request" and dump a
  # traceback per probe (measured: 6 in 16 min; the make_kong server, which uses this
  # handshake probe, logged 0 in 4h40m). Constructing the client does the handshake;
  # deliberately NO infer()/reset() so a stray probe can never touch a worker's
  # per-client observation history.
  timeout 45 /mnt/public/cwy/robodojo-x1pro/env/bin/python - <<'PYX' >/dev/null 2>&1
import sys
R = "/mnt/public/hhx/Sim/projects/RoboDojo"
sys.path.insert(0, R); sys.path.insert(0, R + "/XPolicyLab")
from client_server.ws.model_client import WsModelClient
WsModelClient(url="ws://127.0.0.1:19961", evaluation_id="wdbt", trial_id="wdbt",
              action_case_id="wdbt", ws_ping_interval_s=15.0, ws_ping_timeout_s=15.0)
PYX
}
srv_alive() { $A100 "pgrep -f 'port=$PORT' >/dev/null" 2>/dev/null; }
# pidfile, not pgrep: `pgrep -f vpp2bt_tunnel.sh` matches the caller's own command
# line (proven false positive on this box) and would skip starting the tunnel.
# node1 is a shared box: between 19:36 and 19:47 other tenants took 18.5 GiB on gpu4
# and our worker died of torch.OutOfMemoryError during env build. Gate every launch on
# real free VRAM instead of retrying into a full card (and pick gpu4 up again later if
# the tenants release it).
gpu_free_mib() {
  nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', ' -v g="$1" '$1==g {print $2-$3; exit}'
}
tun_alive() {
  local p
  p=$(cat /tmp/vpp2bt_tunnel.pid 2>/dev/null)
  [ -n "$p" ] && kill -0 "$p" 2>/dev/null
}

ensure_tunnel() {
  if ! tun_alive; then
    say "tunnel process missing -> (re)start vpp2bt_tunnel.sh"
    setsid nohup bash /tmp/vpp2bt_tunnel.sh > /tmp/vpp2bt_tunnel.log 2>&1 < /dev/null &
    sleep 5
  fi
}

declare -A relaunch
echo $$ > /tmp/vpp2bt_wd.pid
say "watchdog_vpp2bt start (pid $$) port=$PORT cells=$CELLS out=$OUT gpus='$GPU_LIST'"
while true; do
  # ---------------- server + tunnel ----------------
  if ! listening; then
    ensure_tunnel
    if srv_alive; then
      say "no :$PORT listener yet; A100 build_tower server ALIVE -> adopting (loading/tunnel), no restart"
    else
      say "no :$PORT listener and no A100 process for port=$PORT -> RESTARTING build_tower server"
      $A100 'setsid nohup bash /tmp/vpp2bt_server.sh > /tmp/vpp2bt_server.log 2>&1 < /dev/null &' 2>/dev/null
      sleep 240
    fi
    sleep 30
    continue
  fi
  ensure_tunnel
  if ! path_ok; then
    say "port $PORT bound on node1 but ws handshake through tunnel fails -> not accepting, no workers"
    # `ssh -L` keeps the local listener bound even when the remote server is dead, so
    # listening() alone can never detect a dead server. Check the A100 process itself.
    if ! srv_alive; then
      say "A100 process for port=$PORT is GONE -> RESTARTING build_tower server"
      $A100 'setsid nohup bash /tmp/vpp2bt_server.sh > /tmp/vpp2bt_server.log 2>&1 < /dev/null &' 2>/dev/null
      sleep 240
    fi
    sleep 30
    continue
  fi

  # ---------------- workers (only once the path is really up) ----------------
  pids=$(mypids)
  n=$(echo "$pids" | grep -c . || true)
  declare -A havecnt=()
  for p in $pids; do g=$(gpu_of $p); [ -n "${g:-}" ] && havecnt[$g]=$(( ${havecnt[$g]:-0} + 1 )); done
  started=0
  for g in $GPU_LIST; do
    cur=${havecnt[$g]:-0}
    [ "$cur" -ge 1 ] && continue
    need=$(min_free_for "$g")
    free=$(gpu_free_mib "$g")
    if [ -z "$free" ] || [ "$free" -lt "$need" ]; then
      say "gpu=$g free=${free:-?}MiB < ${need}MiB -> NOT launching (shared card, tenants hold it)"
      continue
    fi
    cnt=${relaunch[$g]:-0}
    # node1 is shared and externally SIGKILLs our workers (~2/h, no traceback). With a
    # ~30 h horizon a cap of 12 (the make_kong value, sized for a short run) would
    # strand our only slot after ~6 h, so the cap here is deliberately generous;
    # pacing (<=1 launch per 120 s loop, +45 s settle) bounds any crash loop.
    cap=$(max_relaunch_for "$g")
    if [ "$cnt" -ge "$cap" ]; then say "gpu=$g relaunch cap hit ($cnt/$cap) - leaving slot empty"; continue; fi
    relaunch[$g]=$((cnt+1))
    lg=$V/logs/wrkbt_wd_g${g}_$(date +%Y%m%d_%H%M%S).log
    say "worker missing on gpu=$g (free=${free}MiB) -> launch #$((cnt+1)) log=$lg"
    setsid nohup bash $V/bin/run_worker_vpp2bt.sh "$g" $PORT build_tower 1050 "$CELLS" "$OUT" \
      > "$lg" 2>&1 < /dev/null &
    started=1
    sleep 45
  done
  if [ "$started" -eq 0 ]; then
    say "workers alive=$n ok, cells_done=$(find $OUT -name best_of_3.json 2>/dev/null | wc -l)"
  fi
  sleep 120
done
