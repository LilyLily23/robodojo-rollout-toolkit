#!/bin/bash
# Graceful stop of farm r6 (SIGTERM): wrapper loop, worker, Pi_05 6012, monitor daemon.
set -uo pipefail
L=/opt/rd_home/logs
exec >> "$L/stop_farm_r6.log" 2>&1
echo "=== stop_farm_r6 $(date +%F_%T) ==="
# 1) stop wrapper loop first (else it restarts worker)
for pid in $(pgrep -f "w_farm_r6\.sh" 2>/dev/null); do [ "$pid" = "$$" ] && continue; echo "TERM wrapper $pid"; kill -TERM "$pid" 2>/dev/null; done
sleep 3
# 2) stop worker python
for pid in $(pgrep -f "farm_rollout\.py --task pour_liquid_into_cup" 2>/dev/null); do echo "TERM worker $pid"; kill -TERM "$pid" 2>/dev/null; done
# 3) stop monitor daemon
for pid in $(pgrep -f "farm_r6_monitor\.sh" 2>/dev/null); do [ "$pid" = "$$" ] && continue; echo "TERM monitor $pid"; kill -TERM "$pid" 2>/dev/null; done
# wait up to 90s for worker exit
for i in $(seq 1 30); do n=$(pgrep -fc "farm_rollout\.py --task pour_liquid_into_cup" 2>/dev/null || echo 0); [ "$n" = "0" ] && break; sleep 3; done
echo "worker_left=$(pgrep -fc "farm_rollout\.py" 2>/dev/null || echo 0) wrapper_left=$(pgrep -fc "w_farm_r6\.sh" 2>/dev/null || echo 0)"
# 4) stop Pi_05 server
for pid in $(pgrep -f "setup_policy_server\.py" 2>/dev/null); do echo "TERM pi05 $pid"; kill -TERM "$pid" 2>/dev/null; done
for i in $(seq 1 20); do n=$(pgrep -fc "setup_policy_server\.py" 2>/dev/null || echo 0); [ "$n" = "0" ] && break; sleep 3; done
echo "pi05_left=$(pgrep -fc "setup_policy_server\.py" 2>/dev/null || echo 0) 6012=$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:6012/)"
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
echo "=== final stats ==="; python3 - <<'PY'
import glob,json
fs=glob.glob("/mnt/public/hhx/Sim/v2/farm_sync/node2_r6/pour_liquid_into_cup/selector0/layout*/episode.json")
s=f=0
for p in fs:
    try:
        d=json.load(open(p)); s+= 1 if d.get("success") else 0; f+= 0 if d.get("success") else 1
    except Exception: pass
print(f"eps={len(fs)} S={s} F={f} fail_rate={(f/len(fs)*100 if fs else 0):.1f}%")
PY
du -sh /opt/rd_media_r6 2>/dev/null
echo "=== done $(date +%H:%M:%S) ==="
