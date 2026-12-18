#!/bin/bash
# Start π0.5 farm r6 on node2: Pi_05 server 6012 on gpu6 (local ckpt), Isaac worker gpu7 (pour_liquid selector0 layouts0-99, RD_FARM_RECORD=1).
set -uo pipefail
L=/opt/rd_home/logs
LOG=$L/start_farm_r6.log
exec >> "$LOG" 2>&1
echo "=== start_farm_r6 $(date +%F_%T) ==="
# 1) clean leftover fold E smoke (SIGTERM only)
for pid in $(pgrep -f "takeover_wallx\.py" 2>/dev/null); do echo "TERM wallx smoke $pid"; kill -TERM "$pid" 2>/dev/null; done
for pid in $(pgrep -f "run_dagger_chain\.sh" 2>/dev/null); do echo "TERM chain $pid"; kill -TERM "$pid" 2>/dev/null; done
# 2) register node2_r6 in sources.py
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
$PY - <<'PY'
p="/mnt/public/hhx/Sim/v2/dagger_v1/scripts/sources.py"
s=open(p).read()
if "node2_r6" not in s:
    import re
    s=re.sub(r'SOURCES = \[(.*?)\]', lambda m: 'SOURCES = ['+m.group(1).rstrip()+', "node2_r6"]', s, flags=re.S)
    open(p,'w').write(s); print("sources.py: added node2_r6")
else: print("sources.py: node2_r6 already present")
PY
grep -n "SOURCES" /mnt/public/hhx/Sim/v2/dagger_v1/scripts/sources.py | head -2
# 3) dirs
mkdir -p /mnt/public/hhx/Sim/v2/farm_sync/node2_r6 /opt/rd_media_r6
# 4) start Pi_05 6012 on gpu6 (local ckpt)
setsid nohup env XLA_MEM_FRACTION=0.6 PI05_CKPT=/opt/pi05_ckpt_local/RoboDojo-sim-arx_x5-joint-0 \
  bash /mnt/public/hhx/Sim/pi05_start.sh 6 6012 pour_liquid_into_cup "$L/pi05_local_6012_r6.log" \
  > "$L/pi05_start_6012_r6.out" 2>&1 < /dev/null &
echo "pi05 6012 starting on gpu6"
for i in $(seq 1 60); do c=$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:6012/ 2>/dev/null); [ "$c" = "426" ] && { echo "6012 ready after $((i*5))s"; break; }; sleep 5; done
echo "6012_final=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:6012/)"
# 5) start farm worker on gpu7
setsid nohup env RD_FARM_RECORD=1 RD_MEDIA_ROOT=/opt/rd_media_r6 RD_OBS_SHRINK=2 CUDA_VISIBLE_DEVICES=7 \
  /mnt/public/cwy/robodojo-x1pro/env/bin/python /mnt/public/hhx/Sim/farm_rollout.py \
  --task pour_liquid_into_cup --selector 0 --layouts 0-99 --server 6012 \
  --out /mnt/public/hhx/Sim/v2/farm_sync/node2_r6 --headless --enable_cameras \
  > "$L/farm_r6_pour.log" 2>&1 < /dev/null &
echo "farm worker gpu7 started (pour selector0 layouts0-99)"
sleep 20
echo "=== procs ==="; pgrep -af "farm_rollout\.py|setup_policy_server" | grep -v pgrep | cut -c1-115
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader | sed -n "7p;8p"
echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"
echo "=== done $(date +%H:%M:%S) ==="
