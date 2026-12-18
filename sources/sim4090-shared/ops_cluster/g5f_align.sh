#!/bin/bash
# A rerun (align_blocks t=0 L=200) with larger WS ping timeout; last R2SI cell tonight. Restore it4b after.
set -uo pipefail
B=/mnt/public/cwy/robodojo-x1pro
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
H=/opt/rd_home/w_g5_ctl
OUT=/mnt/public/hhx/Sim/bowls_ab
LOG=$L/g5f_align.log
exec >> "$LOG" 2>&1
echo "=== g5f_align start $(date +%F_%T) ==="
kill_tree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_tree "$c"; done; kill -9 "$r" 2>/dev/null; }
echo "7240 curl=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:7240/)"
for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "insert_tubes 7233 0,1,2,3,4,5,6,7" | grep -v grep | awk '{print $1}'); do echo "pause it4b $pid"; kill_tree "$pid"; done
sleep 5
for pid in $(ps -eo pid,args | grep -F "takeover_rollout.py" | grep -F "7233" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
sleep 3
export HOME=$H XDG_CACHE_HOME=$H/.cache XDG_CONFIG_HOME=$H/.config XDG_DATA_HOME=$H/.local/share
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
export RD_CLUSTER_HOME=$H
export RD_OBS_SHRINK=1
export RD_EXPERT_OBS_INTERVAL=1
export RD_EXPERT_PRE_OBS_ONCE=1
export RD_WS_PING_TIMEOUT=1800
export RD_WS_PING_INTERVAL=60
unset RD_DUMP_OBS RD_ACTION_REPEAT RD_SKIP_LAST_OBS
export CUDA_VISIBLE_DEVICES=3
export PYTHONUNBUFFERED=1
cd /mnt/public/hhx/Sim
bash "$OPS/purge_kit_state.sh"
EP="$OUT/out_r2si_robodojo_align/align_blocks/selector0/layout0/t0/attempt1_episode.json"
rm -f "$EP"
echo "--- RUN align_blocks L=200 (ping 1800/60) $(date +%H:%M:%S)"
setsid nohup "$B/env/bin/python" /mnt/public/hhx/Sim/takeover_rollout.py \
  --task align_blocks --selector 0 --layout 0 --t 0 --L 200 \
  --traj /mnt/public/hhx/Sim/farm/stack_blocks/selector0/layout2/traj.npz \
  --server 7240 --out "$OUT/out_r2si_robodojo_align" --headless --enable_cameras > "$L/g5f_align_blocks_l0.log" 2>&1 < /dev/null &
pid=$!
for i in $(seq 1 90); do
  sleep 20
  if [ -f "$EP" ]; then sleep 3; echo "--- DONE: $(cat "$EP" | tr -d "\n" | cut -c1-340)"; kill_tree "$pid"; break; fi
  if ! kill -0 "$pid" 2>/dev/null && [ ! -f "$EP" ]; then echo "--- died"; break; fi
done
sleep 40
echo "=== restore it4b $(date +%H:%M:%S) ==="
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_tk_node2.sh" 3 insert_tubes 7233 "0,1,2,3,4,5,6,7" 8 > "$L/w_tk_it4b_g3_7233.log" 2>&1 < /dev/null &
sleep 3
echo "=== g5f_align ALL DONE $(date +%H:%M:%S) ==="
