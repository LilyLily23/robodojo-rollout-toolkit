#!/bin/bash
# Parallel stack_blocks control on 7225 (pause w3), then wait B, restore w3/w4, push artifacts to A100.
set -uo pipefail
B=/mnt/public/cwy/robodojo-x1pro
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
H=/opt/rd_home/w_ab_bowls
AB=/mnt/public/hhx/Sim/bowls_ab
A100=root@113.56.214.18
mkdir -p "$H" "$L" "$AB/out_sbctl"
LOG=$L/control_sb_7225.log
exec >> "$LOG" 2>&1
echo "=== control_sb_7225 start $(date +%F_%T) ==="
kill_tree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_tree "$c"; done; kill -9 "$r" 2>/dev/null; }
kill_pid(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_pid "$c"; done; kill -9 "$r" 2>/dev/null; }
# pause w3 (7225)
for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "stack_bowls_random 7225" | grep -v grep | awk '{print $1}'); do echo "pause w3 $pid"; kill_tree "$pid"; done
sleep 4
for pid in $(ps -eo pid,args | grep -F "takeover_rollout.py" | grep -F "7225" | grep -v grep | awk '{print $1}'); do kill_pid "$pid"; done
sleep 3
run_control(){
  local out="$AB/out_sbctl"
  local ep="$out/stack_blocks/selector0/layout2/t0/attempt1_episode.json"
  rm -f "$ep"; mkdir -p "$out"
  export HOME=$H XDG_CACHE_HOME=$H/.cache XDG_CONFIG_HOME=$H/.config XDG_DATA_HOME=$H/.local/share
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
  export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
  export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
  export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
  export RD_CLUSTER_HOME=$H
  export RD_OBS_SHRINK=2
  export RD_EXPERT_OBS_INTERVAL=1
  unset RD_DUMP_OBS
  export CUDA_VISIBLE_DEVICES=4
  export PYTHONUNBUFFERED=1
  cd /mnt/public/hhx/Sim
  bash "$OPS/purge_kit_state.sh"
  echo "--- CONTROL RUN stack_blocks s0/l2/t0 L=550 port=7225 $(date +%H:%M:%S)"
  setsid nohup "$B/env/bin/python" /mnt/public/hhx/Sim/takeover_rollout.py \
    --task stack_blocks --selector 0 --layout 2 --t 0 --L 550 \
    --traj /mnt/public/hhx/Sim/farm/stack_blocks/selector0/layout2/traj.npz \
    --server 7225 --out "$out" --headless --enable_cameras > "$L/control_sb_7225_run.log" 2>&1 < /dev/null &
  local pid=$!
  for i in $(seq 1 90); do sleep 20; if [ -f "$ep" ]; then sleep 3; echo "--- CONTROL DONE: $(cat "$ep" | tr -d "\n" | cut -c1-320)"; kill_pid "$pid"; break; fi; if ! kill -0 "$pid" 2>/dev/null && [ ! -f "$ep" ]; then echo "--- control died without ep"; break; fi; done
  sleep 2
}
run_control
# restore w3
echo "=== restore w3 $(date +%H:%M:%S) ==="
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 4 7225 "6,7" 8 > "$L/w_bowls_w3_g4_7225.log" 2>&1 < /dev/null &
# wait for B ep on 7226
BEP="$AB/out_s1/stack_bowls_random/selector0/layout0/t0/attempt1_episode.json"
for i in $(seq 1 90); do [ -f "$BEP" ] && break; sleep 20; done
if [ -f "$BEP" ]; then echo "--- B(shrink1) result: $(cat "$BEP" | tr -d "\n" | cut -c1-320)"; else echo "--- B no episode (timeout)"; fi
for pid in $(ps -eo pid,args | grep -F "takeover_rollout.py" | grep -F "7226" | grep -v grep | awk '{print $1}'); do kill_pid "$pid"; done
sleep 2
# restore w4
echo "=== restore w4 $(date +%H:%M:%S) ==="
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 3 7226 "0,1,2,3,4,5,6,7" 8 > "$L/w_bowls_w4_g3_7226.log" 2>&1 < /dev/null &
sleep 3
# push artifacts
echo "=== push artifacts $(date +%H:%M:%S) ==="
timeout 240 scp -q -P 41275 -o StrictHostKeyChecking=no -r "$AB/out_s2" "$AB/out_s1" "$AB/out_sbctl" root@$A100:/mnt/public/hhx/timing_value_rd/s4_ops/diag_pull/bowls_ab 2>&1 | tail -3
for f in "$AB/s1_obs.npz" "$AB/s2_obs.npz"; do [ -f "$f" ] && timeout 120 scp -q -P 41275 -o StrictHostKeyChecking=no "$f" root@$A100:/mnt/public/hhx/timing_value_rd/s4_ops/diag_pull/bowls_ab/ 2>&1 | tail -2; done
echo "=== control_sb_7225 ALL DONE $(date +%H:%M:%S) ==="
