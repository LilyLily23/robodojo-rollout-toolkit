#!/bin/bash
# ab4: capture A ep -> B(shrink1+dump) on 7226 -> stack_blocks control on 7225 (pause w3) -> restore w3/w4; push artifacts.
set -uo pipefail
B=/mnt/public/cwy/robodojo-x1pro
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
H=/opt/rd_home/w_ab_bowls
AB=/mnt/public/hhx/Sim/bowls_ab
A100=root@113.56.214.18
mkdir -p "$H" "$L" "$AB/out_s2" "$AB/out_s1" "$AB/out_sbctl"
LOG=$L/bowls_ab4.log
exec >> "$LOG" 2>&1
echo "=== bowls_ab4 start $(date +%F_%T) ==="
kill_tree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_tree "$c"; done; kill -9 "$r" 2>/dev/null; }
kill_pid(){ local r=$1; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_pid "$c"; done; kill -9 "$r" 2>/dev/null; }
# 1) wait for A ep
AEP="$AB/out_s2/stack_bowls_random/selector0/layout0/t0/attempt1_episode.json"
for i in $(seq 1 30); do [ -f "$AEP" ] && break; sleep 20; done
if [ -f "$AEP" ]; then echo "--- A(shrink2) result: $(cat "$AEP" | tr -d "\n" | cut -c1-320)"; else echo "--- A no episode (timeout)"; fi
# kill A run pids (specific: those launched with out_s2)
for pid in $(ps -eo pid,args | grep -F "out_s2" | grep -v grep | awk '{print $1}'); do kill_pid "$pid"; done
for pid in $(ps -eo pid,args | grep -F "takeover_rollout.py" | grep -F "stack_bowls_random" | grep -F "out_s2" | grep -v grep | awk '{print $1}'); do kill_pid "$pid"; done
sleep 3
run_cell(){ # port task Lv lay out shrink dump
  local port=$1 task=$2 Lv=$3 lay=$4 out=$5 shrink=$6 dump=$7
  local ep="$out/$task/selector0/layout$lay/t0/attempt1_episode.json"
  rm -f "$ep"; mkdir -p "$out"
  export HOME=$H XDG_CACHE_HOME=$H/.cache XDG_CONFIG_HOME=$H/.config XDG_DATA_HOME=$H/.local/share
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
  export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
  export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
  export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
  export RD_CLUSTER_HOME=$H
  export RD_OBS_SHRINK=$shrink
  export RD_EXPERT_OBS_INTERVAL=1
  export CUDA_VISIBLE_DEVICES=3
  export PYTHONUNBUFFERED=1
  if [ -n "$dump" ]; then export RD_DUMP_OBS="$dump"; else unset RD_DUMP_OBS; fi
  cd /mnt/public/hhx/Sim
  bash "$OPS/purge_kit_state.sh"
  echo "--- RUN port=$port task=$task L=$Lv layout=$lay shrink=$shrink dump=${dump:-none} $(date +%H:%M:%S)"
  setsid nohup "$B/env/bin/python" /mnt/public/hhx/Sim/takeover_rollout.py \
    --task "$task" --selector 0 --layout "$lay" --t 0 --L "$Lv" \
    --traj "/mnt/public/hhx/Sim/farm/$task/selector0/layout$lay/traj.npz" \
    --server "$port" --out "$out" --headless --enable_cameras > "$L/ab4_${task}_l${lay}_s${shrink}_p${port}.log" 2>&1 < /dev/null &
  local pid=$!
  for i in $(seq 1 200); do
    sleep 20
    if [ -f "$ep" ]; then sleep 3; echo "--- DONE: $(cat "$ep" | tr -d "\n" | cut -c1-320)"; kill_pid "$pid"; break; fi
    if ! kill -0 "$pid" 2>/dev/null && [ ! -f "$ep" ]; then echo "--- dead without ep"; break; fi
  done
  sleep 2
}
# 2) B: shrink=1 + obs dump on 6015/7226
run_cell 7226 stack_bowls_random 800 0 "$AB/out_s1" 1 "$AB/s1_obs.npz"
# 3) stack_blocks control on 6014/7225: pause w3 first
for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "stack_bowls_random 7225" | grep -v grep | awk '{print $1}'); do echo "pause w3 $pid"; kill_tree "$pid"; done
sleep 4
for pid in $(ps -eo pid,args | grep -E "takeover_rollout.py" | grep -F "7225" | grep -v grep | awk '{print $1}'); do kill_pid "$pid"; done
sleep 3
run_cell 7225 stack_blocks 550 2 "$AB/out_sbctl" 2 ""
# 4) restore w3 and w4
echo "=== restore w3 + w4 $(date +%H:%M:%S) ==="
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 4 7225 "6,7" 8 > "$L/w_bowls_w3_g4_7225.log" 2>&1 < /dev/null &
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 3 7226 "0,1,2,3,4,5,6,7" 8 > "$L/w_bowls_w4_g3_7226.log" 2>&1 < /dev/null &
sleep 5
# 5) push artifacts to A100
echo "=== push artifacts to A100 $(date +%H:%M:%S) ==="
timeout 180 scp -q -P 41275 -o StrictHostKeyChecking=no -r "$AB/out_s2" "$AB/out_s1" "$AB/out_sbctl" root@$A100:/mnt/public/hhx/timing_value_rd/s4_ops/diag_pull/bowls_ab 2>&1 | tail -3
[ -f "$AB/s1_obs.npz" ] && timeout 120 scp -q -P 41275 -o StrictHostKeyChecking=no "$AB/s1_obs.npz" root@$A100:/mnt/public/hhx/timing_value_rd/s4_ops/diag_pull/bowls_ab/ 2>&1 | tail -2
echo "=== bowls_ab4 ALL DONE $(date +%H:%M:%S) ==="
