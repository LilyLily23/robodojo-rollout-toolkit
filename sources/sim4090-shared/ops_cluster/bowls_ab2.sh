#!/bin/bash
# Lead-spec A/B/C: shrink2(dump), shrink1(dump), shrink1(repro), then stack_blocks control; w4 stays stopped until end.
set -uo pipefail
B=/mnt/public/cwy/robodojo-x1pro
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
H=/opt/rd_home/w_ab_bowls
AB=/mnt/public/hhx/Sim/bowls_ab
mkdir -p "$H" "$L" "$AB/out_s2" "$AB/out_s1" "$AB/out_s1b" "$AB/out_sbctl"
LOG=$L/bowls_ab2.log
echo "=== bowls_ab2 start $(date +%F_%T) ===" | tee -a "$LOG"
kill_subtree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_subtree "$c"; done; kill -9 "$r" 2>/dev/null; }
# stop any leftover A/B python and w4
for pid in $(ps -eo pid,args | grep -E "takeover_rollout.py" | grep -v grep | awk '{print $1}'); do kill_subtree "$pid"; done
for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "stack_bowls_random 7226" | grep -v grep | awk '{print $1}'); do kill_subtree "$pid"; done
sleep 3
run_cell(){ # task L layout outdir shrink dump
  local task=$1 Lv=$2 lay=$3 out=$4 shrink=$5 dump=$6
  local ep="$out/$task/selector0/layout$lay/t0/attempt1_episode.json"
  rm -f "$ep"
  export HOME=$H XDG_CACHE_HOME=$H/.cache XDG_CONFIG_HOME=$H/.config XDG_DATA_HOME=$H/.local/share
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
  export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
  export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
  export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
  export RD_CLUSTER_HOME=$H
  export RD_OBS_SHRINK=$shrink
  export RD_EXPERT_OBS_INTERVAL=1
  [ -n "$dump" ] && export RD_DUMP_OBS="$dump" || unset RD_DUMP_OBS
  export CUDA_VISIBLE_DEVICES=3
  export PYTHONUNBUFFERED=1
  cd /mnt/public/hhx/Sim
  bash "$OPS/purge_kit_state.sh"
  echo "--- RUN task=$task L=$Lv layout=$lay shrink=$shrink dump=${dump:-none} out=$out $(date +%H:%M:%S)" | tee -a "$LOG"
  setsid nohup "$B/env/bin/python" /mnt/public/hhx/Sim/takeover_rollout.py \
    --task "$task" --selector 0 --layout "$lay" --t 0 --L "$Lv" \
    --traj "/mnt/public/hhx/Sim/farm/$task/selector0/layout$lay/traj.npz" \
    --server 7226 --out "$out" --headless --enable_cameras >> "$L/ab2_${task}_l${lay}_s${shrink}.log" 2>&1 < /dev/null &
  local pid=$!
  for i in $(seq 1 90); do
    sleep 20
    if [ -f "$ep" ]; then
      sleep 3
      echo "--- attempt1 done: $(cat "$ep" | tr -d "\n" | cut -c1-300)" | tee -a "$LOG"
      pkill -9 -P "$pid" 2>/dev/null; kill -9 "$pid" 2>/dev/null
      for c in $(ps -eo pid,args | grep -E "takeover_rollout.py" | grep -v grep | awk '{print $1}'); do kill -9 "$c" 2>/dev/null; done
      break
    fi
    if ! kill -0 "$pid" 2>/dev/null && [ ! -f "$ep" ]; then echo "--- process died without episode" | tee -a "$LOG"; break; fi
  done
  sleep 2
}
run_cell stack_bowls_random 800 0 "$AB/out_s2"  2 "$AB/s2_obs.npz"
run_cell stack_bowls_random 800 0 "$AB/out_s1"  1 "$AB/s1_obs.npz"
run_cell stack_bowls_random 800 0 "$AB/out_s1b" 1 ""
run_cell stack_blocks       550 2 "$AB/out_sbctl" 2 ""
echo "=== A/B/C + control done $(date +%F_%T); restart w4 ===" | tee -a "$LOG"
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 3 7226 "0,1,2,3,4,5,6,7" 8 > "$L/w_bowls_w4_g3_7226.log" 2>&1 < /dev/null &
sleep 3
echo "=== bowls_ab2 ALL DONE $(date +%H:%M:%S) ===" | tee -a "$LOG"
