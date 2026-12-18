#!/bin/bash
# After A(shrink2) finishes: run B(shrink1+dump) attempt1-only, then repeat8 timing test (L=3200, RD_ACTION_REPEAT=8); restart w4.
set -uo pipefail
B=/mnt/public/cwy/robodojo-x1pro
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
H=/opt/rd_home/w_ab_bowls
AB=/mnt/public/hhx/Sim/bowls_ab
mkdir -p "$H" "$L" "$AB/out_s2" "$AB/out_s1" "$AB/out_rep8"
LOG=$L/bowls_ab3.log
exec >> "$LOG" 2>&1
echo "=== bowls_ab3 start $(date +%F_%T) ==="
kill_subtree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_subtree "$c"; done; kill -9 "$r" 2>/dev/null; }
kill_rollouts(){ for pid in $(ps -eo pid,args | grep -E "takeover_rollout.py" | grep -v grep | awk '{print $1}'); do kill_subtree "$pid"; done; }
# 0) kill ab2 orchestrator so it doesn't start B concurrently; keep A python running
for pid in $(ps -eo pid,args | grep -F "ops_cluster/bowls_ab2.sh" | grep -v grep | awk '{print $1}'); do echo "kill ab2 orchestrator $pid"; kill -9 "$pid" 2>/dev/null; done
# 1) wait for A (shrink2) attempt1 episode, max 20 min
AEP="$AB/out_s2/stack_bowls_random/selector0/layout0/t0/attempt1_episode.json"
for i in $(seq 1 60); do
  [ -f "$AEP" ] && break
  sleep 20
done
if [ -f "$AEP" ]; then echo "--- A result: $(cat "$AEP" | tr -d "\n" | cut -c1-320)"; else echo "--- A timeout (no episode)"; fi
kill_rollouts
sleep 2
run_cell(){ # task Lv lay out shrink dump repeat
  local task=$1 Lv=$2 lay=$3 out=$4 shrink=$5 dump=$6 rep=$7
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
  export RD_ACTION_REPEAT=$rep
  [ -n "$dump" ] && export RD_DUMP_OBS="$dump" || unset RD_DUMP_OBS
  export CUDA_VISIBLE_DEVICES=3
  export PYTHONUNBUFFERED=1
  cd /mnt/public/hhx/Sim
  bash "$OPS/purge_kit_state.sh"
  echo "--- RUN task=$task L=$Lv layout=$lay shrink=$shrink repeat=$rep dump=${dump:-none} $(date +%H:%M:%S)"
  setsid nohup "$B/env/bin/python" /mnt/public/hhx/Sim/takeover_rollout.py \
    --task "$task" --selector 0 --layout "$lay" --t 0 --L "$Lv" \
    --traj "/mnt/public/hhx/Sim/farm/$task/selector0/layout$lay/traj.npz" \
    --server 7226 --out "$out" --headless --enable_cameras > "$L/ab3_${task}_l${lay}_s${shrink}_r${rep}.log" 2>&1 < /dev/null &
  local pid=$!
  for i in $(seq 1 200); do
    sleep 20
    if [ -f "$ep" ]; then sleep 3; echo "--- DONE: $(cat "$ep" | tr -d "\n" | cut -c1-320)"; kill_rollouts; break; fi
    if ! kill -0 "$pid" 2>/dev/null && [ ! -f "$ep" ]; then echo "--- process died without ep"; break; fi
  done
  sleep 2
}
# 2) B: shrink=1 with obs dump (attempt1 only)
run_cell stack_bowls_random 800 0 "$AB/out_s1" 1 "$AB/s1_obs.npz" 1
# 3) repeat8 timing test (L=3200 -> env cap 6400; 800 expert actions * 8 envsteps)
run_cell stack_bowls_random 3200 0 "$AB/out_rep8" 2 "" 8
echo "=== bowls_ab3 done; restart w4 $(date +%F_%T) ==="
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 3 7226 "0,1,2,3,4,5,6,7" 8 > "$L/w_bowls_w4_g3_7226.log" 2>&1 < /dev/null &
sleep 3
echo "=== bowls_ab3 ALL DONE $(date +%H:%M:%S) ==="
