#!/bin/bash
# G5 rerun (server restarted, clean sessions): NO port_check probe. stack_blocks s0/l2/t0 attempt1 -> (if success) bowls l0/t0; pause/restore it4b.
set -uo pipefail
B=/mnt/public/cwy/robodojo-x1pro
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
H=/opt/rd_home/w_g5_ctl
OUT=/mnt/public/hhx/Sim/bowls_ab
LOG=$L/g5d_ctl.log
exec >> "$LOG" 2>&1
echo "=== g5d_ctl start $(date +%F_%T) ==="
kill_tree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_tree "$c"; done; kill -9 "$r" 2>/dev/null; }
echo "7240 curl=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:7240/) (no probe)"
for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "insert_tubes 7233 0,1,2,3,4,5,6,7" | grep -v grep | awk '{print $1}'); do echo "pause it4b $pid"; kill_tree "$pid"; done
sleep 5
for pid in $(ps -eo pid,args | grep -F "takeover_rollout.py" | grep -F "7233" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
sleep 3
run_cell(){ # task Lv lay outdir
  local task=$1 Lv=$2 lay=$3 out=$4
  local ep="$out/$task/selector0/layout$lay/t0/attempt1_episode.json"
  rm -f "$ep"; mkdir -p "$out"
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
  unset RD_DUMP_OBS RD_ACTION_REPEAT RD_SKIP_LAST_OBS
  export CUDA_VISIBLE_DEVICES=3
  export PYTHONUNBUFFERED=1
  cd /mnt/public/hhx/Sim
  bash "$OPS/purge_kit_state.sh"
  for try in 1 2; do
    echo "--- RUN task=$task L=$Lv layout=$lay try=$try server=7240 $(date +%H:%M:%S)"
    setsid nohup "$B/env/bin/python" /mnt/public/hhx/Sim/takeover_rollout.py \
      --task "$task" --selector 0 --layout "$lay" --t 0 --L "$Lv" \
      --traj "/mnt/public/hhx/Sim/farm/$task/selector0/layout$lay/traj.npz" \
      --server 7240 --out "$out" --headless --enable_cameras > "$L/g5d_${task}_l${lay}_t${try}.log" 2>&1 < /dev/null &
    local pid=$!
    for i in $(seq 1 120); do
      sleep 20
      if [ -f "$ep" ]; then sleep 3; echo "--- DONE: $(cat "$ep" | tr -d "\n" | cut -c1-340)"; kill_tree "$pid"; break; fi
      if ! kill -0 "$pid" 2>/dev/null && [ ! -f "$ep" ]; then echo "--- died"; break; fi
    done
    if [ -f "$ep" ]; then break; fi
    if grep -qE "Session capacity exhausted|Policy request failed" "$L/g5d_${task}_l${lay}_t${try}.log" 2>/dev/null; then echo "--- capacity exhausted -> wait 45s retry"; sleep 45; else echo "--- non-capacity failure; no retry"; break; fi
  done
  sleep 40   # let detached session be released (server grace 30s)
}
run_cell stack_blocks 550 2 "$OUT/out_r2si_robodojo_ctl"
SB_OK=$(/mnt/public/cwy/robodojo-x1pro/env/bin/python - <<'PY'
import json,glob
f=glob.glob("/mnt/public/hhx/Sim/bowls_ab/out_r2si_robodojo_ctl/stack_blocks/selector0/layout2/t0/attempt1_episode.json")
print("1" if f and json.load(open(f[0])).get("success") else "0")
PY
)
if [ "${SB_OK:-0}" = "1" ]; then
  echo "--- stack_blocks SUCCESS -> bowls l0/t0"
  run_cell stack_bowls_random 800 0 "$OUT/out_r2si_robodojo_bowls"
else
  echo "--- stack_blocks not success (SB_OK=$SB_OK); skip bowls"
fi
echo "=== restore it4b $(date +%H:%M:%S) ==="
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_tk_node2.sh" 3 insert_tubes 7233 "0,1,2,3,4,5,6,7" 8 > "$L/w_tk_it4b_g3_7233.log" 2>&1 < /dev/null &
sleep 3
echo "=== g5d_ctl ALL DONE $(date +%H:%M:%S) ==="
