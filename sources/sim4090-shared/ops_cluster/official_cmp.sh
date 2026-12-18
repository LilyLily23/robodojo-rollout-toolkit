#!/bin/bash
# Official XPolicyLab eval client comparison (Lead/a100-ops 21:20): stack_blocks, R2SI 6014/7225, GPU4 (pause w3).
set -uo pipefail
B=/mnt/public/cwy/robodojo-x1pro
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
LOG=$L/official_cmp.log
exec >> "$LOG" 2>&1
echo "=== official_cmp start $(date +%F_%T) ==="
kill_tree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_tree "$c"; done; kill -9 "$r" 2>/dev/null; }
# pause w3 (GPU4/7225) to free the R2SI client
for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "stack_bowls_random 7225" | grep -v grep | awk '{print $1}'); do echo "pause w3 $pid"; kill_tree "$pid"; done
sleep 4
for pid in $(ps -eo pid,args | grep -F "takeover_rollout.py" | grep -F "7225" | grep -v grep | awk '{print $1}'); do kill_tree "$pid"; done
sleep 3
echo "7225 clients after pause: $(ss -tn 2>/dev/null | grep -c ":7225")"
set -u
export HOME=$B/home XDG_CACHE_HOME=$B/cache/xdg XDG_CONFIG_HOME=$B/home/.config XDG_DATA_HOME=$B/home/.local/share
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
export PYTHONPATH=$RD_ROOT:$RD_ROOT/XPolicyLab
export PATH=$B/env/bin:$PATH
export RD_CLUSTER_HOME=/opt/rd_home/w_official_sb
export ROBODOJO_RUN_ID="official_cmp_$(date +%H%M%S)"
mkdir -p "$RD_CLUSTER_HOME" "$L"
GPU=${GPU:-4}
bash "$OPS/purge_kit_state.sh"
cd /mnt/public/hhx/Sim
echo "--- run main.py GPU=$GPU num_envs=10 port=7225 $(date +%H:%M:%S)"
timeout 2400 "$B/env/bin/python" -u "$RD_ROOT/src/eval_client/main.py" \
  --task_name stack_blocks --env_cfg_type arx_x5 --num_envs 10 \
  --enable_cameras --kit_args " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera" \
  --device_id "$GPU" --policy_name WorldScape_Policy_2 --port 7225 \
  --protocol ws --policy_server_url ws://127.0.0.1:7225 \
  --additional_info "ckpt_name=wsp_2_posttrain_robotwin2_c2r_auto,action_type=joint" \
  --seed 0 --host 127.0.0.1 --headless >> "$L/official_cmp_stack_blocks.log" 2>&1
rc=$?
echo "--- main.py rc=$rc $(date +%H:%M:%S)"
echo "=== restore w3 $(date +%H:%M:%S) ==="
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 4 7225 "6,7" 8 > "$L/w_bowls_w3_g4_7225.log" 2>&1 < /dev/null &
sleep 3
echo "=== official_cmp DONE $(date +%H:%M:%S) ==="
