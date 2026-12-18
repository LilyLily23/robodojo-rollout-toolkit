#!/bin/bash
# Official eval retry with smaller num_envs (10-env OOM on 24G). Tries 2 then 1.
set -uo pipefail
B=/mnt/public/cwy/robodojo-x1pro
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
LOG=$L/official_cmp_retry.log
exec >> "$LOG" 2>&1
echo "=== official_cmp_retry $(date +%F_%T) ==="
# ensure GPU3 has no stale official procs
for pid in $(ps -eo pid,args | grep -F "eval_client/main.py" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
sleep 2
set -u
for NE in 2 1; do
  export HOME=$B/home XDG_CACHE_HOME=$B/cache/xdg XDG_CONFIG_HOME=$B/home/.config XDG_DATA_HOME=$B/home/.local/share
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
  export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
  export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
  export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
  export PYTHONPATH=$RD_ROOT:$RD_ROOT/XPolicyLab
  export PATH=$B/env/bin:$PATH
  export RD_CLUSTER_HOME=/opt/rd_home/w_official_sb2
  export ROBODOJO_RUN_ID="official_cmp_ne${NE}_$(date +%H%M%S)"
  mkdir -p "$RD_CLUSTER_HOME"
  bash "$OPS/purge_kit_state.sh"
  cd /mnt/public/hhx/Sim
  echo "--- attempt num_envs=$NE $(date +%H:%M:%S)"
  timeout 1500 "$B/env/bin/python" -u "$RD_ROOT/src/eval_client/main.py" \
    --task_name stack_blocks --env_cfg_type arx_x5 --num_envs "$NE" \
    --enable_cameras --kit_args " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera" \
    --device_id 3 --policy_name WorldScape_Policy_2 --port 7226 \
    --protocol ws --policy_server_url ws://127.0.0.1:7226 \
    --additional_info "ckpt_name=wsp_2_posttrain_robotwin2_c2r_auto,action_type=joint" \
    --seed 0 --host 127.0.0.1 --headless > "$L/official_cmp_stack_blocks_ne${NE}.log" 2>&1
  rc=$?
  echo "--- num_envs=$NE rc=$rc $(date +%H:%M:%S)"
  if [ "$rc" = "0" ]; then echo "SUCCESS_RUN num_envs=$NE"; break; fi
  if grep -q "OUT_OF_DEVICE_MEMORY\|OutOfMemory\|CUDA out of memory" "$L/official_cmp_stack_blocks_ne${NE}.log" 2>/dev/null; then echo "OOM at num_envs=$NE, retry smaller"; else echo "non-OOM failure rc=$rc; stop retry"; break; fi
done
echo "--- eval_result tail ---"; ls -la /mnt/public/hhx/Sim/eval_result 2>/dev/null | tail -5
echo "=== official_cmp_retry DONE $(date +%H:%M:%S) ==="
