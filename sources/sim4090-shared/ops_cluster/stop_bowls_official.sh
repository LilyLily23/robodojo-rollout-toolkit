#!/bin/bash
# Stop-loss: stop 4 bowls workers + farm + B run + old official_cmp; prep tunnels; run official comparison on 6015/7226 (GPU3).
set -uo pipefail
B=/mnt/public/cwy/robodojo-x1pro
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
LOG=$L/stop_bowls_official.log
exec >> "$LOG" 2>&1
echo "=== stop_bowls_official start $(date +%F_%T) ==="
kill_tree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_tree "$c"; done; kill -9 "$r" 2>/dev/null; }
# kill orchestrators first
for pat in bowls_ab4.sh control_sb_7225.sh official_cmp.sh bowls_ab3.sh; do
  for pid in $(ps -eo pid,args | grep -F "ops_cluster/$pat" | grep -v grep | awk '{print $1}'); do echo "kill $pat $pid"; kill -9 "$pid" 2>/dev/null; done
done
# kill all takeover/run_tcurve python (bowls workers, B run, official_cmp python)
for pid in $(ps -eo pid,args | grep -E "takeover_rollout.py|run_tcurve.sh" | grep -v grep | awk '{print $1}'); do echo "kill rollout $pid"; kill_tree "$pid"; done
# kill bowls + farm cluster_workers
for pid in $(ps -eo pid,args | grep -F "ops/cluster_worker.sh" | grep -F "stack_bowls_random" | grep -v grep | awk '{print $1}'); do echo "kill bowls worker $pid"; kill_tree "$pid"; done
for pid in $(ps -eo pid,args | grep -F "w_farm_node2.sh" | grep -v grep | awk '{print $1}'); do echo "kill farm wrapper $pid"; kill_tree "$pid"; done
for pid in $(ps -eo pid,args | grep -E "farm_rollout.py" | grep -v grep | awk '{print $1}'); do echo "kill farm rollout $pid"; kill_tree "$pid"; done
sleep 5
echo "left: bowls_workers=$(ps -eo args | grep -F "cluster_worker.sh" | grep -v grep | grep -c stack_bowls) farm=$(ps -eo args | grep -c "[f]arm_rollout") rollouts=$(ps -eo args | grep -c "[t]akeover_rollout.py")"
# tunnels inventory
echo "--- tunnels now ---"
for lp in 7202 7206 7207 7208 7210 7211 7212 7213 7214 7215 7216 7217 7218 7219 7220 7221 7222 7223 7224 7225 7226; do
  code=$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$lp/" 2>/dev/null)
  tgt=$(ps -eo args | grep -F -- "-L ${lp}:" | grep -v grep | sed -E 's/.*-L [0-9]+:localhost:([0-9]+).*/\1/' | head -1)
  [ "$code" = "000" ] && [ -z "$tgt" ] && continue
  echo "lp=$lp code=$code target=${tgt:-?}"
done
# new tunnels 6023/6025 (may be 000 until a100-ops up)
mk_tunnel(){ local lp=$1 rp=$2
  for pid in $(ps -eo pid,args | grep -F -- "-L ${lp}:localhost:" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
  setsid nohup ssh -N -p 41275 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no -L "${lp}:localhost:${rp}" root@113.56.214.18 >> "$L/tunnel_${lp}.log" 2>&1 < /dev/null &
  sleep 2
  echo "tunnel lp=$lp -> rp=$rp code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:${lp}/)"
}
mk_tunnel 7218 6023
mk_tunnel 7221 6023
mk_tunnel 7222 6025
mk_tunnel 7223 6025
# official comparison on 6015/7226 with GPU3 (freed)
echo "--- official cmp on 7226 GPU3 $(date +%H:%M:%S)"
set -u
export HOME=$B/home XDG_CACHE_HOME=$B/cache/xdg XDG_CONFIG_HOME=$B/home/.config XDG_DATA_HOME=$B/home/.local/share
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
export PYTHONPATH=$RD_ROOT:$RD_ROOT/XPolicyLab
export PATH=$B/env/bin:$PATH
export RD_CLUSTER_HOME=/opt/rd_home/w_official_sb2
export ROBODOJO_RUN_ID="official_cmp_$(date +%H%M%S)"
mkdir -p "$RD_CLUSTER_HOME"
bash "$OPS/purge_kit_state.sh"
cd /mnt/public/hhx/Sim
timeout 2400 "$B/env/bin/python" -u "$RD_ROOT/src/eval_client/main.py" \
  --task_name stack_blocks --env_cfg_type arx_x5 --num_envs 10 \
  --enable_cameras --kit_args " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera" \
  --device_id 3 --policy_name WorldScape_Policy_2 --port 7226 \
  --protocol ws --policy_server_url ws://127.0.0.1:7226 \
  --additional_info "ckpt_name=wsp_2_posttrain_robotwin2_c2r_auto,action_type=joint" \
  --seed 0 --host 127.0.0.1 --headless > "$L/official_cmp_stack_blocks_7226.log" 2>&1
echo "--- official cmp rc=$? $(date +%H:%M:%S)"
echo "=== stop_bowls_official DONE $(date +%H:%M:%S) ==="
