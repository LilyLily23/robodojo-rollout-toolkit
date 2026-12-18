#!/bin/bash
G=/mnt/public/hhx/Sim/projects/RoboDojo
echo "=== stack_bowls_random.yml (head 30) ==="
sed -n 1,30p "$G/task/RoboDojo/config/stack_bowls_random.yml"
echo "=== scene/sim refs ==="
grep -nE "sim:|scene:|robot:|camera:|benchmark|task_name|type:" "$G/task/RoboDojo/config/stack_bowls_random.yml" | head -20
echo "=== env config arx_x5 scene/sim files ==="
ls "$G/env_cfg/sim" "$G/env_cfg/scene" 2>/dev/null | head -20
echo "=== Assets tree top ==="
ls "$G/Assets" 2>/dev/null | head -20
echo "=== search bowl assets ==="
find "$G/Assets" -maxdepth 3 -iname "*bowl*" 2>/dev/null | head -10
echo "=== Clutter clutter.yml ==="
find "$G/Assets" -path "*Clutter/clutter.yml" 2>/dev/null | head -3
echo "=== farm_rollout task wiring ==="
grep -nE "task_name|eval_cfg|task_registry|ENV_CONFIG_PATH|seed=" /mnt/public/hhx/Sim/farm_rollout.py | head -15
echo "=== wait_a100 log ==="
tail -4 /opt/rd_home/logs/wait_a100_restore.log 2>/dev/null
echo "=== A100 health ==="
for p in 6025 6026; do printf "%s=%s " $p "$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/)"; done; echo
