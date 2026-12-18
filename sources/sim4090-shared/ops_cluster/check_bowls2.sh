#!/bin/bash
G=/mnt/public/hhx/Sim/projects/RoboDojo
echo "=== stack_bowls_random.yml FULL (1-25) ==="
head -25 "$G/task/RoboDojo/config/stack_bowls_random.yml"
echo "=== stack_blocks.yml head (compare) ==="
head -12 "$G/task/RoboDojo/config/stack_blocks.yml"
echo "=== Eval_Layout tasks ==="
ls "$G/Assets/Eval_Layout" 2>/dev/null | head -40
echo "=== bowls in Eval_Layout/Object ==="
find "$G/Assets/Eval_Layout" -maxdepth 2 -iname "*bowl*" 2>/dev/null | head -10
find "$G/Assets/Object" -maxdepth 3 -iname "*bowl*" 2>/dev/null | head -10
echo "=== Object/RoboDojo top ==="
ls "$G/Assets/Object/RoboDojo" 2>/dev/null | head -30
echo "=== wait log / A100 ==="
tail -3 /opt/rd_home/logs/wait_a100_restore.log
for p in 6025 6026; do printf "%s=%s " $p "$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/)"; done; echo
