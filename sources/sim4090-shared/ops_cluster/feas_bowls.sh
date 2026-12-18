#!/bin/bash
G=/mnt/public/hhx/Sim/projects/RoboDojo
echo "=== Eval_Layout seeds per task (total json) ==="
for t in stack_bowls_random stack_bowls stack_blocks insert_tubes; do
  n=$(ls "$G/Assets/Eval_Layout/RoboDojo/arx_x5"/*/${t}_*.json 2>/dev/null | wc -l)
  echo "$t: $n layouts"
done
echo "=== farm inventory (node2-visible) ==="
for t in stack_blocks insert_tubes stack_blocks_random; do
  for s in 0 1 2 3; do n=$(find /mnt/public/hhx/Sim/farm/$t/selector$s -name episode.json 2>/dev/null | wc -l); [ "$n" != "0" ] && echo "$t selector$s: $n"
  done
done
echo "=== farm dir sizes ==="; du -sh /mnt/public/hhx/Sim/farm/* 2>/dev/null
echo "=== A100/tunnels ==="
for p in 6025 6026; do printf "%s=%s " $p "$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:6025/ >/dev/null 2>&1; echo)"; done
for p in 7211 7212 7213 7214 7215 7216 7217; do printf "%s=%s " $p "$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/)"; done; echo
echo "=== wait tail ==="; tail -2 /opt/rd_home/logs/wait_a100_restore.log
