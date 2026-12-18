#!/bin/bash
G=/mnt/public/hhx/Sim
echo "=== FARM inventory ==="
for t in stack_blocks insert_tubes stack_blocks_random; do
  for s in 0 1 2 3; do
    d="$G/farm/$t/selector$s"
    [ -d "$d" ] || continue
    ep=$(find "$d" -name episode.json 2>/dev/null | wc -l)
    lay=$(find "$d" -maxdepth 1 -mindepth 1 -type d 2>/dev/null | wc -l)
    [ "$ep" != "0" ] && echo "$t selector$s: episodes=$ep layouts_dirs=$lay"
  done
done
echo "=== farm sizes ==="; du -sh $G/farm/* 2>/dev/null
echo "=== Pi_05 assets ==="
ls -la $G/pi05_ckpt/RoboDojo-sim-arx_x5-joint-0/59999 2>/dev/null | head -5
du -sh $G/pi05_ckpt 2>/dev/null; du -sh $G/pi05_env 2>/dev/null
echo "=== takeover grid progress ==="
tot=$(find $G/takeover -name best_of_3.json 2>/dev/null | wc -l)
echo "done=$tot / 630"
echo "=== per task done ==="
for t in insert_tubes stack_blocks; do echo "$t: $(find $G/takeover/$t -name best_of_3.json 2>/dev/null | wc -l)"; done
echo "=== per task/T success ==="
for t in insert_tubes stack_blocks; do for tt in 0 0.15 0.3 0.5 0.7 0.9; do tou=$(find $G/takeover/$t -path "*/t$tt/*" -name best_of_3.json 2>/dev/null | wc -l); [ "$tou" = "0" ] && continue; suc=0; for f in $G/takeover/$t/selector*/layout*/t$tt/best_of_3.json; do [ -f "$f" ] || continue; s=$(python3 -c "import json,sys;print(1 if json.load(open(sys.argv[1])).get('success') else 0)" "$f" 2>/dev/null||echo 0); suc=$((suc+s)); done; echo "$t t$tt: done=$tou success=$suc"; done; done
echo "=== pi05 log size / 6011 ==="; curl -s -o /dev/null -w "pi05=%{http_code}\n" http://127.0.0.1:6011/
echo "=== A100/tunnels now ==="
for p in 7211 7212 7213 7214 7215; do printf "%s=%s " $p $(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:$p/); done; echo
echo "=== wait log ==="; tail -3 /opt/rd_home/logs/wait_a100_restore.log
