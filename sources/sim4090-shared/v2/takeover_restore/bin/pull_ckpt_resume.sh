#!/bin/bash
# Single-stream, append-resume checkpoint pull A100 -> node2 shared fs.
# Monotonic: every attempt appends from the current file size, so a dropped
# connection never loses progress. Safe to re-run / restart at any time.
#   nohup /mnt/public/hhx/Sim/v2/takeover_restore/bin/pull_ckpt_resume.sh &
SRC=/mnt/public/hhx/timing_value_rd/ckpts/wall-oss-1.0-lite-robodojo/checkpoint/model.safetensors
N=24433177504
DST=${DST:-/mnt/public/hhx/Sim/v2/takeover_restore/ckpts/wall-oss-1.0-lite-robodojo/checkpoint/model.safetensors}
LOG=${LOG:-/mnt/public/hhx/Sim/v2/takeover_restore/logs/pull_ckpt_resume.log}
mkdir -p "$(dirname "$DST")" "$(dirname "$LOG")"
exec >>"$LOG" 2>&1

echo "=== resume pull start $(date +%H:%M:%S) ==="
echo "    src=$SRC"
echo "    dst=$DST"
while :; do
  cur=$(stat -c %s "$DST" 2>/dev/null || echo 0)
  if [ "$cur" -ge "$N" ]; then break; fi
  pct=$(awk -v c="$cur" -v n="$N" 'BEGIN{printf "%.1f", 100*c/n}')
  echo "$(date +%H:%M:%S) have $cur/$N (${pct}%) -> fetching $((N-cur))"
  ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=8 \
      -p 41275 root@113.56.214.18 \
      "dd if=$SRC iflag=skip_bytes,count_bytes skip=$cur count=$((N-cur)) bs=8M status=none" \
    | dd of="$DST" bs=8M oflag=append conv=notrunc status=none
  sleep 2
done

sz=$(stat -c %s "$DST")
echo "=== DONE $(date +%H:%M:%S) size=$sz expected=$N ==="
if [ "$sz" = "$N" ]; then echo "SIZE OK"; else echo "SIZE MISMATCH"; fi
sha256sum "$DST"
echo "reference sha256 = 771b82f375eedcd55a24f5a5327a2dab6b84daf142be025f7faa1fd1146a8940"
