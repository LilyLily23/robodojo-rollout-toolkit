#!/bin/bash
# Chunked, resumable, multi-puller checkpoint fetch A100 -> node2 shared fs.
SRC=/mnt/public/hhx/timing_value_rd/ckpts/wall-oss-1.0-lite-robodojo/checkpoint/model.safetensors
SZ=24433177504
CHUNK_MB=256
OUT=/mnt/public/hhx/Sim/v2/takeover_restore/ckpts/wall-oss-1.0-lite-robodojo/checkpoint
PARTS=$OUT/parts
LOG=/mnt/public/hhx/Sim/v2/takeover_restore/logs/pull_ckpt_$1.log
mkdir -p $PARTS
exec >>$LOG 2>&1
NB=$(( (SZ + CHUNK_MB*1048576 - 1) / (CHUNK_MB*1048576) ))
echo "=== puller $1 start $(date +%H:%M:%S) chunks=$NB ==="
for ((i=0; i<NB; i++)); do
  P=$PARTS/p$(printf %04d $i)
  SKIP=$((i*CHUNK_MB))
  REMAIN=$(( (SZ - i*CHUNK_MB*1048576 + 1048575) / 1048576 ))
  CNT=$CHUNK_MB; [ $REMAIN -lt $CNT ] && CNT=$REMAIN
  NEED=$(( CNT*1048576 )); [ $((SZ - i*CHUNK_MB*1048576)) -lt $NEED ] && NEED=$((SZ - i*CHUNK_MB*1048576))
  [ -f "$P.done" ] && [ "$(stat -c %s $P 2>/dev/null)" = "$NEED" ] && continue
  mkdir "$P.lock" 2>/dev/null || continue     # another puller owns it
  rm -f "$P.done"
  ok=0
  for try in 1 2 3; do
    ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -p 41275 root@113.56.214.18 \
        "dd if=$SRC bs=1M skip=$SKIP count=$CNT status=none" > "$P.tmp" 2>/dev/null
    if [ "$(stat -c %s $P.tmp 2>/dev/null)" = "$NEED" ]; then mv "$P.tmp" "$P"; touch "$P.done"; ok=1; break; fi
    echo "$(date +%H:%M:%S) chunk $i try $try short: $(stat -c %s $P.tmp 2>/dev/null) != $NEED"
    sleep 2
  done
  if [ $ok = 0 ]; then rmdir "$P.lock" 2>/dev/null; else echo "$(date +%H:%M:%S) chunk $i ok (${CNT}MB)"; fi
done
DONE_CT=$(ls $PARTS/*.done 2>/dev/null | wc -l)
echo "=== puller $1 end $(date +%H:%M:%S) done=$DONE_CT/$NB ==="
