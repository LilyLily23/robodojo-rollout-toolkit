#!/bin/bash
R=/mnt/public/hhx/Sim/v2/takeover_restore
LOG=$R/logs/xfer_test.log
exec >>$LOG 2>&1
echo "=== $(date +%H:%M:%S) parallel stream test ==="
SRC=/mnt/public/hhx/timing_value_rd/ckpts/wall-oss-1.0-lite-robodojo/checkpoint/model.safetensors
# single stream baseline 128MB
S=$(date +%s%N)
ssh -o BatchMode=yes -p 41275 root@113.56.214.18 "head -c 134217728 $SRC" > /tmp/s1.bin
E=$(date +%s%N); MS=$(( (E-S)/1000000 ))
echo "single 128MB: ${MS}ms = $(awk -v m=$MS "BEGIN{printf \"%.2f\", 128/(m/1000)}") MB/s"
rm -f /tmp/s1.bin
# 8 parallel streams x 32MB = 256MB
S=$(date +%s%N)
for i in $(seq 0 7); do
  ( ssh -o BatchMode=yes -p 41275 root@113.56.214.18 "dd if=$SRC bs=1M skip=$((i*32)) count=32 status=none" > /tmp/p$i.bin ) &
done
wait
E=$(date +%s%N); MS=$(( (E-S)/1000000 ))
TOT=0; for i in $(seq 0 7); do TOT=$((TOT+$(stat -c %s /tmp/p$i.bin))); done
echo "8-parallel total ${TOT} bytes in ${MS}ms = $(awk -v b=$TOT -v m=$MS "BEGIN{printf \"%.2f\", (b/1048576)/(m/1000)}") MB/s"
rm -f /tmp/p?.bin
echo "=== done $(date +%H:%M:%S) ==="
