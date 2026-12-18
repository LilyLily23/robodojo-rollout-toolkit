#!/bin/bash
# Stage miniconda3 base (minus pkgs/other envs) + envs/wallx from A100 at identical abs path.
R=/mnt/public/hhx/Sim/v2/takeover_restore
LOG=$R/logs/pull_env.log
exec >>$LOG 2>&1
A100="ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=6 -p 41275 root@113.56.214.18"
echo "=== env pull start $(date +%H:%M:%S) ==="
mkdir -p /mnt/public/hhx/miniconda3
echo "--- base (excl envs,pkgs) $(date +%H:%M:%S) ---"
$A100 "tar -C /mnt/public/hhx/miniconda3 --exclude=./envs --exclude=./pkgs -cf - ." | tar -C /mnt/public/hhx/miniconda3 -xf -
echo "base rc=$? $(date +%H:%M:%S) size=$(du -sh /mnt/public/hhx/miniconda3 2>/dev/null | cut -f1)"
mkdir -p /mnt/public/hhx/miniconda3/envs
echo "--- envs/wallx $(date +%H:%M:%S) ---"
$A100 "tar -C /mnt/public/hhx/miniconda3/envs -cf - wallx" | tar -C /mnt/public/hhx/miniconda3/envs -xf -
echo "wallx rc=$? $(date +%H:%M:%S) size=$(du -sh /mnt/public/hhx/miniconda3/envs/wallx 2>/dev/null | cut -f1)"
echo "=== env pull end $(date +%H:%M:%S) ==="
