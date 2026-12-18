#!/bin/bash
# chain_r2.sh — 等 r2_mk 完成 -> 等 r2_bt 视频齐 -> 生成 jobs -> 跑 r2_bt
set -u
cd /root/flora_work
echo "[chain] start $(date '+%F %T')" >> chain_r2.log
while ! grep -q "END rc=" score_r2mk.log 2>/dev/null; do sleep 60; done
echo "[chain] r2_mk done $(date '+%F %T')" >> chain_r2.log
while [ "$(find /mnt/public/_flora_scratch/farm_media/r2_bt -name '*.mp4' 2>/dev/null | wc -l)" -lt 490 ]; do sleep 60; done
echo "[chain] r2_bt videos ready $(date '+%F %T')" >> chain_r2.log
/mnt/public/hhx/miniconda3/envs/vpp2/bin/python /tmp/prep_r2bt.py >> chain_r2.log 2>&1
bash run_r2bt.sh
echo "[chain] r2_bt done $(date '+%F %T')" >> chain_r2.log
