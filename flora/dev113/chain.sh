#!/bin/bash
while pgrep -f "flora-venv/bin/python dl.py" >/dev/null; do sleep 15; done
echo "download process gone at $(date +%H:%M:%S)" >> /root/flora_work/logs/chain.log
UTIL=0.78 CVD=4 /root/flora_work/run_smoke.sh > /root/flora_work/logs/smoke.log 2>&1
echo "smoke done $(date +%H:%M:%S)" >> /root/flora_work/logs/chain.log
