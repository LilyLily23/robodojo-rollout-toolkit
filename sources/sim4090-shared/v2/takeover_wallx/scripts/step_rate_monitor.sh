#!/bin/bash
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
while true; do $PY $S/step_rate_alert.py >> /mnt/public/hhx/Sim/v2/takeover_wallx/logs/step_rate_monitor.log 2>&1; sleep 300; done
