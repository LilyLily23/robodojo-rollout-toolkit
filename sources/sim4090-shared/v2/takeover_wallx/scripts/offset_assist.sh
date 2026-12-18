#!/bin/bash
# If an offset worker finished its config list, put it on the "at pour" backlog.
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
O=/mnt/public/hhx/Sim/v2/offset_exp/wallx
M=/mnt/public/hhx/Sim/v2/takeover_wallx
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
while true; do
  for g in 0 1 2; do
    if ! pgrep -f "run_offset_worker.sh $g $O/cfg" > /dev/null; then
      pend=$($PY $S/cells_pending.py $O/cells_at_pour_liquid_into_cup.txt pour_liquid_into_cup 0 $O/at 2>/dev/null | wc -l)
      if [ "$pend" -gt 0 ]; then
        echo "[assist] $(date) gpu$g idle -> at pour backlog (pending=$pend)"
        setsid nohup bash $S/run_offset_worker.sh $g $O/cfg/offset_cfg_atpour.txt > $M/logs/offset_atpour_g${g}.out 2>&1 < /dev/null &
        sleep 5
      fi
    fi
  done
  sleep 240
done
