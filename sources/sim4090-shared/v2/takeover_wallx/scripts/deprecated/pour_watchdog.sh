#!/bin/bash
# pour phase watchdog: 2 x t05 clients + 1 x t0 client; stop when /tmp/pour_stop exists.
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
D=/mnt/public/hhx/Sim/v2/dagger_v1/wallx
M=/mnt/public/hhx/Sim/v2/takeover_wallx
MED=/mnt/public/hhx/Sim/rd_media_dagger/wallx
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
T05=$D/cells_pour_t05_trim90.txt
T0=$D/cells_pour_t0_trim120.txt
STOP=/tmp/pour_stop
MEDIA=$MED

relaunch() {  # gpu cells srv log extra
  local gpu=$1 cells=$2 srv=$3 log=$4 extra=$5
  if [ -f $STOP ]; then return 0; fi
  if pgrep -f "run_dagger_chain.sh $gpu pour_liquid_into_cup 400 $cells" > /dev/null; then return 0; fi
  local pend
  pend=$($PY $S/cells_pending.py "$cells" pour_liquid_into_cup 0 "$D" | wc -l)
  if [ "$pend" -gt 0 ]; then
    echo "[pourwd] $(date) relaunch gpu$gpu cells=$(basename $cells) pending=$pend"
    setsid nohup env RD_DAGGER_MEDIA=$MED $extra bash $S/run_dagger_chain.sh "$gpu" pour_liquid_into_cup 400 "$cells" "$srv" "$D" > "$log" 2>&1 < /dev/null &
  fi
}

echo "[pourwd] started $(date)"
while true; do
  relaunch 0 $T05 6027 $M/logs/dagger_pour_g0.log "WALLX_MAX_ATTEMPTS=3"
  sleep 4  # stagger
  relaunch 1 $T05 6027 $M/logs/dagger_pour_g1.log "WALLX_MAX_ATTEMPTS=3"
  sleep 4  # stagger
  relaunch 2 $T05 6027 $M/logs/dagger_pour_g2.log "WALLX_MAX_ATTEMPTS=3"
  sleep 4  # stagger
  relaunch 3 $T0 6027 $M/logs/dagger_pour_g3.log "WALLX_MAX_ATTEMPTS=1"
  sleep 150
done
