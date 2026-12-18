#!/bin/bash
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
D=/mnt/public/hhx/Sim/v2/dagger_v1/wallx
SRC2=/mnt/public/hhx/Sim/v2/dagger_v1/wallx_src2
M=/mnt/public/hhx/Sim/v2/takeover_wallx
MED=/mnt/public/hhx/Sim/rd_media_dagger/wallx_src2
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
CELLS=$D/cells_fold_t05_src2.txt

relaunch() {  # gpu srv log
  local gpu=$1 srv=$2 log=$3
  if pgrep -f "run_dagger_chain.sh $gpu fold_clothes 500 $CELLS" > /dev/null; then return 0; fi
  local pend
  pend=$($PY $S/cells_pending.py "$CELLS" fold_clothes 0 "$SRC2" | wc -l)
  if [ "$pend" -gt 0 ]; then
    echo "[src2wd] $(date) relaunch gpu$gpu pending=$pend"
    setsid nohup env RD_DAGGER_MEDIA=$MED WALLX_MAX_ATTEMPTS=3 bash $S/run_dagger_chain.sh "$gpu" fold_clothes 500 "$CELLS" "$srv" "$SRC2" > "$log" 2>&1 < /dev/null &
  fi
}

echo "[src2wd] started $(date)"
while true; do
  [ -f /tmp/wallx_src2_hold_gpu0 ] || relaunch 0 6029 $M/logs/dagger_src2_g0.log
  sleep 4  # stagger
  [ -f /tmp/wallx_src2_hold_gpu1 ] || relaunch 1 6020 $M/logs/dagger_src2_g1.log
  sleep 4  # stagger
  [ -f /tmp/wallx_src2_hold_gpu2 ] || relaunch 2 6029 $M/logs/dagger_src2_g2.log
  sleep 4  # stagger
  [ -f /tmp/wallx_src2_hold_gpu3 ] || relaunch 3 6020 $M/logs/dagger_src2_g3.log
  sleep 150
done
