#!/bin/bash
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
D=/mnt/public/hhx/Sim/v2/dagger_v1/wallx
D2=/mnt/public/hhx/Sim/v2/dagger_v1/wallx_n2
M=/mnt/public/hhx/Sim/v2/takeover_wallx
MED=/mnt/public/hhx/Sim/rd_media_dagger/wallx_n2
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
RETRY=$D/cells_fold_t05_retry.txt
T0=$D/cells_fold_clothes_t0_full.txt
MARK=/tmp/wallx_arm3_done

relaunch() {  # gpu cells srv log extra outroot
  local gpu=$1 cells=$2 srv=$3 log=$4 extra=$5 outroot=$6
  if pgrep -f "run_dagger_chain.sh $gpu fold_clothes 500 $cells" > /dev/null; then return 0; fi
  local pend
  pend=$($PY $S/cells_pending.py "$cells" fold_clothes 0 "$outroot" | wc -l)
  if [ "$pend" -gt 0 ]; then
    echo "[retrywd] $(date) relaunch gpu$gpu cells=$(basename $cells) pending=$pend out=$outroot env=$extra"
    setsid nohup env RD_DAGGER_MEDIA=$MED $extra bash $S/run_dagger_chain.sh "$gpu" fold_clothes 500 "$cells" "$srv" "$outroot" > "$log" 2>&1 < /dev/null &
  fi
}

echo "[retrywd] started $(date)"
while true; do
  relaunch 0 $RETRY 6029 $M/logs/dagger_retry_g0.log "WALLX_MAX_ATTEMPTS=3" $D2
  sleep 4  # stagger
  relaunch 1 $RETRY 6020 $M/logs/dagger_retry_g1.log "WALLX_MAX_ATTEMPTS=3" $D2
  sleep 4  # stagger
  relaunch 2 $RETRY 6029 $M/logs/dagger_retry_g2.log "WALLX_MAX_ATTEMPTS=3" $D2
  if [ -f /tmp/wallx_g3_hold ]; then
    :  # g3 on hold (contended GPU / arm3 paused)
  elif [ -f $MARK ]; then
    sleep 4  # stagger
  relaunch 3 $RETRY 6020 $M/logs/dagger_retry_g3.log "WALLX_MAX_ATTEMPTS=3" $D2
  else
    relaunch 3 $T0 6020 $M/logs/dagger_n1_g3.log "WALLX_MAX_ATTEMPTS=1" $D
  fi
  sleep 150
done
