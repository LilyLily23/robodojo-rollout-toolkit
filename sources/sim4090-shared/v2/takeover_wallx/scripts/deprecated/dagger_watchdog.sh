#!/bin/bash
# Keep 4 fold DAgger clients alive. Policy:
#   - 3 x t05 clients: WALLX_MAX_ATTEMPTS=1 (a1-only: cost/success 497s vs b3 1438s)
#   - gpu3 t0 client: b3, until arm3 successes >= 100 (marker /tmp/wallx_arm3_done),
#     then gpu3 switches to the t05 list with a1-only.
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
D=/mnt/public/hhx/Sim/v2/dagger_v1/wallx
M=/mnt/public/hhx/Sim/v2/takeover_wallx
MED=/mnt/public/hhx/Sim/rd_media_dagger/wallx
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
T05=$D/cells_fold_clothes_t05_full.txt
T0=$D/cells_fold_clothes_t0_full.txt
MARK=/tmp/wallx_arm3_done

relaunch() {  # gpu cells srv log extra_env
  local gpu=$1 cells=$2 srv=$3 log=$4 extra=$5
  if pgrep -f "run_dagger_chain.sh $gpu fold_clothes 500 $cells" > /dev/null; then return 0; fi
  local pend
  pend=$($PY $S/cells_pending.py "$cells" fold_clothes 0 "$D" | wc -l)
  if [ "$pend" -gt 0 ]; then
    echo "[wd] $(date) relaunch gpu$gpu cells=$(basename $cells) pending=$pend env=$extra"
    setsid nohup env RD_DAGGER_MEDIA=$MED $extra bash $S/run_dagger_chain.sh "$gpu" fold_clothes 500 "$cells" "$srv" "$D" > "$log" 2>&1 < /dev/null &
  fi
}

echo "[wd] started $(date)"
while true; do
  relaunch 0 $T05 6029 $M/logs/dagger_n1_g0.log "WALLX_MAX_ATTEMPTS=1"
  sleep 4  # stagger
  relaunch 1 $T05 6020 $M/logs/dagger_n1_g1.log "WALLX_MAX_ATTEMPTS=1"
  sleep 4  # stagger
  relaunch 2 $T05 6029 $M/logs/dagger_n1_g2.log "WALLX_MAX_ATTEMPTS=1"
  if [ -f $MARK ]; then
    sleep 4  # stagger
  relaunch 3 $T05 6020 $M/logs/dagger_n1_g3b.log "WALLX_MAX_ATTEMPTS=1"
  else
    relaunch 3 $T0 6020 $M/logs/dagger_n1_g3.log "WALLX_MAX_ATTEMPTS=1"
  fi
  sleep 150
done
